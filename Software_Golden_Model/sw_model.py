import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.ops as ops
import math

class FiLMGenerator(nn.Module):
    def __init__(self, num_tasks=14, embed_dim=16, num_channels=256):
        super().__init__()
        self.embedding = nn.Embedding(num_tasks, embed_dim)
        self.fc1 = nn.Linear(embed_dim, 64)
        self.gamma_head = nn.Linear(64, num_channels)
        self.beta_head = nn.Linear(64, num_channels)
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.ones_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)

    def forward(self, task_id):
        x = F.relu(self.fc1(self.embedding(task_id)))
        return self.gamma_head(x), self.beta_head(x)

def apply_film(features, gamma, beta):
    gamma, beta = gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)
    return gamma * features + beta

class CBAM(nn.Module):
    def __init__(self, channels=256, embed_dim=16, reduction=16):
        super().__init__()
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels + embed_dim, channels // reduction), nn.ReLU(),
            nn.Linear(channels // reduction, channels), nn.Sigmoid()
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.spatial_act = nn.Sigmoid()

    def forward(self, x, task_embed):
        avg_in = torch.cat([x.mean(dim=[2, 3]), task_embed], dim=1)
        max_in = torch.cat([x.amax(dim=[2, 3]), task_embed], dim=1)
        ch_weight = self.channel_mlp(avg_in) + self.channel_mlp(max_in)
        x = x * ch_weight.unsqueeze(-1).unsqueeze(-1)
        sp_in = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * self.spatial_act(self.spatial_conv(sp_in))

class SpatialPyramidPooling(nn.Module):
    def __init__(self):
        super().__init__()
        # Pools at 1x1, 2x2, and 4x4 grids
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(1),
            nn.AdaptiveAvgPool2d(2),
            nn.AdaptiveAvgPool2d(4)
        ])

    def forward(self, x):
        pooled = []
        for p in self.pools:
            pooled.append(p(x).view(x.size(0), -1))
        # 1 + 4 + 16 = 21 spatial bins
        return torch.cat(pooled, dim=1)

class TaskAwareEdgeModel(nn.Module):
    def __init__(self, num_tasks=14, use_cbam=True):
        super().__init__()
        self.use_cbam = use_cbam
        self.roi_size = 7

        # 1. UPGRADE: MobileNetV2 Backbone
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        self.backbone = backbone.features

        # Freeze early layers, unfreeze the last few inverted residual blocks
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone[14:].parameters():
            param.requires_grad = True

        # MobileNet outputs 1280 channels. Reduce to 256 for FPGA efficiency.
        self.reduce_conv = nn.Conv2d(1280, 256, kernel_size=1)
        self.feat_channels = 256

        self.film = FiLMGenerator(num_tasks=num_tasks, embed_dim=16, num_channels=self.feat_channels)
        self.cbam = CBAM(channels=self.feat_channels, embed_dim=16) if use_cbam else None

        # 2. UPGRADE: Spatial Pyramid Pooling
        self.spp = SpatialPyramidPooling()

        # SPP yields 21 bins. 21 * 256 channels = 5376 flat vector.
        # Project this massive vector down to our 64-dim Context Vector
        self.global_proj = nn.Sequential(
            nn.Linear(5376, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 64), nn.ReLU()
        )

        roi_flat = self.feat_channels * self.roi_size * self.roi_size
        head_input = roi_flat + 64 + 16

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(head_input, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 128),        nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

        pi = 0.01
        nn.init.constant_(self.head[-1].bias, -math.log((1-pi)/pi))
        nn.init.normal_(self.head[-1].weight, std=0.01)

    def forward(self, images, boxes_list, task_ids):
        B, _, H, W = images.shape
        features = self.backbone(images)
        features = F.relu(self.reduce_conv(features))

        gamma, beta = self.film(task_ids)
        task_embed = self.film.embedding(task_ids)
        features = apply_film(features, gamma, beta)

        if self.use_cbam: features = self.cbam(features, task_embed)

        # Apply SPP to capture regional context, not just global blur
        spp_out = self.spp(features)
        global_ctx = self.global_proj(spp_out)

        rois = []
        for i, boxes in enumerate(boxes_list):
            if boxes is None or len(boxes) == 0: continue
            boxes = boxes.to(features.device)
            if boxes.dim() == 1: boxes = boxes.unsqueeze(0)
            batch_col = torch.full((len(boxes), 1), i, dtype=torch.float32, device=features.device)
            rois.append(torch.cat([batch_col, boxes], dim=1))

        if not rois: return torch.zeros(0, 1, device=images.device)

        rois = torch.cat(rois, dim=0)
        # MobileNetV2 has a total stride of 32
        roi_feats = ops.roi_align(features, rois, output_size=self.roi_size, spatial_scale=1.0/32.0, aligned=True)
        roi_flat = roi_feats.view(len(rois), -1)

        prop_counts = [len(b) if b is not None and b.dim() > 1 else (1 if b is not None else 0) for b in boxes_list]
        global_exp = torch.cat([global_ctx[i].unsqueeze(0).expand(n, -1) for i, n in enumerate(prop_counts) if n > 0], dim=0)
        task_exp = torch.cat([task_embed[i].unsqueeze(0).expand(n, -1) for i, n in enumerate(prop_counts) if n > 0], dim=0)

        combined = torch.cat([roi_flat, global_exp, task_exp], dim=1)
        return self.head(combined)

class GeometricLogic:
    def __init__(self, proximity_threshold=40): self.threshold = proximity_threshold
    def is_on(self, box_a, box_b):
        return (box_a[0] < box_b[2]) and (box_a[2] > box_b[0]) and abs(box_a[3] - box_b[1]) < self.threshold
    def is_near(self, box_a, box_b, max_dist=100):
        return (((box_a[0]+box_a[2])/2 - (box_b[0]+box_b[2])/2)**2 + ((box_a[1]+box_a[3])/2 - (box_b[1]+box_b[3])/2)**2)**0.5 < max_dist
    def boost_scores(self, task_id, boxes, labels, base_scores):
        scores = list(base_scores)
        for i, (ba, la) in enumerate(zip(boxes, labels)):
            for j, (bb, lb) in enumerate(zip(boxes, labels)):
                if i == j: continue
                if task_id == 1 and la in ['chair', 'couch', 'sofa']: scores[i] += 0.3
                elif task_id == 3 and la == 'wine glass':
                    scores[i] += 0.2
                    if lb == 'dining table' and self.is_on(ba, bb): scores[i] += 0.3
                elif task_id == 4 and la == 'knife':
                    if lb in ['banana','apple','sandwich','pizza','cake','orange'] and self.is_near(ba, bb, max_dist=120): scores[i] += 0.4
                elif task_id == 10 and la == 'fire extinguisher': scores[i] += 0.5

                # 3. UPGRADE: Task 8 (Take Photo) Heuristic
                elif task_id == 8 and la == 'cell phone':
                    if lb == 'person' and self.is_near(ba, bb, max_dist=150): scores[i] += 0.4

                # 4. UPGRADE: Task 11 (Potatoes from fire) Heuristic
                elif task_id == 11 and la in ['fork', 'spoon', 'knife', 'bowl']:
                    if lb in ['broccoli', 'carrot', 'hot dog', 'pizza', 'sandwich', 'apple', 'banana', 'orange', 'cake', 'dining table'] and self.is_near(ba, bb, max_dist=120):
                        scores[i] += 0.4

                elif task_id == 2 and la in ['cup', 'wine glass']: scores[i] += 0.2
        return scores
