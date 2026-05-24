import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models._utils import IntermediateLayerGetter
import math
from config import EMBED_DIM

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))

class FiLMGenerator(nn.Module):
    def __init__(self, num_tasks, embed_dim, feature_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_tasks, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, feature_dim * 2)
        )
        
    def forward(self, task_ids):
        embed = self.embedding(task_ids)
        params = self.fc(embed)
        gamma, beta = params.chunk(2, dim=1)
        return gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)

class TaskAwareEdgeModel(nn.Module):
    def __init__(self, num_tasks=14, use_cbam=True):
        super().__init__()
        # 🚀 OPTION B: STAGE 3 SHALLOW FEATURE EXTRACTION
        base_model = resnet18(weights=ResNet18_Weights.DEFAULT)
        
        # We intercept at 'layer3' (Stride 16). 
        # For a 224x224 image, this outputs EXACTLY a 14x14 spatial grid!
        self.backbone = IntermediateLayerGetter(base_model, return_layers={'layer3': 'out'})
        
        # Layer 3 of ResNet18 outputs 256 channels (instead of 512 from layer 4)
        FEATURE_DIM = 256  
        
        self.film = FiLMGenerator(num_tasks, EMBED_DIM, FEATURE_DIM)
        self.use_cbam = use_cbam
        if self.use_cbam:
            self.cbam = CBAM(FEATURE_DIM)
            
        # Adjusted detection head to match the 256 input channels
        self.head = nn.Sequential(
            nn.Conv2d(FEATURE_DIM, FEATURE_DIM // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(FEATURE_DIM // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(FEATURE_DIM // 2, 5, kernel_size=1) # 5 channels: Conf, tx, ty, tw, th
        )

        # Re-initialize the final layer for Focal Loss stability
        nn.init.normal_(self.head[-1].weight, std=0.01)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.head[-1].bias, 0)
        self.head[-1].bias.data[0] = bias_value

    def forward(self, images, task_ids):
        # Extract the 14x14 features
        features = self.backbone(images)['out']
        
        # Apply Task-Aware Conditioning
        gamma, beta = self.film(task_ids)
        features = features * (1 + gamma) + beta
        
        # Apply Spatial & Channel Attention
        if self.use_cbam:
            features = self.cbam(features)
            
        # Output the perfectly aligned 14x14x5 grid
        return self.head(features)
