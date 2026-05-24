import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops as ops
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from dataset import UniversalDVConDataset, collate_fn, build_image_map
from model import TaskAwareEdgeModel
from config import *
import time
import os

# 🚀 CIoU Box Loss with Degenerate Box Validations
def ciou_loss(pred_boxes_sig, target_boxes, obj_mask):
    B, C, H, W = pred_boxes_sig.shape 
    
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=pred_boxes_sig.device), 
        torch.arange(W, device=pred_boxes_sig.device), 
        indexing='ij'
    )
    grid_x = grid_x.unsqueeze(0).unsqueeze(0).float()
    grid_y = grid_y.unsqueeze(0).unsqueeze(0).float()
    
    def decode_to_global(boxes):
        tx = boxes[:, 0:1, :, :]
        ty = boxes[:, 1:2, :, :]
        tw = boxes[:, 2:3, :, :].clamp(min=1e-4)
        th = boxes[:, 3:4, :, :].clamp(min=1e-4)
        
        cx_global = (grid_x + tx) / float(W)
        cy_global = (grid_y + ty) / float(H)
        
        x1 = cx_global - tw / 2.0
        y1 = cy_global - th / 2.0
        x2 = cx_global + tw / 2.0
        y2 = cy_global + th / 2.0
        
        return torch.cat([x1, y1, x2, y2], dim=1)

    pred_global_xyxy = decode_to_global(pred_boxes_sig)
    target_global_xyxy = decode_to_global(target_boxes)
    
    mask_4 = obj_mask.expand_as(pred_global_xyxy)
    if mask_4.sum() == 0:
        return torch.tensor(0.0, device=pred_boxes_sig.device)
        
    pred_flat = pred_global_xyxy[mask_4].view(-1, 4)
    target_flat = target_global_xyxy[mask_4].view(-1, 4)
    
    MIN_BOX = 1e-3
    pred_flat = torch.stack([
        pred_flat[:, 0],
        pred_flat[:, 1],
        pred_flat[:, 0] + (pred_flat[:, 2] - pred_flat[:, 0]).clamp(min=MIN_BOX),
        pred_flat[:, 1] + (pred_flat[:, 3] - pred_flat[:, 1]).clamp(min=MIN_BOX),
    ], dim=1)
    
    target_flat = torch.stack([
        target_flat[:, 0],
        target_flat[:, 1],
        target_flat[:, 0] + (target_flat[:, 2] - target_flat[:, 0]).clamp(min=MIN_BOX),
        target_flat[:, 1] + (target_flat[:, 3] - target_flat[:, 1]).clamp(min=MIN_BOX),
    ], dim=1)
    
    return ops.complete_box_iou_loss(pred_flat, target_flat, reduction='mean')


def grid_loss(preds, targets):
    pred_conf = preds[:, 0, :, :]
    target_conf = targets[:, 0, :, :]
    pred_boxes = preds[:, 1:5, :, :]
    target_boxes = targets[:, 1:5, :, :]

    # 🚀 PHASE 3 FIX: Target Normalization (No more Background Dilution)
    unreduced_loss_conf = ops.sigmoid_focal_loss(
        pred_conf, target_conf, alpha=0.25, gamma=2.0, reduction='none'
    )
    # Count how many cells actually contain an object (safeguard against zero)
    num_positives = max(1.0, (target_conf > 0.5).sum().item())
    
    # Normalize the confidence loss purely against the number of actual objects
    loss_conf = unreduced_loss_conf.sum() / num_positives

    obj_mask = (target_conf > 0.5).unsqueeze(1)
    pred_boxes_sig = torch.sigmoid(pred_boxes)
    loss_box = ciou_loss(pred_boxes_sig, target_boxes, obj_mask)

    return loss_conf + 5.0 * loss_box


def train():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    
    if local_rank == 0: print(f"🚀 EXECUTING HARDWARE OPTIMIZED DDP RUN WITH NORMALIZED FOCAL LOSS!")
    torch.backends.cudnn.benchmark = True

    IMG_DIR = '/kaggle/input/datasets/unnathchittimalla/coco-tasks/train2014'
    BASE_ANN_DIR = '/kaggle/input/datasets/unnathchittimalla/coco-annotations/coco-tasks/annotations'

    global_map = build_image_map(IMG_DIR)
    TASK_JSON_DICT = { i: f'{BASE_ANN_DIR}/task_{i+1}_train.json' for i in range(14) }

    full_ds = UniversalDVConDataset(TASK_JSON_DICT, IMG_DIR, global_map)
    train_size = int(0.9 * len(full_ds))
    val_size = len(full_ds) - train_size
    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=generator)

    train_sampler = DistributedSampler(train_ds, shuffle=True)
    val_sampler = DistributedSampler(val_ds, shuffle=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=train_sampler,
        num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True,
        persistent_workers=True, prefetch_factor=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, sampler=val_sampler,
        num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True,
        persistent_workers=True
    )

    model = TaskAwareEdgeModel(num_tasks=NUM_TASKS, use_cbam=USE_CBAM).to(device)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    base_model = model.module if hasattr(model, 'module') else model
    backbone_params = [p for n, p in base_model.named_parameters() if 'backbone' in n and p.requires_grad]
    head_params = [p for n, p in base_model.named_parameters() if 'backbone' not in n and p.requires_grad]
    
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'initial_lr': 1e-4}, 
        {'params': head_params, 'initial_lr': 1e-3}
    ], weight_decay=1e-4)
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[5e-4, 5e-3], steps_per_epoch=len(train_loader), epochs=NUM_EPOCHS
    )
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    for epoch in range(NUM_EPOCHS):
        train_sampler.set_epoch(epoch) 
        model.train()
        total_train_loss, valid_train_batches, start_time = 0, 0, time.time()

        for batch_idx, batch in enumerate(train_loader):
            try:
                optimizer.zero_grad()

                images, targets = batch['images'].to(device, non_blocking=True), batch['targets'].to(device, non_blocking=True)
                task_ids = batch['task_ids'].to(device, non_blocking=True)

                images = images.float() / 255.0
                images = (images - mean) / std

                with torch.amp.autocast(device_type='cuda'):
                    logits = model(images, task_ids)
                    loss = grid_loss(logits, targets)

                if torch.isnan(loss) or torch.isinf(loss):
                    if local_rank == 0: 
                        print(f"⚠️ WARNING: NaN Loss at Batch {batch_idx}. Skipping update sequence.")
                    scheduler.step()  
                    continue

                scaler.scale(loss).backward()
                
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                total_train_loss += loss.item()
                valid_train_batches += 1
                
                if local_rank == 0 and batch_idx % 50 == 0: 
                    print(f"  [Train] Ep {epoch+1} | B {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[1]:.6f}")

            except RuntimeError as e:
                if "out of memory" in str(e).lower(): 
                    torch.cuda.empty_cache()
                    scheduler.step()
                    continue
                else: raise e

        avg_train_loss = total_train_loss / max(1, valid_train_batches)

        model.eval()
        total_val_loss, valid_val_batches = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                try:
                    images, targets = batch['images'].to(device, non_blocking=True), batch['targets'].to(device, non_blocking=True)
                    task_ids = batch['task_ids'].to(device, non_blocking=True)
                    images = (images.float() / 255.0 - mean) / std
                    
                    with torch.amp.autocast(device_type='cuda'):
                        logits = model(images, task_ids)
                        v_loss = grid_loss(logits, targets)
                        
                    if torch.isnan(v_loss) or torch.isinf(v_loss): continue
                        
                    total_val_loss += v_loss.item()
                    valid_val_batches += 1
                except RuntimeError as e:
                    if "out of memory" in str(e).lower(): 
                        torch.cuda.empty_cache()
                        continue
                    else: raise e

        avg_val_loss = total_val_loss / max(1, valid_val_batches)
        
        if local_rank == 0:
            print(f"🟢 Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Time: {time.time() - start_time:.1f}s")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                print(f"  🌟 NEW RECORD! Saving fpga_grid_best.pt to Kaggle...")
                torch.save(base_model.state_dict(), '/kaggle/working/fpga_grid_best.pt')

    dist.destroy_process_group()

if __name__ == "__main__":
    train()
