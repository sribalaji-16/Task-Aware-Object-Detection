import torch
import torch.nn as nn
import torchvision.ops as ops
from torch.utils.data import DataLoader, random_split
from dataset import UniversalDVConDataset, collate_fn, build_image_map
from model import TaskAwareEdgeModel
from config import *
import time
import glob
import os

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting Colab Training with Global Context on {device}...")
    torch.backends.cudnn.benchmark = True

    # 1. Auto-Detect the Annotations Directory
    print("Hunting for dataset files...")
    ann_search = glob.glob('/content/datasets/**/task_1_train.json', recursive=True)
    if not ann_search:
        raise FileNotFoundError("Could not find the JSON annotation files! Check your unzipping step.")
    BASE_ANN_DIR = os.path.dirname(ann_search[0])
    print(f"✅ Found Annotations at: {BASE_ANN_DIR}")

    # 2. Auto-Detect the Images Directory
    img_search = glob.glob('/content/datasets/**/COCO_train2014_000000000009.jpg', recursive=True)
    if not img_search:
        # Fallback search if a specific image isn't found
        img_dirs = glob.glob('/content/datasets/**/train2014', recursive=True)
        if not img_dirs:
            raise FileNotFoundError("Could not find the train2014 image folder!")
        ACTUAL_IMG_DIR = img_dirs[0]
    else:
        ACTUAL_IMG_DIR = os.path.dirname(img_search[0])
    print(f"✅ Found Images at: {ACTUAL_IMG_DIR}")

    # 3. Build the Dataset
    global_map = build_image_map(ACTUAL_IMG_DIR)
    TASK_JSON_DICT = { i: f'{BASE_ANN_DIR}/task_{i+1}_train.json' for i in range(14) }

    full_ds = UniversalDVConDataset(TASK_JSON_DICT, ACTUAL_IMG_DIR, global_map)
    if len(full_ds) == 0:
        raise ValueError("Dataset is still empty! Check if the JSON files and images are matched correctly.")

    train_size = int(0.9 * len(full_ds))
    val_size = len(full_ds) - train_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    print(f"📊 Dataset Split: {train_size} Train | {val_size} Validation")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=collate_fn, persistent_workers=False, pin_memory=True, prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn, persistent_workers=False, pin_memory=True)

    model = TaskAwareEdgeModel(num_tasks=NUM_TASKS, use_cbam=USE_CBAM)
    if torch.cuda.device_count() > 1: model = nn.DataParallel(model)
    model = model.to(device)

    backbone_params = [p for n, p in model.named_parameters() if 'backbone' in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if 'backbone' not in n and p.requires_grad]
    optimizer = torch.optim.AdamW([{'params': backbone_params, 'initial_lr': 3e-5}, {'params': head_params, 'initial_lr': 3e-4}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[1e-4, 1e-3], steps_per_epoch=len(train_loader), epochs=NUM_EPOCHS)
    criterion = ops.sigmoid_focal_loss
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_train_loss, valid_train_batches, start_time = 0, 0, time.time()

        for batch_idx, batch in enumerate(train_loader):
            try:
                images, boxes = batch['images'].to(device, non_blocking=True), batch['boxes']
                labels, task_ids = batch['labels'].to(device, non_blocking=True), batch['task_ids'].to(device, non_blocking=True)

                with torch.amp.autocast(device_type='cuda'):
                    logits = model(images, boxes, task_ids)
                    loss = criterion(logits, labels.unsqueeze(1), alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, reduction='mean')

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                total_train_loss += loss.item()
                valid_train_batches += 1
                if batch_idx % 400 == 0: print(f"  [Train] Ep {epoch+1} | B {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[1]:.6f}")

            except RuntimeError as e:
                if "out of memory" in str(e).lower(): torch.cuda.empty_cache(); optimizer.zero_grad(); continue
                else: raise e

        avg_train_loss = total_train_loss / max(1, valid_train_batches)

        model.eval()
        total_val_loss, valid_val_batches = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                try:
                    images, boxes = batch['images'].to(device, non_blocking=True), batch['boxes']
                    labels, task_ids = batch['labels'].to(device, non_blocking=True), batch['task_ids'].to(device, non_blocking=True)
                    with torch.amp.autocast(device_type='cuda'):
                        logits = model(images, boxes, task_ids)
                        v_loss = criterion(logits, labels.unsqueeze(1), alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, reduction='mean')
                    total_val_loss += v_loss.item()
                    valid_val_batches += 1
                except RuntimeError as e:
                    if "out of memory" in str(e).lower(): torch.cuda.empty_cache(); continue
                    else: raise e

        avg_val_loss = total_val_loss / max(1, valid_val_batches)
        print(f"🟢 Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Time: {time.time() - start_time:.1f}s")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"  🌟 Validation improved! Saving true_universal_best.pt to Google Drive...")
            torch.save(model.state_dict(), '/content/drive/MyDrive/true_universal_best.pt')

if __name__ == "__main__":
    torch.cuda.empty_cache()
    train()
