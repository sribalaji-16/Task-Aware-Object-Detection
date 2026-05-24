import torch
import torchvision.ops as ops
import os
import json
import cv2
import numpy as np
from model import TaskAwareEdgeModel
from config import *

# Drive Path / Kaggle Path
MODEL_PT = '/kaggle/working/fpga_grid_best.pt'
DEFAULT_THRESHOLD = 0.20

TASK_NAMES = {
    1: "sit comfortably", 2: "drink coffee or tea", 3: "serve wine", 4: "cut food", 5: "read",
    6: "tell the time", 7: "bring the food", 8: "take the photo", 9: "water the plants",
    10: "extinguish fire", 11: "get potatoes out of fire", 12: "play music", 13: "brush teeth", 14: "play sports"
}

def decode_grid_multiple(logits, orig_w, orig_h, conf_thresh=0.10):
    """Decodes the 14x14 grid into bounding boxes."""
    pred_conf = torch.sigmoid(logits[0, 0, :, :])
    pred_boxes = torch.sigmoid(logits[0, 1:5, :, :])
    
    boxes, confs = [], []
    CELL_SIZE_W = orig_w / float(GRID_SIZE)
    CELL_SIZE_H = orig_h / float(GRID_SIZE)
    
    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            conf = pred_conf[gy, gx].item()
            if conf > conf_thresh:
                tx = pred_boxes[0, gy, gx].item()
                ty = pred_boxes[1, gy, gx].item()
                tw = pred_boxes[2, gy, gx].item()
                th = pred_boxes[3, gy, gx].item()
                
                cx = (gx + tx) * CELL_SIZE_W
                cy = (gy + ty) * CELL_SIZE_H
                w = tw * orig_w
                h = th * orig_h
                
                x1 = cx - w / 2.0
                y1 = cy - h / 2.0
                x2 = cx + w / 2.0
                y2 = cy + h / 2.0
                
                boxes.append([x1, y1, x2, y2])
                confs.append(conf)
                
    return boxes, confs

def evaluate_task_compact(model, image_map, task_id_0indexed, json_path, device, default_t=DEFAULT_THRESHOLD):
    """Silently runs the sweep and returns the metrics for the master table."""
    task_id_1indexed = task_id_0indexed + 1
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
    
    with open(json_path) as f:
        data = json.load(f)
    
    img_to_gts = {}
    n_positives = 0
    for ann in data.get('annotations', []):
        if float(ann.get('category_id', 0)) == 0:
            continue
        img_id = ann.get('image_id')
        if img_id not in image_map:
            continue
        if img_id not in img_to_gts:
            img_to_gts[img_id] = []
        b = ann['bbox']
        img_to_gts[img_id].append([b[0], b[1], b[0]+b[2], b[1]+b[3]])
        n_positives += 1

    best_f1, best_t = 0.0, 0.10
    def_p, def_r, def_f1 = 0.0, 0.0, 0.0

    # Execute the sweep in the background
    for thresh in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        tp = fp = fn = 0

        for img_id, gt_boxes in img_to_gts.items():
            path = image_map[img_id]
            img  = cv2.imread(path)
            if img is None:
                fn += len(gt_boxes)
                continue

            orig_h, orig_w = img.shape[:2]
            img_t = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img_t = cv2.cvtColor(img_t, cv2.COLOR_BGR2RGB)
            img_t = ((torch.from_numpy(img_t).permute(2,0,1).unsqueeze(0).float().to(device) / 255.0) - mean) / std

            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    logits = model(img_t, torch.tensor([task_id_0indexed], dtype=torch.long).to(device))
                pred_boxes, _ = decode_grid_multiple(logits, orig_w, orig_h, conf_thresh=thresh)

            matched_gts = set()
            matched_preds = set()
            for p_idx, p_box in enumerate(pred_boxes):
                best_iou, best_gt = 0, -1
                for gt_idx, gt_box in enumerate(gt_boxes):
                    if gt_idx in matched_gts:
                        continue
                    iou = ops.box_iou(torch.tensor([p_box]), torch.tensor([gt_box]))[0][0].item()
                    if iou > 0.3 and iou > best_iou:
                        best_iou = iou
                        best_gt  = gt_idx
                if best_iou > 0.3:
                    matched_gts.add(best_gt)
                    matched_preds.add(p_idx)
                    tp += 1

            fp += len(pred_boxes) - len(matched_preds)
            fn += len(gt_boxes)  - len(matched_gts)

        p  = tp / max(1, tp + fp)
        r  = tp / max(1, tp + fn)
        f1 = 2*p*r / max(1e-6, p+r)

        # Capture metrics for the default visualization threshold
        if abs(thresh - default_t) < 0.01:
            def_p, def_r, def_f1 = p, r, f1

        # Track the absolute best F1 performance
        if f1 > best_f1:
            best_f1 = f1
            best_t  = thresh

    return {
        'task_id': task_id_1indexed,
        'task_name': TASK_NAMES[task_id_1indexed],
        'n_positives': n_positives,
        'def_p': def_p,
        'def_r': def_r,
        'def_f1': def_f1,
        'best_f1': best_f1,
        'best_t': best_t
    }

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Loading Upgraded 14x14 FPGA-Ready Model with Dynamic Sweeping...")

    model = TaskAwareEdgeModel(num_tasks=NUM_TASKS, use_cbam=USE_CBAM)
    model.load_state_dict(torch.load(MODEL_PT, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    image_map = {}
    print("Mapping Dataset Images...")
    for img_dir in ['/kaggle/input/datasets/unnathchittimalla/coco-tasks/train2014',
                    '/kaggle/input/datasets/unnathchittimalla/coco-tasks/val2014']:
        if not os.path.exists(img_dir): continue
        for root, _, files in os.walk(img_dir):
            for f in files:
                if f.endswith('.jpg'):
                    try:
                        image_map[int(f.split('_')[-1].split('.')[0])] = os.path.join(root, f)
                    except: pass
    print(f"Mapped {len(image_map)} images.")

    BASE_ANN_DIR = '/kaggle/input/datasets/unnathchittimalla/coco-annotations/coco-tasks/annotations'
    
    print("\nStarting Task Evaluation Sweeps (This will take a few minutes)...")
    
    results = []
    for task_id in range(14):
        json_path = f'{BASE_ANN_DIR}/task_{task_id+1}_test.json'
        if os.path.exists(json_path):
            res = evaluate_task_compact(model, image_map, task_id, json_path, device)
            results.append(res)
            # Live progress tracker since it's silent now
            print(f"  ✓ Task {task_id+1}/14 evaluated.") 
            
    # Print the final, beautiful screenshot-ready matrix
    print(f"\n{'='*88}")
    print(f"{'Task':>4}  {'Name':<28}  {'N+':>5} | {'Def P':>5}  {'Def R':>5}  {'Def F1':>6} | {'Best F1':>7}  {'Best Thresh':>11}")
    print(f"{'='*88}")

    for r in results:
        print(f"  {r['task_id']:2d}  {r['task_name']:<28}  {r['n_positives']:>5} | {r['def_p']:>5.3f}  {r['def_r']:>5.3f}  {r['def_f1']:>6.3f} | {r['best_f1']:>7.3f}  {r['best_t']:>11.2f}")

if __name__ == '__main__':
    main()
