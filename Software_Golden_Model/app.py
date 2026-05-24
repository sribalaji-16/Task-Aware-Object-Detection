import gradio as gr
import torch
import torchvision.transforms as T
import torchvision.ops as ops
import cv2
import numpy as np
import glob
import random
import os
import json
import time
import pandas as pd
from model import TaskAwareEdgeModel
from config import IMG_SIZE

# ==========================================
# 1. HARDCODED HARDWARE THRESHOLDS
# ==========================================
OPTIMAL_THRESHOLDS = {
    "sit comfortably": 0.80, 
    "drink coffee or tea": 0.25, 
    "serve wine": 0.25, 
    "cut food": 0.30, 
    "read": 0.25, 
    "tell the time": 0.25, 
    "bring the food": 0.30, 
    "take the photo": 0.25, 
    "water the plants": 0.25, 
    "extinguish fire": 0.25, 
    "get potatoes out of fire": 0.25, 
    "play music": 0.25, 
    "brush teeth": 0.25, 
    "play sports": 0.30
}

TASK_NAMES = list(OPTIMAL_THRESHOLDS.keys())

# ==========================================
# 2. LOAD DATASET & GROUND TRUTHS
# ==========================================
print("Building global image map... (This takes a few seconds)")
def build_image_map(img_dir):
    image_map = {}
    for root, _, files in os.walk(img_dir):
        for f in files:
            if f.endswith(('.jpg', '.jpeg', '.png')):
                try:
                    img_id = int(f.split('_')[-1].split('.')[0])
                    image_map[img_id] = os.path.join(root, f)
                except: pass
    return image_map

image_map = build_image_map('/content/datasets')

ann_search = glob.glob('/content/datasets/**/task_1_test.json', recursive=True)
if not ann_search:
    ann_search = glob.glob('/content/datasets/**/task_1_train.json', recursive=True)
ANN_DIR = os.path.dirname(ann_search[0]) if ann_search else None

print("Loading Ground Truth Annotations into Memory...")
GT_MAP = {i: {} for i in range(1, 15)}
if ANN_DIR and image_map:
    for i, task_name in enumerate(TASK_NAMES):
        task_id = i + 1
        json_path = os.path.join(ANN_DIR, f'task_{task_id}_test.json')
        if not os.path.exists(json_path):
            json_path = os.path.join(ANN_DIR, f'task_{task_id}_train.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
                for ann in data.get('annotations', []):
                    if float(ann.get('category_id', 0)) > 0: 
                        img_id = ann.get('image_id')
                        if img_id in image_map:
                            img_path = image_map[img_id]
                            if img_path not in GT_MAP[task_id]:
                                GT_MAP[task_id][img_path] = []
                            b = ann.get('bbox', [0, 0, 0, 0])
                            GT_MAP[task_id][img_path].append([b[0], b[1], b[0]+b[2], b[1]+b[3]])

def get_ordered_task_gallery():
    gallery = []
    for i, task_name in enumerate(TASK_NAMES):
        task_id = i + 1
        valid_images = list(GT_MAP[task_id].keys())
        if valid_images:
            gallery.append([random.choice(valid_images), task_name])
        else:
            gallery.append([random.choice(list(image_map.values())), task_name])
    return gallery

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

# ==========================================
# 3. PURE MATHEMATICAL PIPELINE & MODEL
# ==========================================
def generate_dense_boxes(img_size):
    boxes = []
    scales = [64, 128, 192, 256] 
    for scale in scales:
        stride = scale // 2 
        for y in range(0, img_size - scale + 1, stride):
            for x in range(0, img_size - scale + 1, stride):
                boxes.append([x, y, x + scale, y + scale])
    return torch.tensor(boxes, dtype=torch.float32)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Loading Task-Aware Golden Model...")
my_model = TaskAwareEdgeModel()
my_model.load_state_dict({k.replace('module.', ''): v for k, v in torch.load('/content/drive/MyDrive/true_universal_best.pt', map_location=device, weights_only=True).items()})
my_model.to(device).eval()

base_anchors = generate_dense_boxes(IMG_SIZE).to(device)

def automated_pipeline(gallery_state):
    stats = {task: {"Task": task, "Processed": 0, "Hits (TP)": 0, "False Positives": 0, "Misses (FN)": 0, "Accuracy": "0.0%"} for task in TASK_NAMES}
    
    # NEW: Calculates overall statistics across all 14 tasks
    def get_stats_df():
        df = pd.DataFrame(list(stats.values()))
        total_processed = df['Processed'].sum()
        total_tp = df['Hits (TP)'].sum()
        total_fp = df['False Positives'].sum()
        total_fn = df['Misses (FN)'].sum()
        
        overall_acc = f"{(total_tp / total_processed * 100):.1f}%" if total_processed > 0 else "0.0%"
        
        summary_row = pd.DataFrame([{
            "Task": "🏆 OVERALL SUMMARY",
            "Processed": total_processed,
            "Hits (TP)": total_tp,
            "False Positives": total_fp,
            "Misses (FN)": total_fn,
            "Accuracy": overall_acc
        }])
        
        # Append the summary row to the bottom of the table
        return pd.concat([df, summary_row], ignore_index=True)

    log_text = "Starting Hardware-Optimized Automated Stream...\n"
    initial_target_text = "### 🎯 Current Target: Initialization Standby..."
    
    yield None, get_stats_df(), log_text, initial_target_text
    
    for item in gallery_state:
        img_path = item[0]
        task_name = item[1]
        task_id_0indexed = TASK_NAMES.index(task_name)
        task_id_1indexed = task_id_0indexed + 1
        threshold = OPTIMAL_THRESHOLDS[task_name]
        
        current_target_text = f"### 🎯 Current Target: `{task_name}` (Threshold: {threshold:.2f})"
        
        orig_img = cv2.imread(img_path)
        if orig_img is None: continue
        orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = orig_img.shape[:2]
        
        gt_boxes = GT_MAP[task_id_1indexed].get(img_path, [])

        img_rgb = cv2.resize(orig_img, (IMG_SIZE, IMG_SIZE))
        transform = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        img_t = transform(img_rgb).unsqueeze(0).to(device)
        t_ids = torch.tensor([task_id_0indexed], dtype=torch.long).to(device)

        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                raw_scores = torch.sigmoid(my_model(img_t, [base_anchors], t_ids)).view(-1)

        keep_mask = raw_scores > threshold
        filtered_boxes = base_anchors[keep_mask]
        filtered_scores = raw_scores[keep_mask]

        is_true_hit = False
        is_false_positive = False

        for gt in gt_boxes:
            gx1, gy1, gx2, gy2 = map(int, gt)
            cv2.rectangle(orig_img, (gx1, gy1), (gx2, gy2), (255, 0, 0), 3) 
            cv2.putText(orig_img, "Ground Truth", (gx1, max(gy1-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        if len(filtered_boxes) > 0:
            keep_indices = ops.nms(filtered_boxes, filtered_scores, iou_threshold=0.3)
            final_boxes = filtered_boxes[keep_indices].cpu().tolist()
            final_scores = filtered_scores[keep_indices].cpu().tolist()

            sx, sy = orig_w / float(IMG_SIZE), orig_h / float(IMG_SIZE)
            for box, score in zip(final_boxes, final_scores):
                x1, y1 = int(box[0] * sx), int(box[1] * sy)
                x2, y2 = int(box[2] * sx), int(box[3] * sy)
                
                best_iou = 0
                for gt in gt_boxes:
                    iou = compute_iou([x1, y1, x2, y2], gt)
                    if iou > best_iou: best_iou = iou
                
                if best_iou >= 0.3:
                    is_true_hit = True
                    color = (0, 255, 0) 
                    label_prefix = "HIT"
                else:
                    is_false_positive = True
                    color = (0, 0, 255) 
                    label_prefix = "FP"

                cv2.rectangle(orig_img, (x1, y1), (x2, y2), color, 4)
                label = f"[{label_prefix}] {task_name}: {score:.2f}"
                cv2.putText(orig_img, label, (x1, max(y1-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        stats[task_name]["Processed"] += 1
        if is_true_hit:
            stats[task_name]["Hits (TP)"] += 1
            log_text = f"✅ [TRUE HIT]  Task: '{task_name}' (IoU > 0.3)\n" + log_text
        elif is_false_positive:
            stats[task_name]["False Positives"] += 1
            log_text = f"🟥 [FALSE POS] Task: '{task_name}' (Wrong Location)\n" + log_text
        else:
            stats[task_name]["Misses (FN)"] += 1
            log_text = f"❌ [MISS]      Task: '{task_name}' (No Detection)\n" + log_text
            
        acc = (stats[task_name]["Hits (TP)"] / stats[task_name]["Processed"]) * 100
        stats[task_name]["Accuracy"] = f"{acc:.1f}%"
        
        yield orig_img, get_stats_df(), log_text, current_target_text
        time.sleep(1.5)

    log_text = f"🏁 Stream Complete.\n" + log_text
    yield orig_img, get_stats_df(), log_text, "### 🏁 Stream Complete"

# ==========================================
# 4. GRADIO UI LAYOUT
# ==========================================
with gr.Blocks(title="DVCon Stage 2A: Automated Inference Stream") as interface:
    gr.Markdown("# 🚀 Software Golden Model: Automated Hardware Simulation")
    
    with gr.Accordion("ℹ️ How Geometric Accuracy is Evaluated Live", open=False):
        gr.Markdown("""
        * 🟦 **BLUE BOX (Ground Truth):** The actual dataset coordinates where the task occurs.
        * 🟩 **GREEN BOX (True Hit):** The FiLM-modulated network predicted a box that correctly overlaps the Ground Truth (IoU > 0.3).
        * 🟥 **RED BOX (False Positive):** The network predicted a box above threshold, but in the wrong location.
        * **MISS:** The network failed to predict any box above the optimal threshold.
        """)

    gallery_state = gr.State(get_ordered_task_gallery())

    with gr.Row():
        with gr.Column(scale=1):
            run_btn = gr.Button("▶️ Run Validation Stream", variant="primary", size="lg")
            shuffle_btn = gr.Button("🔀 Generate New Batch", variant="secondary")
            
            gr.Markdown("### 📊 Live Validation Analytics")
            
            # Initialize empty table that includes the Overall row
            initial_data = [{"Task": t, "Processed": 0, "Hits (TP)": 0, "False Positives": 0, "Misses (FN)": 0, "Accuracy": "0.0%"} for t in TASK_NAMES]
            initial_data.append({"Task": "🏆 OVERALL SUMMARY", "Processed": 0, "Hits (TP)": 0, "False Positives": 0, "Misses (FN)": 0, "Accuracy": "0.0%"})
            initial_df = pd.DataFrame(initial_data)
            
            analytics_table = gr.Dataframe(value=initial_df, interactive=False)
            console_log = gr.Textbox(label="Pipeline Log", lines=4, max_lines=4)

        with gr.Column(scale=2):
            target_label = gr.Markdown("### 🎯 Current Target: Initialization Standby...")
            output_image = gr.Image(type="numpy", label="Live Inference Output", height=650)

    gr.Markdown("---")
    gr.Markdown("### 🗂️ Current Image Queue (14 Tasks)")
    gallery = gr.Gallery(value=get_ordered_task_gallery(), columns=7, rows=2, object_fit="cover", height=200, show_label=False)

    def shuffle_action():
        new_data = get_ordered_task_gallery()
        return new_data, new_data 
        
    shuffle_btn.click(fn=shuffle_action, inputs=[], outputs=[gallery_state, gallery])
    run_btn.click(
        fn=automated_pipeline, 
        inputs=[gallery_state], 
        outputs=[output_image, analytics_table, console_log, target_label]
    )

if __name__ == "__main__":
    interface.launch(share=True)
