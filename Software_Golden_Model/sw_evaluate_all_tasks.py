import torch
import json, os, cv2, glob
import torchvision.transforms as T
from collections import defaultdict
from dataset import build_image_map
from model import TaskAwareEdgeModel, GeometricLogic
from config import IMG_SIZE 

# Drive Path
MODEL_PT = '/content/drive/MyDrive/true_universal_best.pt'
DEFAULT_THRESHOLD = 0.30

TASK_NAMES = {
    1: "sit comfortably", 2: "drink coffee or tea", 3: "serve wine", 4: "cut food", 5: "read",
    6: "tell the time", 7: "bring the food", 8: "take the photo", 9: "water the plants",
    10: "extinguish fire", 11: "get potatoes out of fire", 12: "play music", 13: "brush teeth", 14: "play sports"
}

COCO_ID_TO_NAME = {
    1: 'person', 44: 'bottle', 46: 'wine glass', 47: 'cup', 49: 'knife', 62: 'chair', 63: 'couch',
    67: 'dining table', 77: 'cell phone', 84: 'book', 85: 'clock', 90: 'toothbrush'
}

def evaluate_one_task_scene_aware(model, task_id_1indexed, test_json, image_map, device, threshold=DEFAULT_THRESHOLD):
    task_id_0 = task_id_1indexed - 1
    logic = GeometricLogic()
    with open(test_json) as f: data = json.load(f)

    anns = data.get('annotations', [])
    if not anns: return {'task_id': task_id_1indexed, 'task_name': TASK_NAMES[task_id_1indexed], 'error': 'JSON is empty!'}

    scenes = defaultdict(list)
    for ann in anns: scenes[ann['image_id']].append(ann)

    all_scores, all_labels = [], []
    TRANSFORM = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    matched_images = 0
    model.eval()
    with torch.no_grad():
        for image_id, annotations in scenes.items():
            path = image_map.get(int(image_id))
            if not path: continue

            img = cv2.imread(path)
            if img is None: continue
            matched_images += 1

            orig_h, orig_w = img.shape[:2]

            img_rgb = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            img_t = TRANSFORM(img_rgb).unsqueeze(0).to(device)

            sx, sy = float(IMG_SIZE) / orig_w, float(IMG_SIZE) / orig_h
            scene_boxes, scene_labels, scene_names = [], [], []

            for ann in annotations:
                b = ann.get('bbox', [0, 0, 0, 0])
                scene_boxes.append([max(0.0, b[0]*sx), max(0.0, b[1]*sy), min(float(IMG_SIZE), (b[0]+b[2])*sx), min(float(IMG_SIZE), (b[1]+b[3])*sy)])
                scene_labels.append(float(ann.get('category_id', 0)))
                scene_names.append(COCO_ID_TO_NAME.get(int(ann.get('COCO_category_id', 0)), 'unknown'))

            if not scene_boxes: continue
            boxes_tensor = torch.tensor(scene_boxes, dtype=torch.float32)
            t_ids = torch.tensor([task_id_0], dtype=torch.long).to(device)

            with torch.amp.autocast('cuda'):
                raw = torch.sigmoid(model(img_t, [boxes_tensor], t_ids)).view(-1).cpu().tolist()

            boosted = logic.boost_scores(task_id_1indexed, scene_boxes, scene_names, raw)
            all_scores.extend([min(s, 1.0) for s in boosted])
            all_labels.extend(scene_labels)

    if not all_labels: return {'task_id': task_id_1indexed, 'task_name': TASK_NAMES[task_id_1indexed], 'error': f'Matched {matched_images} images'}

    y_scores, y_true = torch.tensor(all_scores), torch.tensor([int(l) for l in all_labels])
    
    # Run the sweep to find the absolute best threshold
    best_f1, best_t = 0.0, threshold
    for t in [i/100 for i in range(5, 95, 5)]:
        preds = (y_scores > t).long()
        tp = ((preds==1) & (y_true==1)).sum().item()
        p, r = tp / (tp + ((preds==1) & (y_true==0)).sum().item() + 1e-8), tp / (tp + ((preds==0) & (y_true==1)).sum().item() + 1e-8)
        f1 = 2*p*r / (p+r+1e-8)
        if f1 > best_f1: 
            best_f1, best_t = f1, t

    # Calculate metrics at the default threshold for comparison
    preds = (y_scores > threshold).long()
    tp = ((preds==1) & (y_true==1)).sum().item()
    p, r = tp / (tp + ((preds==1) & (y_true==0)).sum().item() + 1e-8), tp / (tp + ((preds==0) & (y_true==1)).sum().item() + 1e-8)
    def_f1 = 2*p*r / (p+r+1e-8)

    return {
        'task_id': task_id_1indexed, 
        'task_name': TASK_NAMES[task_id_1indexed], 
        'n_positives': int(y_true.sum().item()), 
        'def_p': p, 
        'def_r': r, 
        'def_f1': def_f1, 
        'best_f1': best_f1,
        'best_t': best_t  # NOW WE RETURN THE BEST THRESHOLD
    }

def evaluate_all():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Hunting for evaluation files...")
    ann_candidates = glob.glob('/content/datasets/**/task_1_test.json', recursive=True)
    if not ann_candidates: return print("❌ ERROR: Could not find any _test.json files!")

    best_ann_file = max(ann_candidates, key=os.path.getsize)
    ANN_DIR = os.path.dirname(best_ann_file)
    print(f"✅ Found Test Annotations at: {ANN_DIR}")

    print("Building global image map... (This takes a few seconds)")
    IMG_DIR = '/content/datasets'
    image_map = build_image_map(IMG_DIR)
    print(f"Mapped {len(image_map)} images.")

    print("\nLoading model from Google Drive...")
    model = TaskAwareEdgeModel()
    model.load_state_dict({k.replace('module.', ''): v for k, v in torch.load(MODEL_PT, map_location=device, weights_only=True).items()})
    model.to(device).eval()

    # Updated Table Header
    print(f"\n{'='*88}")
    print(f"{'Task':>4}  {'Name':<28}  {'N+':>5} | {'Def P':>5}  {'Def R':>5}  {'Def F1':>6} | {'Best F1':>7}  {'Best Thresh':>11}")
    print(f"{'='*88}")

    results = [evaluate_one_task_scene_aware(model, t, os.path.join(ANN_DIR, f'task_{t}_test.json'), image_map, device) for t in range(1, 15) if os.path.exists(os.path.join(ANN_DIR, f'task_{t}_test.json'))]

    for r in results:
        if 'error' in r:
            print(f"  {r['task_id']:2d}  {r['task_name']:<28}  --- ERROR: {r['error']} ---")
            continue
        # Updated Print Statement to show Best Thresh
        print(f"  {r['task_id']:2d}  {r['task_name']:<28}  {r['n_positives']:>5} | {r['def_p']:>5.3f}  {r['def_r']:>5.3f}  {r['def_f1']:>6.3f} | {r['best_f1']:>7.3f}  {r['best_t']:>11.2f}")

if __name__ == '__main__':
    evaluate_all()
