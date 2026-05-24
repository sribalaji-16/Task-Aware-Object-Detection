import os, json, cv2
import torch
from torch.utils.data import Dataset
from config import IMG_SIZE, GRID_SIZE

# 🚨 THE FIX: Stop OpenCV from thread-thrashing
cv2.setNumThreads(0)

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

class UniversalDVConDataset(Dataset):
    def __init__(self, task_json_dict, img_dir, image_map):
        self.image_map = image_map
        grouped_data = {}

        for task_id_0indexed, json_path in task_json_dict.items():
            if not os.path.exists(json_path): continue
            with open(json_path, 'r') as f:
                data = json.load(f)
                for ann in data.get('annotations', []):
                    img_id = ann.get('image_id')
                    if img_id in self.image_map:
                        key = (img_id, task_id_0indexed)
                        if key not in grouped_data:
                            grouped_data[key] = []
                            
                        # Keep full context (both preferred 1.0 and background 0.0 annotations)
                        grouped_data[key].append({
                            'bbox': ann.get('bbox', [0,0,0,0]),
                            'is_preferred': float(ann.get('category_id', 0))
                        })
                        
        self.samples = []
        for (img_id, task_id), objs in grouped_data.items():
            self.samples.append({
                'image_id': img_id,
                'task_id': task_id,
                'objects': objs
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        path = self.image_map[s['image_id']]
        img = cv2.imread(path)
        
        if img is None:
            # 🛠️ FIX 2: Return uint8 tensor to align with normal path and avoid type errors during torch.stack
            img_t = torch.zeros((3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
            orig_w, orig_h = IMG_SIZE, IMG_SIZE
        else:
            orig_h, orig_w = img.shape[:2]
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img).permute(2, 0, 1).contiguous()

        target_grid = torch.zeros((5, GRID_SIZE, GRID_SIZE), dtype=torch.float32)
        CELL_SIZE = float(IMG_SIZE) / GRID_SIZE
        sx, sy = float(IMG_SIZE) / orig_w, float(IMG_SIZE) / orig_h

        # Sort objects so preferred ones layer over background entries natively
        sorted_objs = sorted(s['objects'], key=lambda x: x['is_preferred'])

        for obj in sorted_objs:
            b = obj['bbox']
            x1, y1 = max(0.0, b[0] * sx), max(0.0, b[1] * sy)
            x2, y2 = min(float(IMG_SIZE), (b[0] + b[2]) * sx), min(float(IMG_SIZE), (b[1] + b[3]) * sy)
            
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            w, h = x2 - x1, y2 - y1
            
            if w > 0 and h > 0:
                grid_x = int(cx / CELL_SIZE)
                grid_y = int(cy / CELL_SIZE)
                grid_x = max(0, min(GRID_SIZE - 1, grid_x))
                grid_y = max(0, min(GRID_SIZE - 1, grid_y))

                cx_local = (cx / CELL_SIZE) - grid_x
                cy_local = (cy / CELL_SIZE) - grid_y

                target_grid[0, grid_y, grid_x] = obj['is_preferred']
                target_grid[1, grid_y, grid_x] = cx_local
                target_grid[2, grid_y, grid_x] = cy_local
                target_grid[3, grid_y, grid_x] = w / float(IMG_SIZE)
                target_grid[4, grid_y, grid_x] = h / float(IMG_SIZE)

        return {
            'image': img_t,
            'target_grid': target_grid,
            'task_id': torch.tensor(s['task_id'], dtype=torch.long)
        }

def collate_fn(batch):
    images = torch.stack([b['image'] for b in batch], dim=0)
    targets = torch.stack([b['target_grid'] for b in batch], dim=0)
    task_ids = torch.stack([b['task_id'] for b in batch], dim=0)
    return {
        'images': images,    # 🛠️ FIX 1: Map to plural 'images' to cleanly resolve train.py key requirements
        'targets': targets,
        'task_ids': task_ids
    }
