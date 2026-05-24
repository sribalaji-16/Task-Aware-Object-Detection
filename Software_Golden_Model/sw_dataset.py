import os, json, cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from config import IMG_SIZE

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
        self.samples = []
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        for task_id_0indexed, json_path in task_json_dict.items():
            if not os.path.exists(json_path): continue
            with open(json_path, 'r') as f:
                data = json.load(f)
                for ann in data.get('annotations', []):
                    img_id = ann.get('image_id')
                    if img_id in self.image_map:
                        self.samples.append({
                            'image_id': img_id,
                            'task_id': task_id_0indexed,
                            'bbox': ann.get('bbox', [0,0,0,0]),
                            'category_id': float(ann.get('category_id', 0))
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        path = self.image_map[s['image_id']]
        img = cv2.imread(path)
        if img is None:
            img = torch.zeros((3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8).numpy()
            orig_w, orig_h = IMG_SIZE, IMG_SIZE
        else:
            orig_h, orig_w = img.shape[:2]

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_t = self.transform(img)

        b = s['bbox']
        sx, sy = float(IMG_SIZE) / orig_w, float(IMG_SIZE) / orig_h
        x1, y1 = max(0.0, b[0] * sx), max(0.0, b[1] * sy)
        x2, y2 = min(float(IMG_SIZE), (b[0] + b[2]) * sx), min(float(IMG_SIZE), (b[1] + b[3]) * sy)

        return {
            'image': img_t,
            'box': torch.tensor([x1, y1, x2, y2], dtype=torch.float32),
            'label': torch.tensor(s['category_id'], dtype=torch.float32),
            'task_id': torch.tensor(s['task_id'], dtype=torch.long)
        }

def collate_fn(batch):
    images = torch.stack([b['image'] for b in batch], dim=0)
    boxes = [b['box'] for b in batch]
    labels = torch.stack([b['label'] for b in batch], dim=0)
    task_ids = torch.stack([b['task_id'] for b in batch], dim=0)
    return {'images': images, 'boxes': boxes, 'labels': labels, 'task_ids': task_ids}
