# датасет для torchvision моделей (faster rcnn, ssd, retinanet)
import json
import random
from pathlib import Path

import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset


class KittiDetection(Dataset):
    # метки +1 потому что 0 у torchvision это фон

    def __init__(self, annotations_json, split="train", augment=False):
        data = json.loads(Path(annotations_json).read_text())
        self.samples = data[split]
        self.classes = data["classes"]
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = Image.open(s["image"]).convert("RGB")
        boxes = torch.tensor([b["bbox"] for b in s["boxes"]], dtype=torch.float32)
        labels = torch.tensor([b["label"] + 1 for b in s["boxes"]], dtype=torch.int64)

        # аугментация - горизонтальный флип с вероятностью 0.5
        if self.augment and random.random() < 0.5:
            img = F.hflip(img)
            w = s["width"]
            boxes = boxes[:, [2, 1, 0, 3]]
            boxes[:, 0] = w - boxes[:, 0]
            boxes[:, 2] = w - boxes[:, 2]

        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor(idx)}
        return F.to_tensor(img), target


def collate_fn(batch):
    return tuple(zip(*batch))
