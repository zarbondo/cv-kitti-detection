# подготовка kitti: парсим лейблы, делим на train/val, делаем yolo формат
# запуск: python -m src.dataset.prepare
import argparse
import json
import random
import shutil
from pathlib import Path

import yaml
from PIL import Image

# в kitti 8 классов, сводим к 3 как обычно делают
CLASS_MAP = {
    "Car": "Car", "Van": "Car", "Truck": "Car",
    "Pedestrian": "Pedestrian", "Person_sitting": "Pedestrian",
    "Cyclist": "Cyclist",
}


def parse_label(path, class_to_id):
    boxes = []
    for line in path.read_text().strip().splitlines():
        parts = line.split()
        cls = CLASS_MAP.get(parts[0])
        if cls is None:  # Tram, Misc, DontCare пропускаем
            continue
        x1, y1, x2, y2 = map(float, parts[4:8])
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append({"label": class_to_id[cls], "bbox": [x1, y1, x2, y2]})
    return boxes


def to_yolo(boxes, w, h):
    # yolo хочет нормированные cx cy w h
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append("%d %.6f %.6f %.6f %.6f" % (b["label"], cx, cy, bw, bh))
    return "\n".join(lines)


def main(cfg_path):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    random.seed(cfg["seed"])

    classes = cfg["data"]["classes"]
    class_to_id = {c: i for i, c in enumerate(classes)}

    raw = Path(cfg["data"]["raw_dir"])
    img_dir = raw / "training/image_2"
    lbl_dir = raw / "training/label_2"
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    samples = []
    for img_path in sorted(img_dir.glob("*.png")):
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        boxes = parse_label(lbl_path, class_to_id)
        if not boxes:
            continue
        w, h = Image.open(img_path).size
        samples.append({"image": str(img_path), "width": w, "height": h, "boxes": boxes})

    random.shuffle(samples)
    if cfg["data"]["max_images"]:
        samples = samples[:cfg["data"]["max_images"]]

    n_val = int(len(samples) * cfg["data"]["val_size"])
    split = {"val": samples[:n_val], "train": samples[n_val:]}
    print("train:", len(split["train"]), "val:", len(split["val"]))

    (out / "annotations.json").write_text(json.dumps({"classes": classes, **split}))

    # отдельно раскладываем в формате yolo для ultralytics
    yolo = out / "yolo"
    for part in split:
        (yolo / "images" / part).mkdir(parents=True, exist_ok=True)
        (yolo / "labels" / part).mkdir(parents=True, exist_ok=True)
        for s in split[part]:
            src_img = Path(s["image"])
            shutil.copy(src_img, yolo / "images" / part / src_img.name)
            txt = to_yolo(s["boxes"], s["width"], s["height"])
            (yolo / "labels" / part / (src_img.stem + ".txt")).write_text(txt)

    data_yaml = {
        "path": str(yolo.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: c for i, c in enumerate(classes)},
    }
    (yolo / "data.yaml").write_text(yaml.dump(data_yaml))
    print("ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    main(p.parse_args().config)
