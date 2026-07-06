# рисуем предсказания модели на валидационных картинках
# python -m src.utils.visualize --model faster_rcnn
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import yaml

from src.dataset.dataset import KittiDetection
from src.models import torchvision_models

COLORS = ["red", "blue", "green"]


@torch.no_grad()
def main(model_name, n, cfg_path, threshold=0.5):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ann = Path(cfg["data"]["processed_dir"]) / "annotations.json"
    ds = KittiDetection(ann, "val")
    num_classes = len(ds.classes) + 1

    model = torchvision_models.build(model_name, num_classes)
    weights = Path(cfg["results_dir"]) / (model_name + "_best.pt")
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()

    fig, axes = plt.subplots(n, 1, figsize=(10, 3.2 * n))
    for ax, idx in zip(axes, range(n)):
        img, _ = ds[idx]
        pred = model([img.to(device)])[0]
        ax.imshow(img.permute(1, 2, 0).cpu())
        for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
            if score < threshold:
                continue
            x1, y1, x2, y2 = box.cpu()
            cls = ds.classes[label.item() - 1]
            color = COLORS[(label.item() - 1) % 3]
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                           fill=False, color=color, lw=1.5))
            ax.text(x1, y1 - 3, "%s %.2f" % (cls, score), color=color, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    out = Path(cfg["results_dir"]) / "plots" / ("preds_" + model_name + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    print("saved:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["faster_rcnn", "ssd", "retinanet"])
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--config", default="configs/default.yaml")
    a = p.parse_args()
    main(a.model, a.n, a.config)
