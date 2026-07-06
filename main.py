# точка входа
# python main.py --model yolov8
# python main.py --all
import argparse
import json
from pathlib import Path

import yaml

from src.training.train import train_torchvision
from src.training.train_yolo import train_yolo

TORCHVISION_MODELS = ["faster_rcnn", "ssd", "retinanet"]
YOLO_MODELS = ["yolov5", "yolov8"]
ALL_MODELS = YOLO_MODELS + TORCHVISION_MODELS


def run(model_name, cfg):
    if model_name in YOLO_MODELS:
        return train_yolo(model_name, cfg)
    return train_torchvision(model_name, cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=ALL_MODELS)
    p.add_argument("--all", action="store_true")
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    models = ALL_MODELS if args.all else [args.model]
    if models == [None]:
        p.error("нужно --model или --all")

    summary = []
    for m in models:
        print("---", m, "---")
        summary.append(run(m, cfg))

    # дописываем результаты в summary.json
    out = Path(cfg["results_dir"]) / "summary.json"
    old = json.loads(out.read_text()) if out.exists() else []
    old = [s for s in old if s["model"] not in [x["model"] for x in summary]]
    out.write_text(json.dumps(old + summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
