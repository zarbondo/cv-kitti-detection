# обучение yolo через ultralytics
import csv
import shutil
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = {
    "yolov5": "yolov5su.pt",
    "yolov8": "yolov8n.pt",
}


def train_yolo(model_name, cfg):
    data_yaml = Path(cfg["data"]["processed_dir"]) / "yolo" / "data.yaml"
    results_dir = Path(cfg["results_dir"])

    model = YOLO(WEIGHTS[model_name])
    model.train(
        data=str(data_yaml),
        epochs=cfg["train"]["epochs"],
        imgsz=cfg["train"]["img_size"],
        batch=cfg["train"]["batch_size"],
        seed=cfg["seed"],
        project=str(results_dir / "yolo_runs"),
        name=model_name,
        exist_ok=True,
    )

    # переводим results.csv ultralytics в наш общий формат логов
    run_dir = results_dir / "yolo_runs" / model_name
    log_path = results_dir / "logs" / (model_name + ".csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    history = []
    with (run_dir / "results.csv").open() as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v for k, v in row.items()}
            history.append({
                "epoch": int(float(row["epoch"])),
                "train_loss": round(float(row["train/box_loss"]) + float(row["train/cls_loss"]), 4),
                "mAP": round(float(row["metrics/mAP50-95(B)"]), 4),
                "mAP50": round(float(row["metrics/mAP50(B)"]), 4),
            })
    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    best = max(h["mAP"] for h in history)
    shutil.copy(run_dir / "weights" / "best.pt", results_dir / (model_name + "_best.pt"))
    return {"model": model_name, "best_mAP": best, "final": history[-1]}
