# графики по логам обучения + итоговое сравнение
# python -m src.utils.utils
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

MODELS = ["yolov5", "yolov8", "faster_rcnn", "ssd", "retinanet"]


def load_log(path):
    with path.open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def plot_curves(logs, key, ylabel, out):
    plt.figure(figsize=(8, 5))
    for name, hist in logs.items():
        plt.plot([h["epoch"] for h in hist], [h[key] for h in hist],
                 marker="o", markersize=3, label=name)
    plt.xlabel("Эпоха")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def main(cfg_path):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    results = Path(cfg["results_dir"])
    plots = results / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    logs = {}
    for m in MODELS:
        p = results / "logs" / (m + ".csv")
        if p.exists():
            logs[m] = load_log(p)

    plot_curves(logs, "train_loss", "Train loss", plots / "loss_curves.png")
    plot_curves(logs, "mAP", "mAP@[.5:.95]", plots / "map_curves.png")

    summary = []
    for m, hist in logs.items():
        summary.append({"model": m,
                        "best_mAP": max(h["mAP"] for h in hist),
                        "best_mAP50": max(h["mAP50"] for h in hist)})
    summary.sort(key=lambda r: -r["best_mAP"])

    with (plots / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "best_mAP", "best_mAP50"])
        w.writeheader()
        w.writerows(summary)

    # столбчатая диаграмма для сравнения
    names = [r["model"] for r in summary]
    x = range(len(names))
    plt.figure(figsize=(8, 5))
    plt.bar([i - 0.2 for i in x], [r["best_mAP"] for r in summary], width=0.4, label="mAP@[.5:.95]")
    plt.bar([i + 0.2 for i in x], [r["best_mAP50"] for r in summary], width=0.4, label="mAP@0.5")
    plt.xticks(list(x), names, rotation=15)
    plt.ylabel("mAP")
    plt.title("Сравнение моделей (KITTI)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots / "comparison.png", dpi=150)
    plt.close()

    for r in summary:
        print("%-12s mAP=%.4f mAP50=%.4f" % (r["model"], r["best_mAP"], r["best_mAP50"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    main(p.parse_args().config)
