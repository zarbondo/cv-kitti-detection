# обучение torchvision моделей
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset.dataset import KittiDetection, collate_fn
from src.evaluation.metrics import evaluate
from src.models import torchvision_models


def train_torchvision(model_name, cfg):
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])

    ann = Path(cfg["data"]["processed_dir"]) / "annotations.json"
    train_ds = KittiDetection(ann, "train", augment=True)
    val_ds = KittiDetection(ann, "val")
    num_classes = len(train_ds.classes) + 1  # фон

    train_dl = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                          num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn)

    model = torchvision_models.build(model_name, num_classes).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"]["amp"])

    results_dir = Path(cfg["results_dir"])
    log_path = results_dir / "logs" / (model_name + ".csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_map = 0
    history = []
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        total_loss = 0
        n = 0
        t0 = time.time()
        for images, targets in train_dl:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=cfg["train"]["amp"]):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            n += 1
        scheduler.step()

        train_loss = total_loss / n
        metrics = evaluate(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                        "mAP": round(metrics["map"], 4),
                        "mAP50": round(metrics["map_50"], 4)})
        print("%s epoch %d/%d loss=%.4f mAP=%.4f mAP50=%.4f (%.0fs)" % (
            model_name, epoch, cfg["train"]["epochs"], train_loss,
            metrics["map"], metrics["map_50"], time.time() - t0))

        # сохраняем лучшую по mAP
        if metrics["map"] > best_map:
            best_map = metrics["map"]
            torch.save(model.state_dict(), results_dir / (model_name + "_best.pt"))

    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    return {"model": model_name, "best_mAP": best_map, "final": history[-1]}
