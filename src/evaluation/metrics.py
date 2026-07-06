# считаем mAP через torchmetrics
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    for images, targets in dataloader:
        images = [im.to(device) for im in images]
        preds = model(images)
        preds = [{k: v.cpu() for k, v in p.items()} for p in preds]
        metric.update(preds, targets)
    result = metric.compute()
    return {k: (v.item() if v.numel() == 1 else v.tolist()) for k, v in result.items()}
