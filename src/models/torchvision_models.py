# модели из torchvision, берем предобученные на coco и меняем голову под наши классы
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.models.detection import _utils as det_utils


def faster_rcnn(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_feats = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feats, num_classes)
    return model


def ssd300(num_classes):
    model = torchvision.models.detection.ssd300_vgg16(weights="DEFAULT")
    in_channels = det_utils.retrieve_out_channels(model.backbone, (300, 300))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = SSDClassificationHead(in_channels, num_anchors, num_classes)
    return model


def retinanet(num_classes):
    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(weights="DEFAULT")
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256, num_anchors=num_anchors, num_classes=num_classes)
    return model


FACTORY = {"faster_rcnn": faster_rcnn, "ssd": ssd300, "retinanet": retinanet}


def build(name, num_classes):
    # num_classes уже с учетом фона
    return FACTORY[name](num_classes)
