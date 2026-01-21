import torch
from ultralytics import YOLO
import ultralytics.nn.modules.conv
import ultralytics.nn.modules.block
import ultralytics.nn.modules.head

# Allow Ultralytics classes for PyTorch 2.6+
torch.serialization.add_safe_globals([
    torch.nn.modules.container.Sequential,
    ultralytics.nn.modules.conv.Conv,
    torch.nn.modules.conv.Conv2d,
    torch.nn.modules.batchnorm.BatchNorm2d,
    torch.nn.modules.activation.SiLU,
    ultralytics.nn.modules.block.C2f,
    torch.nn.modules.container.ModuleList,
    ultralytics.nn.modules.block.Bottleneck,
    ultralytics.nn.modules.block.SPPF,
    torch.nn.modules.pooling.MaxPool2d,
    torch.nn.modules.upsampling.Upsample,
    ultralytics.nn.modules.conv.Concat,
    ultralytics.nn.modules.head.Detect,
    ultralytics.nn.modules.block.DFL,
    ultralytics.nn.tasks.DetectionModel,
])

# Load YOLO safely
yolo = YOLO("/content/best.pt")

def compute_active_pooja(detections):
    score = 0.0
    reasons = []

    if detections.get("lamp_lit", 0) > 0 or detections.get("lamp", 0) > 0:
        score += 0.6
    else:
        reasons.append("No lit lamp detected")


    if detections.get("flowers", 0) > 0:
        score += 0.25

    if detections.get("incense", 0) > 0:
        score += 0.15

    return min(score, 1.0), reasons

def get_object_score(image_path):
    results = yolo(image_path)[0]

    detections = {}
    for box in results.boxes:
        cls = results.names[int(box.cls)]
        detections[cls] = detections.get(cls, 0) + 1

    object_score = min(len(detections) / 3, 1.0)

    active_pooja_score, active_reasons = compute_active_pooja(detections)

    return object_score, active_pooja_score, active_reasons




