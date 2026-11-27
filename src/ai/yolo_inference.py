import json

import torch

def get_model():
    # Load pretrained YOLOv5s
    model = torch.hub.load(
        "ultralytics/yolov5",
        "yolov5s",
        pretrained=True,
        device="cpu"
    )

    # Konfigurasi inference
    model.conf = 0.25  # Confidence threshold
    model.iou = 0.45   # IoU threshold
    return model

if __name__ == "__main__":
    model = get_model()
    # with open("datasets/classes.json", "w") as f:
    #     json.dump(model.names, f)