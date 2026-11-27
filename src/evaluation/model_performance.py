from pathlib import Path
from sklearn.metrics import accuracy_score
import pandas as pd
from ai.yolo_inference import get_model
from evaluation.model_performance import get_top1_prediction
# Top 1 accuracy
def get_top1_prediction(model, image_path: str)->int:
    results = model(image_path)

    # Get detections: x1, y1, x2, y2, confidence, class
    detections = results.xyxy[0]

    if len(detections) == 0:
        return -1

    # Select detection with highest confidence
    best_detection = detections[
        detections[:, 4].argmax()
    ]

    return int(best_detection[5].item())

def evaluate_dataset(image_dir, labels):
    y_true = []
    y_pred = []

    for _, row in labels.iterrows():
        image_path = Path(image_dir) / row["image"]

        if not image_path.exists():
            continue

        prediction = get_top1_prediction(model, image_path)

        y_true.append(int(row["label"]))
        y_pred.append(prediction)

    accuracy = accuracy_score(y_true, y_pred)

    return accuracy, len(y_true)


    
if __name__ == "__main__":
    model = get_model()
    # Load ground truth
    labels = pd.read_csv("dataset/labels.csv")

    # Evaluate each compression method
    datasets = {
        "Original": "dataset/original",
        "JPEG": "dataset/jpeg",
        "CICO-JPEG": "dataset/cico-j",
        "DeepCOD": "dataset/deepcod",
        "CICO-DeepCOD": "dataset/cico-c"
    }

    for name, directory in datasets.items():
        accuracy, total = evaluate_dataset(directory, labels)

        print(f"{name}:")
        print(f"  Top-1 Accuracy: {accuracy * 100:.2f}%")
        print(f"  Total Images: {total}")
    