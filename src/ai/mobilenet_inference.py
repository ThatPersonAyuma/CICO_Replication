import torch
from PIL import Image
import numpy as np
import json
import pandas as pd
from PIL import Image
from io import BytesIO

# 1. Build the model architecture (must match the saved weights)
def build_model(num_classes=10):
    # Example using torchvision MobileNetV2; match your exact training architecture
    from torchvision.models import mobilenet_v2
    model = mobilenet_v2(weights=None, num_classes=num_classes)
    return model

def load_model(model_path, device="cpu"):
    model = build_model(num_classes=10)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    # Handle checkpoints wrapped in a dict (e.g., {"state_dict": ...} or {"model": ...})
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    elif isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    # Strip "module." prefix if saved from DataParallel
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()  # Always set to eval mode for inference (disables Dropout & BatchNorm updates)
    return model

def preprocess_image(image_path, device="cpu"):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((32, 32))  # Resolusi input standar CIFAR-10
    arr = np.array(img).astype(np.float32) / 255.0

    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)
    arr = (arr - mean) / std

    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0).to(device)

if __name__ == "__main__":
    
    model_path = "src/ai/models/cifar10_mobilenetv2_x1_0-fe6a5b48.pt"
    image_path = "datasets/kodak/kodim05.png"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open("datasets/cifar_labels.json", mode="r") as f:
        names = json.loads(f.read())
    model = load_model(model_path, device=device)
    df = pd.read_parquet("datasets/cifar.parquet", engine="pyarrow")
    with torch.no_grad():
        for i in range(len(df)):
            image_bytes = df["img"].iloc[i]['bytes']
            input_image = preprocess_image(BytesIO(image_bytes), device=device)
            output = model(input_image)
            probs = torch.softmax(output, dim=1)
            pred_class = probs.argmax(dim=1).item()
            print(f"predict: {names[str(pred_class)]} ({probs[0, pred_class].item():.2%})\nlabel: {names[str(df['label'].iloc[i])]}")