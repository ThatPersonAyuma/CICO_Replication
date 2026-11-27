import json

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from io import BytesIO
import pandas as pd

def visualize_image(df, index, model):
    row = df.iloc[index]

    # Decode image
    image_data = row["image"]

    if isinstance(image_data, dict):
        image = Image.open(
            BytesIO(image_data["bytes"])
        ).convert("RGB")
    else:
        image = Image.open(
            BytesIO(image_data)
        ).convert("RGB")

    objects = row["objects"]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)

    # Draw bounding boxes
    for bbox, category in zip(
        objects["bbox"],
        objects["category"]
    ):
        x_min, y_min, x_max, y_max = bbox

        class_id = int(category)
        label = names[str(class_id)]

        # Rectangle
        rect = patches.Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )

        ax.add_patch(rect)

        # Label
        ax.text(
            x_min,
            y_min - 5,
            label,
            color="white",
            fontsize=9,
            bbox=dict(
                facecolor="red",
                alpha=0.7
            )
        )

    ax.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    with open("datasets/classes.json", mode="r") as f:
        names = json.loads(f.read())
    df = pd.read_parquet("datasets/val1.parquet", engine="pyarrow")
    visualize_image(df, 3, names)