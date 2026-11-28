import io

from PIL import Image
import cv2
import numpy as np
import pandas as pd
import os
def setup():
    dataset_paths = {
        "cifar": ("img", "datasets/cifar.parquet"),
        "cico": ("image", "datasets/coco_val1.parquet")
    }
    for dataset_name in dataset_paths:
        if (not os.path.exists(f"datasets/{dataset_name}")):
            os.makedirs(f"datasets/{dataset_name}")
    for dataset_name in dataset_paths:
        key, path = dataset_paths[dataset_name]
        df = pd.read_parquet(path, engine="pyarrow")
        for i in range(min(len(df), 25)):
            image_bytes = df[key].iloc[i]['bytes']
            
            img = Image.open(io.BytesIO(image_bytes))
            filename = f"datasets/{dataset_name}/{dataset_name}_{i}.png"
            img.save(filename)

if __name__=="__main__":
    setup()
