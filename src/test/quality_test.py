# Kodak Test will Test Compression Quality this include: compression performance and visual quality
import io
import os
from pathlib import Path
from time import perf_counter
from PIL import Image
import cv2
import numpy as np
import pandas as pd

from src.base_compression.jpeg import compress_jpeg_from_cico, reconstruct_image_from_tiles
from src.evaluation.comp_performance import get_bpp
from src.evaluation.visual import getMSSISM, getPSNR
from src.test.exec_time_keeper import ExecutionTimer

# region CONSTANT
KODAK_DIR = "datasets/kodak"
DATASET_DIR = "datasets"
COMPRESSED_OUTPUT_DIR = "compressed"
BASE_JPEG_QUALITY = 90
TILE_SIZE = 64
TIME_EXECT_OUTPUT = "time_exect.csv"
QUAL_EVAL_OUTPUT = "qual_eval.csv"
EVAL_OUTPUT_DIR = "result_eval"
# endregion

def compress_jpeg(image_path: str, width: int, height: int)->Image.Image:
    img = Image.open(image_path)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    buffer = io.BytesIO()
    with ExecutionTimer.measure():
        img.save(buffer, format="JPEG", quality=BASE_JPEG_QUALITY)

    buffer.seek(0)
    # Decode kembali ke objek Image.Image di luar timer
    with Image.open(buffer) as decoded:
        result_img = decoded.copy()

    return result_img
    
def compress_cicoj(image_path: str, width: int, height: int)->Image.Image:
    with ExecutionTimer.measure():
        compressed_results = compress_jpeg_from_cico(image_path=image_path, tile_size=TILE_SIZE)
        return reconstruct_image_from_tiles(compressed_results['tiles'], (width, height))
    
def compress_deepcod(image_path: str, width: int, height: int)->Image.Image:
    pass
    
def compress_cicoc(image_path: str, width: int, height: int)->Image.Image:
    pass
    

def converter(pil_image: Image.Image)->cv2.typing.MatLike:
    numpy_image = np.array(pil_image)

    # 2. Convert RGB to OpenCV's default BGR format
    cv_mat = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
    return cv_mat

def compress_dataset(dataset_name: str):
    compressions = {
        "comp_jpeg": compress_jpeg,
        "comp_cicoj": compress_cicoj,
        # "comp_deepcod": compress_deepcod,
        # "comp_cicoc": compress_cicoc,
    }
    output_dir = f"{COMPRESSED_OUTPUT_DIR}/{dataset_name}"
    for compression in compressions:
        os.makedirs(f"{output_dir}/{compression}", exist_ok=True)

    exec_time_rows = []
    valid_exts = (".png", ".jpg", ".jpeg")
    dataset_dir = f"{DATASET_DIR}/{dataset_name}" 
    for filename in sorted(os.listdir(dataset_dir)):
        path = os.path.join(dataset_dir, filename)
        if not os.path.isfile(path) or not filename.lower().endswith(valid_exts):
            continue

        original_image = Image.open(path)
        row = {"filename": filename}

        for compression, compression_algo in compressions.items():
            ExecutionTimer.restart()
            compressed_image = compression_algo(
                path, original_image.width, original_image.height
            )
            row[compression] = ExecutionTimer.get()

            saved_path = os.path.join(output_dir, compression, filename)
            compressed_image.save(saved_path)

        exec_time_rows.append(row)

    df_time = pd.DataFrame(exec_time_rows)
    return df_time


def eval(dataset_name: str):
    compressions = ["comp_jpeg", "comp_cicoj"]  # , "comp_deepcod", "comp_cicoc"]
    eval_rows = []
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    dataset_dir = f"{DATASET_DIR}/{dataset_name}" 
    output_dir = f"{COMPRESSED_OUTPUT_DIR}/{dataset_name}"
    for filename in sorted(os.listdir(dataset_dir)):
        path = os.path.join(dataset_dir, filename)
        if not os.path.isfile(path) or not filename.lower().endswith(valid_exts):
            continue

        original_image = Image.open(path)
        original_image_mat = converter(original_image)

        for compression in compressions:
            comp_path = os.path.join(output_dir, compression, filename)
            compressed_image = Image.open(comp_path)
            ci_image_mat = converter(compressed_image)

            mssism = getMSSISM(original_image_mat, ci_image_mat)
            pnsr = getPSNR(original_image_mat, ci_image_mat)
            bpp = get_bpp(comp_path)

            eval_rows.append({
                "filename": filename,
                "compression": compression,
                "mssism": mssism,
                "pnsr": pnsr,
                "bpp": bpp,
            })

    df_eval = pd.DataFrame(eval_rows)
    return df_eval

def run():
    # if (not os.path.exists(COMPRESSED_OUTPUT_DIR)):
        # Compress Dataset
    dataset_names = ["kodak", "cico", "cifar"]
    df_time_exec = pd.DataFrame()
    output_dir = Path(EVAL_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in dataset_names:
        df_time_exec = pd.concat([df_time_exec, compress_dataset(dataset_name=name)], ignore_index=True, sort=False)
    output_dir = Path("result_eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    df_time_exec.to_csv(f"{EVAL_OUTPUT_DIR}/{TIME_EXECT_OUTPUT}", index=False)
    # RUn eval
    df_eval = pd.DataFrame()
    for name in dataset_names:
        df_eval = pd.concat([df_eval, eval(dataset_name=name)], ignore_index=True, sort=False)
    df_eval.to_csv(f"{EVAL_OUTPUT_DIR}/{QUAL_EVAL_OUTPUT}", index=False)

    
if __name__=="__main__":
    run()