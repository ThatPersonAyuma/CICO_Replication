# Kodak Test will Test Compression Quality this include: compression performance and visual quality
import os
from time import perf_counter
from PIL import Image
import cv2
import numpy as np

from base_compression.jpeg import compress_jpeg_from_cico, dynamic_tile_jpeg_compression, reconstruct_image_from_tiles
from evaluation.comp_performance import get_bpp
from evaluation.visual import getMSSISM, getPSNR
# region CONSTANT
KODAK_DIR = "datasets/kodak"
KODAK_OUTPUT = "compressed/kodak"
COMPRESSED_OUTPUT = "compressed"
TILE_CONFIG = 
# endregion

def compress_jpeg(ori_img: Image.Image)->Image.Image:
    
    
def compress_cicoj(ori_img: Image.Image)->Image.Image:
    start = perf_counter()
    compressedImage = compression_algo(original_image)
    end = perf_counter()
    exec_time_data.update({compression:start-end})
    compress_jpeg_from_cico()
    
def compress_deepcod(ori_img: Image.Image)->Image.Image:
    
    
def compress_cicoc(ori_img: Image.Image)->Image.Image:
    
    

def converter(pil_image: Image.Image)->cv2.typing.MatLike:
    numpy_image = np.array(pil_image)

    # 2. Convert RGB to OpenCV's default BGR format
    cv_mat = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
    return cv_mat

def compress_dataset():
    compressions = {
        "comp_jpeg": compress_jpeg,
        "comp_cicoj": compress_cicoj,
        "comp_deepcod": compress_deepcod,
        "comp_cicoc": compress_cicoc,
    }
    exec_time_datas = {}
    for filename in os.listdir(KODAK_DIR):
        path = f"{KODAK_DIR}/{filename}"
        original_image = Image.open(path)
        exec_time_data = {}
        for compression in compressions:
            # Calculate Exec Time
            compression_algo = compressions[compression]
            compressedImage = compression_algo(original_image)
            # Save Compressed Image
            saved_path = f"{KODAK_OUTPUT}/{compression}/{filename}"
            compressedImage.save(saved_path)
        # Append time exec
        exec_time_datas.update({filename: exec_time_data})
    
def eval():
    compressions = ["comp_jpeg", "comp_cicoj", "comp_deepcod", "comp_cicoc"]
    eval_datas = {}
    for filename in os.listdir(KODAK_DIR):
        path = f"{KODAK_DIR}/{filename}"
        original_image = Image.open(path)
        original_image_mat = converter(original_image)
        eval_data = {}
        for compression in compressions:
            comp_path = f"{KODAK_DIR}/{compression}/{filename}"
            compressed_image = Image.open(comp_path)
            ci_image_mat = converter(compressed_image)
            mssism = getMSSISM(original_image_mat, ci_image_mat)
            pnsr = getPSNR(original_image_mat, ci_image_mat)
            bpp = get_bpp(comp_path)
            eval_data.update({compression: {
                "mssism":mssism,
                "pnsr":pnsr,
                "bpp":bpp
            }})
        eval_datas.update({filename: eval_data})
    
def run():
    if (not os.path.exists(COMPRESSED_OUTPUT)):
        # Compress Dataset
        compress_dataset()
    # RUn eval
    eval()
    
if __name__=="__main__":
    run()