import os

from PIL import Image
# BPP (Bit per Pixel)
def get_bpp(image_path: str)->float:
    file_size = os.path.getsize(image_path)
    image = Image.open(image_path)
    return (file_size)/(image.width * image.height)
# Execution Time (use time perf)
# Use perf.counter to calculate exec time
