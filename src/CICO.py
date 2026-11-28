import sys
from pathlib import Path

import cv2

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.context_derivation import extract_quality_grid, normalize_quality_grid
from src.base_compression.compressai_codec import compress_image, decompress_image
from src.base_compression.compressai_cico import compress_with_context, decompress_with_context


def compress_cico(
    image_path,
    use_cico=True,
    arch="bmshj2018-hyperprior",
    quality=4,
    tile_size=64,
    min_quality=1,
    max_quality=None,
):
    if use_cico:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        grid = normalize_quality_grid(extract_quality_grid(img, tile_size=tile_size, pad=True))
        compressed = compress_with_context(
            img,
            arch=arch,
            tile_size=tile_size,
            minimum_quality=min_quality,
            maximum_quality=max_quality,
            quality_grid=grid,
            normalize_quality=False,
            channel_order="bgr",
        )
        reconstructed = decompress_with_context(compressed, channel_order="bgr")
        return reconstructed, compressed

    compressed = compress_image(image_path, arch=arch, quality=quality, channel_order="bgr")
    reconstructed = decompress_image(compressed, channel_order="bgr")
    return reconstructed, compressed
