"""JPEG tile compression, with optional CICO context-derived quality.

The original functions in this module compress a list of explicit tile
configurations.  The context-aware helpers below build those configurations
from ``src/context_derivation.py`` so JPEG quality follows the per-tile
feature density instead of a fixed quality.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

__all__ = [
    "context_aware_jpeg_roundtrip",
    "context_aware_tile_jpeg_compression",
    "dynamic_tile_jpeg_compression",
    "quality_grid_to_jpeg_quality",
    "reconstruct_context_aware_jpeg",
    "reconstruct_image_from_tiles",
]

_CONTEXT_MODULE = None


def _context_module():
    """Load ``src/context_derivation.py`` without relying on ``sys.path``."""

    global _CONTEXT_MODULE
    if _CONTEXT_MODULE is None:
        module_path = Path(__file__).resolve().parents[1] / "context_derivation.py"
        spec = importlib.util.spec_from_file_location(
            "_cico_context_derivation",
            module_path,
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load context derivation from {module_path}")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ModuleNotFoundError as exc:
            raise ImportError(
                "context-aware JPEG compression requires OpenCV "
                "(install opencv-python or opencv-contrib-python)"
            ) from exc
        _CONTEXT_MODULE = module
    return _CONTEXT_MODULE


def _load_bgr_array(image_path: str | Path) -> np.ndarray:
    """Load an image as a contiguous BGR uint8 array for feature extraction."""

    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb[..., ::-1])


def dynamic_tile_jpeg_compression(image_path, tile_configs):
    """Compress explicit tile boxes with JPEG.

    Parameters
    ----------
    image_path:
        Path to the source image.
    tile_configs:
        List of dictionaries with ``box`` and ``quality`` keys.  ``box`` is
        ``(left, upper, right, lower)`` and ``quality`` is in ``[1, 95]``.

    Returns
    -------
    list of dict
        Each item contains ``id``, ``box``, ``quality``, ``data`` and
        ``size_bytes``.
    """

    img = Image.open(image_path)
    compressed_tiles = []

    try:
        for i, config in enumerate(tile_configs):
            box = config["box"]
            quality = int(config.get("quality", 75))
            quality = max(1, min(95, quality))

            tile = img.crop(box)
            buffer = io.BytesIO()
            tile.save(buffer, format="JPEG", quality=quality)

            compressed_tiles.append(
                {
                    "id": i,
                    "box": box,
                    "quality": quality,
                    "data": buffer.getvalue(),
                    "size_bytes": len(buffer.getvalue()),
                }
            )
    finally:
        img.close()

    return compressed_tiles


def reconstruct_image_from_tiles(compressed_tiles, original_size):
    """Reconstruct a PIL image from JPEG tile records."""

    canvas = Image.new("RGB", original_size)

    for item in compressed_tiles:
        box = item["box"]
        tile_data = item["data"]
        with Image.open(io.BytesIO(tile_data)) as tile_img:
            canvas.paste(tile_img, box)

    return canvas


def quality_grid_to_jpeg_quality(
    quality: float,
    minimum: int = 15,
    maximum: int = 90,
) -> int:
    """Map a normalized quality in ``[0, 1]`` to a JPEG quality value."""

    minimum = int(minimum)
    maximum = int(maximum)
    if not 1 <= minimum <= maximum <= 95:
        raise ValueError("JPEG quality bounds must satisfy 1 <= minimum <= maximum <= 95")
    value = float(quality)
    if not np.isfinite(value):
        raise ValueError("quality must be finite")
    value = min(max(value, 0.0), 1.0)
    return int(round(minimum + value * (maximum - minimum)))


def _context_quality_grid(
    image_path: str | Path,
    tile_size: int,
    weights: Sequence[float],
    normalize: bool,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Compute and crop the quality grid for an image."""

    context = _context_module()
    bgr = _load_bgr_array(image_path)
    height, width = bgr.shape[:2]
    grid = context.extract_quality_grid(
        bgr,
        tile_size=tile_size,
        weights=list(weights),
        pad=True,
    )
    if grid is None:
        raise RuntimeError("context derivation could not build a quality grid")

    rows, columns = context.quality_grid_shape(width, height, tile_size)
    if grid.shape[0] < rows or grid.shape[1] < columns:
        raise RuntimeError(
            "context quality grid is smaller than the image tile grid: "
            f"{grid.shape} vs {(rows, columns)}"
        )
    grid = np.asarray(grid[:rows, :columns], dtype=np.float32)
    if normalize:
        grid = context.normalize_quality_grid(grid)
    else:
        grid = np.clip(grid, 0.0, 1.0)
    return grid, (width, height)


def context_aware_tile_jpeg_compression(
    image_path: str | Path,
    tile_size: int = 64,
    weights: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    minimum_quality: int = 15,
    maximum_quality: int = 90,
    *,
    normalize_quality: bool = True,
) -> dict:
    """Compress an image with JPEG quality derived from CICO context.

    Each square tile receives a JPEG quality based on the local density of
    FAST/STAR/ORB features.  The returned dictionary contains the tile
    records, the quality grid and size metrics.
    """

    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    if not 1 <= minimum_quality <= maximum_quality <= 95:
        raise ValueError(
            "JPEG quality bounds must satisfy 1 <= minimum <= maximum <= 95"
        )

    quality_grid, (width, height) = _context_quality_grid(
        image_path,
        tile_size=tile_size,
        weights=weights,
        normalize=normalize_quality,
    )

    tile_configs = []
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            right = min(left + tile_size, width)
            bottom = min(top + tile_size, height)
            quality = float(quality_grid[top // tile_size, left // tile_size])
            tile_configs.append(
                {
                    "box": (left, top, right, bottom),
                    "quality": quality_grid_to_jpeg_quality(
                        quality,
                        minimum=minimum_quality,
                        maximum=maximum_quality,
                    ),
                }
            )

    tiles = dynamic_tile_jpeg_compression(image_path, tile_configs)
    size_bytes = sum(tile["size_bytes"] for tile in tiles)
    raw_size_bytes = width * height * 3

    return {
        "tiles": tiles,
        "quality_grid": quality_grid,
        "original_size": (width, height),
        "tile_size": tile_size,
        "size_bytes": size_bytes,
        "raw_size_bytes": raw_size_bytes,
        "bpp": (size_bytes * 8.0) / (width * height),
        "compression_ratio": raw_size_bytes / size_bytes if size_bytes else 0.0,
    }


def reconstruct_context_aware_jpeg(result: dict) -> Image.Image:
    """Reconstruct the image from :func:`context_aware_tile_jpeg_compression`."""

    return reconstruct_image_from_tiles(result["tiles"], result["original_size"])


def context_aware_jpeg_roundtrip(
    image_path: str | Path,
    output_path: str | Path | None = None,
    **kwargs,
) -> tuple[Image.Image, dict]:
    """Compress and immediately reconstruct an image; optionally save it."""

    result = context_aware_tile_jpeg_compression(image_path, **kwargs)
    image = reconstruct_context_aware_jpeg(result)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)
    return image, result


def _main() -> int:
    parser = argparse.ArgumentParser(
        description="Context-aware tile JPEG compression."
    )
    parser.add_argument("image", type=Path, nargs="?", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--min-quality", type=int, default=15)
    parser.add_argument("--max-quality", type=int, default=90)
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="use the raw context quality instead of min-max normalizing it",
    )
    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        image_path = (
            Path(__file__).resolve().parents[2]
            / "datasets"
            / "kodak"
            / "kodim01.png"
        )
    if not image_path.exists():
        parser.error(f"input image not found: {image_path}")

    output_path = args.output
    if output_path is None:
        output_path = image_path.with_name(f"{image_path.stem}_context_jpeg.jpg")

    image, result = context_aware_jpeg_roundtrip(
        image_path,
        output_path=output_path,
        tile_size=args.tile_size,
        minimum_quality=args.min_quality,
        maximum_quality=args.max_quality,
        normalize_quality=not args.no_normalize,
    )
    qualities = [tile["quality"] for tile in result["tiles"]]
    print(f"input: {image_path}")
    print(f"tiles: {len(result['tiles'])} of {result['tile_size']}px")
    print(f"quality: {min(qualities)}..{max(qualities)}")
    print(f"size: {result['size_bytes'] / 1024:.2f} KB")
    print(f"bpp: {result['bpp']:.3f}")
    print(f"output: {output_path} ({image.size[0]}x{image.size[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
