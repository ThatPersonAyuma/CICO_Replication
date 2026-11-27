"""Context derivation for CICO-style tile compression.

The module turns an image into a per-tile importance/quality grid using the
low-level features from the CICO paper (FAST, STAR, ORB).  The original demo
code is kept under ``__main__`` so the module can be imported safely by the
JPEG and DeepCOD codecs.

The public entry point for the codecs is :func:`extract_quality_grid`, which
returns a ``numpy`` array with one quality value per tile.  Values are in
``[0, 1]`` (or the configured ``[start, end]`` range of
:func:`non_linear_func`).
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

__all__ = [
    "TilingData",
    "extract_feature",
    "extract_quality_grid",
    "non_linear_func",
    "normalize_quality_grid",
    "quality_grid_shape",
    "tile_boxes",
    "tiling_and_weight",
]


class TilingData:
    """Geometry of the tile grid used by the feature-density map."""

    def __init__(self, feature_width: int, feature_height: int, tile_size: int) -> None:
        if feature_width < 1 or feature_height < 1:
            raise ValueError("feature_width and feature_height must be positive")
        if tile_size < 1:
            raise ValueError("tile_size must be positive")
        self.feature_width = int(feature_width)
        self.feature_height = int(feature_height)
        self.tile_size = int(tile_size)


def non_linear_func(
    val: float,
    factor: float = 0.75,
    start: float = 0.1,
    end: float = 0.9,
) -> float:
    """Map a feature density in ``[0, 1]`` to a compression quality.

    This is the nonlinear function from the CICO paper.  ``factor`` controls
    the curve (``0.5`` is linear, values above/below bend it), while ``start``
    and ``end`` are the output bounds.
    """

    if not 0.0 <= factor <= 1.0:
        raise ValueError("factor must be in [0, 1]")
    value = min(max(float(val), 0.0), 1.0)
    if factor >= 0.5:
        exponent = 2.0 * factor - 1.0
    else:
        exponent = 1.0 / (1.0 - 2.0 * factor)
    return start + (end - start) * (value**exponent)


_STAR_FALLBACK_WARNED = False


def _star_detector():
    """Return a STAR detector, falling back to SIFT when contrib is missing.

    ``opencv-python`` does not ship ``cv2.xfeatures2d``; the project
    requirements include ``opencv-contrib-python``, but environments that
    only have the main package should still be usable.  SIFT is the closest
    available blob-like detector and keeps the same three-feature interface.
    """

    global _STAR_FALLBACK_WARNED
    xfeatures = getattr(cv2, "xfeatures2d", None)
    if xfeatures is not None and hasattr(xfeatures, "StarDetector_create"):
        return xfeatures.StarDetector_create()
    if hasattr(cv2, "SIFT_create"):
        if not _STAR_FALLBACK_WARNED:
            warnings.warn(
                "cv2.xfeatures2d.STAR is unavailable; using SIFT as a fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
            _STAR_FALLBACK_WARNED = True
        return cv2.SIFT_create()
    if not _STAR_FALLBACK_WARNED:
        warnings.warn(
            "No STAR/SIFT detector is available; STAR features will be zero.",
            RuntimeWarning,
            stacklevel=2,
        )
        _STAR_FALLBACK_WARNED = True
    return None


def tiling_and_weight(
    tileData: TilingData,
    keypoints: Sequence[cv2.KeyPoint],
    weight: float,
) -> list[list[float]]:
    """Accumulate keypoints into a tile grid and normalize by keypoint count."""

    feature_width = tileData.feature_width
    feature_height = tileData.feature_height
    tile_size = tileData.tile_size
    feature_map = [[0.0] * feature_width for _ in range(feature_height)]
    total = 0

    for point in keypoints:
        x, y = point.pt
        tile_x = int(x // tile_size)
        tile_y = int(y // tile_size)
        if 0 <= tile_x < feature_width and 0 <= tile_y < feature_height:
            feature_map[tile_y][tile_x] += 1.0
            total += 1

    if total > 0:
        scale = float(weight) / total
        for row in feature_map:
            for index in range(feature_width):
                row[index] *= scale
    return feature_map


def extract_feature(
    img: cv2.typing.MatLike,
    tile_size: int,
    weights: Sequence[float],
    *,
    pad: bool = False,
) -> list[list[float]] | None:
    """Extract a merged per-tile quality map.

    Args:
        img: BGR (or grayscale) image.
        tile_size: Side length of a square tile in pixels.
        weights: Three non-negative feature weights (FAST, STAR, ORB) whose
            sum must not exceed 1.
        pad: If the image dimensions are not divisible by ``tile_size``,
            reflect-pad the image instead of returning ``None``.

    Returns:
        A ``feature_height x feature_width`` list of lists, or ``None`` when
        ``pad=False`` and the dimensions are not divisible.
    """

    if img is None:
        raise ValueError("img must not be None")
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    weights = [float(weight) for weight in weights]
    if len(weights) < 3:
        raise ValueError("weights must contain at least three values")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must be non-negative")
    if sum(weights) > 1.0 + 1e-9:
        raise ValueError("weights must sum to at most 1")

    height, width = img.shape[:2]
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if width % tile_size != 0 or height % tile_size != 0:
        if not pad:
            print(
                f"Error: Size of the image cannot be divided evenly with image "
                f"width: {width} and height: {height} on tile size of {tile_size}"
            )
            return None
        pad_width = (-width) % tile_size
        pad_height = (-height) % tile_size
        img = cv2.copyMakeBorder(
            img,
            0,
            pad_height,
            0,
            pad_width,
            cv2.BORDER_REFLECT_101,
        )
        height, width = img.shape[:2]

    feature_width = width // tile_size
    feature_height = height // tile_size
    tiling_data = TilingData(
        feature_width=feature_width,
        feature_height=feature_height,
        tile_size=tile_size,
    )

    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[..., :3]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 2:
        gray = img
    else:
        raise ValueError(f"expected a 2-D or 3-D image, got shape {img.shape}")

    fast = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)
    kp_fast: list[cv2.KeyPoint] = fast.detect(gray, None)
    fm_fast = tiling_and_weight(tiling_data, kp_fast, weights[0])

    star = _star_detector()
    kp_star: list[cv2.KeyPoint] = star.detect(gray, None) if star is not None else []
    fm_star = tiling_and_weight(tiling_data, kp_star, weights[1])

    orb = cv2.ORB_create(nfeatures=500)
    kp_orb: list[cv2.KeyPoint] = orb.detect(gray, None)
    fm_orb = tiling_and_weight(tiling_data, kp_orb, weights[2])

    return [
        [
            non_linear_func(val=x + y + z)
            for x, y, z in zip(fm_fast[i], fm_star[i], fm_orb[i])
        ]
        for i in range(feature_height)
    ]


def extract_quality_grid(
    img: cv2.typing.MatLike,
    tile_size: int,
    weights: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    *,
    pad: bool = True,
) -> np.ndarray | None:
    """Return the per-tile quality map as a float32 ``numpy`` array."""

    quality = extract_feature(img, tile_size, weights, pad=pad)
    if quality is None:
        return None
    return np.asarray(quality, dtype=np.float32)


def quality_grid_shape(width: int, height: int, tile_size: int) -> tuple[int, int]:
    """Return ``(rows, columns)`` for a tile grid covering an image."""

    if width < 1 or height < 1:
        raise ValueError("width and height must be positive")
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    return math.ceil(height / tile_size), math.ceil(width / tile_size)


def tile_boxes(
    width: int,
    height: int,
    tile_size: int,
) -> Iterable[tuple[int, int, int, int]]:
    """Yield ``(left, upper, right, lower)`` boxes covering the image.

    Edge tiles are clipped to the image, so non-divisible dimensions do not
    lose pixels.
    """

    if width < 1 or height < 1:
        raise ValueError("width and height must be positive")
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            yield (
                left,
                top,
                min(left + tile_size, width),
                min(top + tile_size, height),
            )


def normalize_quality_grid(grid: np.ndarray) -> np.ndarray:
    """Min-max normalize a quality grid to ``[0, 1]``.

    A constant grid is mapped to ``0.5`` so callers can use a mid-range
    quality instead of dividing by zero.
    """

    array = np.asarray(grid, dtype=np.float32)
    if array.size == 0:
        return array
    if not np.isfinite(array).all():
        raise ValueError("quality grid must contain only finite values")
    low = float(array.min())
    high = float(array.max())
    if high - low < 1e-8:
        return np.full_like(array, 0.5)
    return (array - low) / (high - low)


def _main() -> int:
    parser = argparse.ArgumentParser(description="Visualize a CICO quality grid.")
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=Path("sample4.png"),
        help="input image (default: sample4.png)",
    )
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument(
        "--weights",
        type=float,
        nargs=3,
        default=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        metavar=("FAST", "STAR", "ORB"),
    )
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"cannot read image: {args.image}")
    grid = extract_quality_grid(
        image,
        tile_size=args.tile_size,
        weights=args.weights,
        pad=True,
    )
    assert grid is not None
    print(f"image: {image.shape[1]}x{image.shape[0]}")
    print(f"grid: {grid.shape[1]}x{grid.shape[0]} tiles of {args.tile_size}px")
    print(f"quality: min={grid.min():.3f}, max={grid.max():.3f}, mean={grid.mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
