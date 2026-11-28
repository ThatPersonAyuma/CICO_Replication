"""CICO context-aware tile compression backed by pretrained CompressAI models."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
import torch

_ROOT_DIR = str(Path(__file__).resolve().parents[2])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.base_compression.compressai_codec import (
    SUPPORTED_ARCHS,
    CompressAIPayload,
    ImageInput,
    _DictAccessMixin,
    _normalize_channel_order,
    _require_int,
    _validate_params,
    compress_image,
    decompress_image,
    load_image_array,
    save_image_array,
)
from src.context_derivation import extract_quality_grid, normalize_quality_grid

__all__ = [
    "CICOCompressAIResult",
    "CICOCompressAITile",
    "compress_with_context",
    "context_aware_roundtrip",
    "decompress_with_context",
]

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class CICOCompressAITile(_DictAccessMixin):
    """One CICO tile encoded with its context-selected pretrained quality level."""

    box: tuple[int, int, int, int]
    quality: float
    selected_quality: int
    compressed: CompressAIPayload

    @property
    def size_bytes(self) -> int:
        return self.compressed.size_bytes

    @property
    def data(self) -> bytes:
        return self.compressed.data


@dataclass(frozen=True)
class CICOCompressAIResult(_DictAccessMixin):
    """Aggregated CICO-CompressAI tile bitstreams and rate metrics."""

    tiles: tuple[CICOCompressAITile, ...]
    original_size: tuple[int, int]
    tile_size: int
    quality_grid: np.ndarray
    arch: str
    metric: str

    @property
    def size_bytes(self) -> int:
        return sum(t.size_bytes for t in self.tiles)

    @property
    def raw_size_bytes(self) -> int:
        return self.original_size[0] * self.original_size[1] * 3

    @property
    def bpp(self) -> float:
        return (self.size_bytes * 8.0) / (self.original_size[0] * self.original_size[1])

    @property
    def compression_ratio(self) -> float:
        return self.raw_size_bytes / self.size_bytes if self.size_bytes else 0.0


def _prepare_quality_grid(
    bgr: np.ndarray,
    tile_size: int,
    weights: Sequence[float],
    quality_grid: ArrayLike | None,
    normalize_quality: bool,
) -> np.ndarray:
    if len(weights) != 3 or any(not math.isfinite(float(w)) or float(w) < 0.0 for w in weights):
        raise ValueError("weights must contain 3 finite non-negative values")
    if sum(float(w) for w in weights) > 1.0 + 1e-6:
        raise ValueError("weights must contain 3 values with sum <= 1")
    height, width = bgr.shape[:2]
    rows, cols = math.ceil(height / tile_size), math.ceil(width / tile_size)

    if quality_grid is None:
        raw_grid = extract_quality_grid(bgr, tile_size=tile_size, weights=tuple(weights), pad=True)
        if raw_grid is None:
            raise RuntimeError("context derivation failed to produce a quality grid")
        grid = np.asarray(raw_grid, dtype=np.float32)
    else:
        grid = np.asarray(quality_grid, dtype=np.float32)
        if grid.ndim == 1:
            if grid.size != rows * cols:
                raise ValueError(f"flat quality_grid size {grid.size} != {rows * cols}")
            grid = grid.reshape(rows, cols)

    if grid.ndim != 2 or grid.shape[0] < rows or grid.shape[1] < cols:
        raise ValueError(f"quality_grid shape {grid.shape} does not cover {(rows, cols)}")
    if not np.isfinite(grid).all():
        raise ValueError("quality_grid must contain only finite values")

    sliced = np.ascontiguousarray(grid[:rows, :cols], dtype=np.float32)
    if normalize_quality:
        sliced = np.ascontiguousarray(normalize_quality_grid(sliced), dtype=np.float32)
    elif float(sliced.min()) < 0.0 or float(sliced.max()) > 1.0:
        raise ValueError("unnormalized quality_grid must already lie in [0, 1]")
    sliced.setflags(write=False)
    return sliced


def compress_with_context(
    image: ImageInput, *, arch: str = "bmshj2018-hyperprior", metric: str = "mse",
    tile_size: int = 64, minimum_quality: int = 1, maximum_quality: int | None = None,
    weights: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    quality_grid: ArrayLike | None = None, normalize_quality: bool = True,
    channel_order: str = "bgr", device: str | torch.device = "cpu",
) -> CICOCompressAIResult:
    """Compress each tile at a CICO-derived pretrained CompressAI quality level."""
    t_size = _require_int(tile_size, "tile_size")
    if t_size < 1:
        raise ValueError("tile_size must be positive")
    _, min_q = _validate_params(arch, minimum_quality, metric)
    max_arch_q = SUPPORTED_ARCHS[arch][1]
    max_q = max_arch_q if maximum_quality is None else _require_int(maximum_quality, "maximum_quality")
    if not min_q <= max_q <= max_arch_q:
        raise ValueError(f"quality bounds must satisfy 1 <= min <= max <= {max_arch_q}")

    rgb = load_image_array(image, channel_order=channel_order)
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    grid = _prepare_quality_grid(bgr, t_size, weights, quality_grid, normalize_quality)

    tiles: list[CICOCompressAITile] = []
    for top in range(0, height, t_size):
        for left in range(0, width, t_size):
            right, bottom = min(left + t_size, width), min(top + t_size, height)
            q_score = float(grid[top // t_size, left // t_size])
            q_level = max(min_q, min(max_q, round(min_q + q_score * (max_q - min_q))))
            compressed = compress_image(
                rgb[top:bottom, left:right], arch=arch, quality=q_level,
                metric=metric, channel_order="rgb", device=device,
            )
            tiles.append(CICOCompressAITile((left, top, right, bottom), q_score, q_level, compressed))

    return CICOCompressAIResult(tuple(tiles), (height, width), t_size, grid, arch, metric)


def decompress_with_context(
    result: CICOCompressAIResult, *, channel_order: str = "bgr", device: str | torch.device = "cpu",
) -> np.ndarray:
    """Decode and stitch a CICOCompressAIResult back into an HxWx3 uint8 image."""
    if not isinstance(result, CICOCompressAIResult):
        raise TypeError("result must be a CICOCompressAIResult")
    order = _normalize_channel_order(channel_order)
    height, width = result.original_size
    if height < 1 or width < 1:
        raise ValueError("result original_size must be positive")
    canvas_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    for tile in result.tiles:
        left, top, right, bottom = tile.box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"invalid tile box {tile.box} for size {(height, width)}")
        decoded = decompress_image(tile.compressed, channel_order="rgb", device=device)
        if decoded.shape[:2] != (bottom - top, right - left):
            raise ValueError("decoded tile shape mismatches tile box")
        canvas_rgb[top:bottom, left:right] = decoded
    return np.ascontiguousarray(canvas_rgb[..., ::-1] if order == "bgr" else canvas_rgb)


def context_aware_roundtrip(
    image: ImageInput, *, output_path: str | Path | None = None,
    channel_order: str = "bgr", **kwargs: Any,
) -> tuple[np.ndarray, CICOCompressAIResult]:
    """Encode and decode an image with CICO-driven pretrained CompressAI models."""
    dev = kwargs.get("device") or "cpu"
    kwargs["device"] = dev
    result = compress_with_context(image, channel_order=channel_order, **kwargs)
    reconstructed = decompress_with_context(result, channel_order=channel_order, device=dev)
    if output_path is not None:
        save_image_array(output_path, reconstructed, channel_order=channel_order)
    return reconstructed, result


def _run_self_test() -> int:
    sample = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    base = compress_image(sample, arch="bmshj2018-factorized", quality=2)
    if decompress_image(base.to_bytes()).shape != sample.shape:
        raise RuntimeError("base codec self-test shape mismatch")
    ctx_recon, ctx = context_aware_roundtrip(
        sample, arch="bmshj2018-factorized", tile_size=32, minimum_quality=1, maximum_quality=4
    )
    if ctx_recon.shape != sample.shape or len(ctx.tiles) != 4:
        raise RuntimeError("CICO codec self-test mismatch")
    print(f"CompressAI self-test passed: base={base.bpp:.3f} bpp, cico={ctx.bpp:.3f} bpp")
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Pretrained CompressAI + CICO codec.")
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--arch", default="bmshj2018-hyperprior", choices=tuple(SUPPORTED_ARCHS))
    p.add_argument("--quality", type=int, default=4)
    p.add_argument("--metric", default="mse", choices=("mse", "ms-ssim"))
    p.add_argument("--context", action="store_true")
    p.add_argument("--tile-size", type=int, default=64)
    p.add_argument("--min-quality", type=int, default=1)
    p.add_argument("--max-quality", type=int, default=None)
    p.add_argument("--channel-order", default="rgb", choices=("rgb", "bgr"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.self_test or args.input is None:
        return _run_self_test()
    if args.output is None:
        p.error("--output is required when --input is provided")
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    inputs = [args.input] if args.input.is_file() else sorted(
        f for f in args.input.rglob("*") if f.is_file() and f.suffix.lower() in _IMAGE_SUFFIXES
    )
    out_dir = args.input.is_dir() or args.output.suffix.lower() not in _IMAGE_SUFFIXES
    for src in inputs:
        rel = src.relative_to(args.input).with_suffix(".png") if args.input.is_dir() else Path(f"{src.stem}.png")
        dst = (args.output / rel) if out_dir else args.output
        if args.context:
            _, res = context_aware_roundtrip(
                src, output_path=dst, arch=args.arch, metric=args.metric, tile_size=args.tile_size,
                minimum_quality=args.min_quality, maximum_quality=args.max_quality,
                channel_order=args.channel_order, device=args.device,
            )
            print(f"{src} -> {dst}: {res.size_bytes} B ({res.bpp:.3f} bpp, {len(res.tiles)} tiles)")
        else:
            pay = compress_image(src, arch=args.arch, quality=args.quality, metric=args.metric,
                                 channel_order=args.channel_order, device=args.device)
            save_image_array(dst, decompress_image(pay, channel_order=args.channel_order, device=args.device),
                             channel_order=args.channel_order)
            print(f"{src} -> {dst}: {pay.size_bytes} B ({pay.bpp:.3f} bpp)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
