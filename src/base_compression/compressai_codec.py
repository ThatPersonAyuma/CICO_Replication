"""Standalone pretrained CompressAI image codec for CICO_Replication."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
import threading
from typing import Any, TypeAlias

from compressai.zoo import image_models
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

__all__ = [
    "SUPPORTED_ARCHS", "CompressAIPayload", "clear_model_cache", "compress_image",
    "decompress_image", "get_pretrained_codec", "load_image_array", "save_image_array",
]

ImageInput: TypeAlias = str | Path | Image.Image | np.ndarray
BytesLike: TypeAlias = bytes | bytearray | memoryview

# Architecture key -> (spatial min_div padding stride, max pretrained quality)
SUPPORTED_ARCHS: dict[str, tuple[int, int]] = {
    "bmshj2018-factorized": (16, 8),
    "bmshj2018-hyperprior": (64, 8),
    "mbt2018-mean": (64, 8),
    "mbt2018": (64, 8),
    "cheng2020-anchor": (64, 6),
    "cheng2020-attn": (64, 6),
}
_ARCH_LIST: tuple[str, ...] = tuple(SUPPORTED_ARCHS.keys())
_METRICS: tuple[str, ...] = ("mse", "ms-ssim")
_MAGIC = b"CCAI"
_FORMAT_VERSION = 1
_HEADER = struct.Struct(">4sBBBBIIIIB")
_MODEL_CACHE: dict[tuple[str, str, int, str], torch.nn.Module] = {}
_CACHE_LOCK = threading.Lock()


class _DictAccessMixin:
    """Dict-like attribute access for parity with jpeg.py and DeepCOD.py records."""

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _normalize_channel_order(channel_order: str) -> str:
    order = channel_order.lower() if isinstance(channel_order, str) else ""
    if order not in {"rgb", "bgr"}:
        raise ValueError("channel_order must be 'rgb' or 'bgr'")
    return order


def _expected_num_strings(arch: str) -> int:
    return 1 if arch == "bmshj2018-factorized" else 2


def _validate_params(arch: str, quality: int, metric: str) -> tuple[int, int]:
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"unsupported arch '{arch}'; choose from {list(SUPPORTED_ARCHS)}")
    if metric not in _METRICS:
        raise ValueError(f"unsupported metric '{metric}'; choose from {list(_METRICS)}")
    min_div, max_q = SUPPORTED_ARCHS[arch]
    q = _require_int(quality, "quality")
    if not 1 <= q <= max_q:
        raise ValueError(f"quality for '{arch}' must be in 1..{max_q}, got {quality}")
    return min_div, q


def clear_model_cache() -> None:
    """Release cached pretrained CompressAI models."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def get_pretrained_codec(
    arch: str = "bmshj2018-hyperprior", quality: int = 4,
    metric: str = "mse", device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Load, update rANS CDFs, and cache a pretrained CompressAI model."""
    _, q = _validate_params(arch, quality, metric)
    dev_str = str(torch.device(device))
    cache_key = (arch, metric, q, dev_str)
    with _CACHE_LOCK:
        if cache_key not in _MODEL_CACHE:
            net = image_models[arch](quality=q, metric=metric, pretrained=True)
            net = net.to(dev_str).eval()
            net.update()
            _MODEL_CACHE[cache_key] = net
        return _MODEL_CACHE[cache_key].eval()


@dataclass(frozen=True)
class CompressAIPayload(_DictAccessMixin):
    """Self-describing binary bitstream produced by CompressAI rANS coding."""

    data: bytes
    arch: str
    metric: str
    quality: int
    original_size: tuple[int, int]
    latent_shape: tuple[int, int]
    strings: tuple[bytes, ...]

    @property
    def size_bytes(self) -> int:
        return len(self.data)

    @property
    def raw_size_bytes(self) -> int:
        return self.original_size[0] * self.original_size[1] * 3

    @property
    def bpp(self) -> float:
        return (self.size_bytes * 8.0) / (self.original_size[0] * self.original_size[1])

    @property
    def compression_ratio(self) -> float:
        return self.raw_size_bytes / self.size_bytes if self.size_bytes else 0.0

    def to_bytes(self) -> bytes:
        return self.data

    def __bytes__(self) -> bytes:
        return self.data

    @classmethod
    def pack(
        cls, *, arch: str, metric: str, quality: int,
        original_size: tuple[int, int], latent_shape: tuple[int, int], strings: tuple[bytes, ...],
    ) -> CompressAIPayload:
        min_div, q = _validate_params(arch, quality, metric)
        orig_h = _require_int(original_size[0], "orig_h")
        orig_w = _require_int(original_size[1], "orig_w")
        lat_h = _require_int(latent_shape[0], "lat_h")
        lat_w = _require_int(latent_shape[1], "lat_w")
        exp_lat = (math.ceil(orig_h / min_div), math.ceil(orig_w / min_div))
        if orig_h < 1 or orig_w < 1 or (lat_h, lat_w) != exp_lat:
            raise ValueError(f"latent_shape {(lat_h, lat_w)} mismatches size {(orig_h, orig_w)}")
        if len(strings) != _expected_num_strings(arch) or any(not s for s in strings):
            raise ValueError(f"invalid rANS string tuple for '{arch}'")
        header = _HEADER.pack(
            _MAGIC, _FORMAT_VERSION, _ARCH_LIST.index(arch), _METRICS.index(metric),
            q, orig_h, orig_w, lat_h, lat_w, len(strings),
        )
        body = b"".join(struct.pack(">I", len(s)) + s for s in strings)
        return cls(header + body, arch, metric, q, (orig_h, orig_w), (lat_h, lat_w), strings)

    @classmethod
    def from_bytes(cls, raw: BytesLike) -> CompressAIPayload:
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise TypeError("raw bitstream must be bytes, bytearray, or memoryview")
        buf = bytes(raw)
        if len(buf) < _HEADER.size:
            raise ValueError("data is too short to contain a CompressAI header")
        (magic, ver, arch_id, metric_id, q, orig_h, orig_w, lat_h, lat_w, n_str) = (
            _HEADER.unpack_from(buf)
        )
        if magic != _MAGIC or ver != _FORMAT_VERSION:
            raise ValueError("invalid CompressAI bitstream magic or version")
        if arch_id >= len(_ARCH_LIST) or metric_id >= len(_METRICS):
            raise ValueError("corrupt CompressAI header: invalid arch or metric id")
        arch, metric = _ARCH_LIST[arch_id], _METRICS[metric_id]
        min_div, _ = _validate_params(arch, q, metric)
        exp_lat = (math.ceil(orig_h / min_div), math.ceil(orig_w / min_div))
        if orig_h < 1 or orig_w < 1 or (lat_h, lat_w) != exp_lat:
            raise ValueError("corrupt CompressAI header: latent shape mismatches image size")
        if n_str != _expected_num_strings(arch):
            raise ValueError("corrupt CompressAI header: unexpected stream count")

        offset, parsed = _HEADER.size, []
        for _ in range(n_str):
            if offset + 4 > len(buf):
                raise ValueError("corrupt CompressAI bitstream: truncated string length")
            (slen,) = struct.unpack_from(">I", buf, offset)
            offset += 4
            if slen < 1 or offset + slen > len(buf):
                raise ValueError("corrupt CompressAI bitstream: invalid string payload")
            parsed.append(buf[offset : offset + slen])
            offset += slen
        if offset != len(buf):
            raise ValueError("corrupt CompressAI bitstream: trailing bytes")
        return cls(buf, arch, metric, q, (orig_h, orig_w), (lat_h, lat_w), tuple(parsed))


def load_image_array(image: ImageInput, channel_order: str = "rgb") -> np.ndarray:
    """Convert path, PIL image, or ndarray (in channel_order) to uint8 RGB HxWx3."""
    order = _normalize_channel_order(channel_order)
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            return np.ascontiguousarray(np.array(pil_img.convert("RGB"), dtype=np.uint8, copy=True))
    if hasattr(image, "convert"):
        return np.ascontiguousarray(np.array(image.convert("RGB"), dtype=np.uint8, copy=True))

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or min(arr.shape[:2]) < 1:
        raise ValueError(f"expected non-empty HxW or HxWx1/3/4 image, got {arr.shape}")
    arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("floating image array contains non-finite values")
        scale = 255.0 if (float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0) else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).round().astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[..., ::-1] if order == "bgr" else arr)


def save_image_array(path: str | Path, image: np.ndarray, channel_order: str = "rgb") -> None:
    """Save an HxWx3 uint8 array (in channel_order) to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(load_image_array(image, channel_order=channel_order)).save(out_path)


def _pad_to_multiple(x: torch.Tensor, min_div: int) -> torch.Tensor:
    h, w = int(x.shape[-2]), int(x.shape[-1])
    out_h = ((h + min_div - 1) // min_div) * min_div
    out_w = ((w + min_div - 1) // min_div) * min_div
    if out_h == h and out_w == w:
        return x
    left, top = (out_w - w) // 2, (out_h - h) // 2
    return F.pad(x, (left, out_w - w - left, top, out_h - h - top), mode="replicate")


@torch.no_grad()
def compress_image(
    image: ImageInput, *, arch: str = "bmshj2018-hyperprior", quality: int = 4,
    metric: str = "mse", channel_order: str = "rgb", device: str | torch.device = "cpu",
) -> CompressAIPayload:
    """Encode an image into a self-describing CompressAI bitstream."""
    min_div, q = _validate_params(arch, quality, metric)
    rgb = load_image_array(image, channel_order=channel_order)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    net = get_pretrained_codec(arch=arch, quality=q, metric=metric, device=device)
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    x = x.to(device=device, dtype=torch.float32) / 255.0
    encoded = net.compress(_pad_to_multiple(x, min_div))
    strings = tuple(bytes(s[0]) for s in encoded["strings"])
    lat_shape = (int(encoded["shape"][0]), int(encoded["shape"][1]))
    return CompressAIPayload.pack(
        arch=arch, metric=metric, quality=q,
        original_size=(h, w), latent_shape=lat_shape, strings=strings,
    )


@torch.no_grad()
def decompress_image(
    payload: CompressAIPayload | BytesLike, *,
    channel_order: str = "rgb", device: str | torch.device = "cpu",
) -> np.ndarray:
    """Decode a CompressAIPayload back to uint8 HxWx3."""
    order = _normalize_channel_order(channel_order)
    if isinstance(payload, (bytes, bytearray, memoryview)):
        payload = CompressAIPayload.from_bytes(payload)
    if not isinstance(payload, CompressAIPayload):
        raise TypeError("payload must be CompressAIPayload or bytes-like")

    net = get_pretrained_codec(payload.arch, payload.quality, payload.metric, device=device)
    decoded = net.decompress([[s] for s in payload.strings], payload.latent_shape)
    x_hat = decoded["x_hat"].clamp(0.0, 1.0)
    orig_h, orig_w = payload.original_size
    dec_h, dec_w = int(x_hat.shape[-2]), int(x_hat.shape[-1])
    if dec_h < orig_h or dec_w < orig_w:
        raise ValueError("decoded tensor is smaller than declared original_size")
    top, left = (dec_h - orig_h) // 2, (dec_w - orig_w) // 2
    cropped = x_hat[0, :, top : top + orig_h, left : left + orig_w]
    rgb = (cropped.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return np.ascontiguousarray(rgb[..., ::-1] if order == "bgr" else rgb)
