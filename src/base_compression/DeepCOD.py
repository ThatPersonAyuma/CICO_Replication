"""DeepCOD: deep compressive offloading endecoder, ported to PyTorch.

This module is a framework adaptation of the ``endecoder`` in the official
Deep Compressive Offloading implementation:

    https://github.com/CPS-AI/Deep-Compressive-Offloading
    (``resnet_model.py``, ``Model.__call__`` / ``endecoder`` and the
    ``conv``, ``deconv``, ``self_attention_full``, ``self_attention_2``,
    ``resblock_up`` helpers)

The original model is written in TensorFlow 1.x and is coupled to a ResNet
classifier.  The target repository is a PyTorch project, so this file keeps
the reference architecture and training semantics but exposes it as a
standalone image codec that can be used as a base-compression baseline next
to ``jpeg.py``.

Architecture (same as the reference)
------------------------------------
1. Encoder: one 4x4 convolution with stride 4 (VALID padding).  The number of
   output channels is ``max(int(C_in * compress_ratio * 4 * 4), 1)``.
2. Quantizer: ``num_centers`` (8 by default) scalar centers.  The forward
   pass uses the nearest center and the backward pass uses the soft
   assignment (straight-through estimator), exactly like the reference.
3. Decoder: full self-attention, 2x residual upsampling block to 64 channels,
   reduced self-attention, 2x residual upsampling block to 32 channels,
   batch norm + ReLU, 3x3 convolution to RGB, tanh, and ImageNet mean
   subtraction (the result stays in model space).

Input/output convention
-----------------------
Like the reference, the network works on RGB images in ``[0, 255]`` with the
ImageNet channel means subtracted.  ``compress()`` / ``decompress()`` handle
this conversion for ``uint8`` RGB (or BGR) images.  Use ``compress_tensor()``
and ``decompress_tensor()`` when the caller already works in model space.

The reference repository does not publish trained weights.  A freshly
constructed ``DeepCOD`` is randomly initialized and will reconstruct noise;
train it (``reconstruction_loss`` is provided) or load a checkpoint with
``DeepCOD.load()``.

Only the endecoder is implemented here.  The ResNet classifier, the joint
classification loss, and the reference's ``grad1pass`` gradient normalization
are outside the scope of this base-compression module.

The transmitted representation is a compact bitstream: the quantizer indices
are packed at ``ceil(log2(num_centers))`` bits per symbol (3 bits for the
default 8 centers) behind a small binary header.  No entropy coder is used,
matching the reference's fixed-rate compressive-sensing layer.

Example
-------
>>> model = DeepCOD(compress_ratio=0.1).eval()
>>> payload = model.compress("image.png")
>>> reconstructed = model.decompress(payload)  # uint8 HxWx3 RGB
>>> payload.size_bytes, payload.bpp
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # PyTorch >= 2.1
    from torch.nn.utils.parametrizations import spectral_norm
except ImportError:  # pragma: no cover - older PyTorch releases
    from torch.nn.utils import spectral_norm

__all__ = [
    "IMAGENET_MEANS",
    "CompressedImage",
    "ContextCompressedImage",
    "ContextTile",
    "DeepCOD",
    "DeepCODDecoder",
    "DeepCODEncoder",
    "SelfAttention",
    "ResBlockUp",
    "VectorQuantizer",
    "compress_image",
    "compress_with_context",
    "context_aware_roundtrip",
    "decompress_image",
    "decompress_with_context",
    "load_checkpoint",
    "load_image",
    "postprocess_image",
    "preprocess_image",
    "reconstruction_loss",
    "save_checkpoint",
    "save_image",
]

# ImageNet channel means used by the reference implementation (RGB order).
IMAGENET_MEANS: tuple[float, float, float] = (123.68, 116.78, 103.94)

# The encoder is a single 4x4 convolution with stride 4.
ENCODER_STRIDE = 4

# Bitstream header: magic, version, bits/symbol, latent channels, image
# channels, latent height, latent width, original height, original width,
# number of symbols.
_MAGIC = b"DCOD"
_FORMAT_VERSION = 1
_HEADER = struct.Struct(">4sBBBBHHHHI")

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Small architecture helpers
# ---------------------------------------------------------------------------
def _batch_norm(channels: int) -> nn.BatchNorm2d:
    """Batch norm with the reference's decay and epsilon.

    TensorFlow's ``momentum=0.997`` is the decay of the moving average;
    PyTorch's ``momentum`` is the weight of the new batch statistic, hence
    ``1 - 0.997``.
    """

    return nn.BatchNorm2d(channels, eps=1e-5, momentum=1.0 - 0.997)


def _same_max_pool2d(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    """TensorFlow-style SAME max pooling.

    The reference uses ``tf.layers.max_pooling2d(..., padding='SAME')``.
    For the 224x224 path the feature maps are exactly divisible, so this is a
    plain pooling; the explicit padding keeps smaller inputs usable.
    """

    height, width = x.shape[-2:]
    out_height = math.ceil(height / stride)
    out_width = math.ceil(width / stride)
    pad_height = max((out_height - 1) * stride + kernel_size - height, 0)
    pad_width = max((out_width - 1) * stride + kernel_size - width, 0)
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    if pad_height or pad_width:
        x = F.pad(
            x,
            (pad_left, pad_right, pad_top, pad_bottom),
            value=float("-inf"),
        )
    return F.max_pool2d(x, kernel_size=kernel_size, stride=stride)


def _init_conv_weights(module: nn.Module) -> None:
    """Truncated-normal initialization used by the reference's conv helper."""

    for child in module.modules():
        if isinstance(child, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.trunc_normal_(child.weight, mean=0.0, std=0.02)


def _apply_spectral_norm(module: nn.Module) -> None:
    """Apply spectral normalization to every convolution in ``module``."""

    for child in module.modules():
        if isinstance(child, (nn.Conv2d, nn.ConvTranspose2d)):
            spectral_norm(child)


def _as_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------
class SelfAttention(nn.Module):
    """Non-local self-attention used by the DeepCOD decoder.

    The reference has two variants:

    * ``self_attention_full``: f/g/h all use ``channels`` and pool size 4.
    * ``self_attention_2``: f/g use ``channels // 8``, h uses
      ``channels // 4`` and pool size 8.

    Both are represented here by the same module with explicit channel
    counts.
    """

    def __init__(
        self,
        channels: int,
        pool_size: int,
        f_channels: int | None = None,
        h_channels: int | None = None,
    ) -> None:
        super().__init__()
        f_channels = channels if f_channels is None else int(f_channels)
        h_channels = channels if h_channels is None else int(h_channels)
        if f_channels < 1 or h_channels < 1:
            raise ValueError("attention channel counts must be positive")

        self.pool_size = int(pool_size)
        # The reference's ``conv`` helper defaults to ``use_bias=True`` for
        # the attention projections and initializes those biases to zero.
        self.f_conv = nn.Conv2d(channels, f_channels, kernel_size=1, bias=True)
        self.g_conv = nn.Conv2d(channels, f_channels, kernel_size=1, bias=True)
        self.h_conv = nn.Conv2d(channels, h_channels, kernel_size=1, bias=True)
        self.attn_conv = nn.Conv2d(h_channels, channels, kernel_size=1, bias=True)
        for projection in (self.f_conv, self.g_conv, self.h_conv, self.attn_conv):
            nn.init.zeros_(projection.bias)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape

        f = _same_max_pool2d(self.f_conv(x), self.pool_size, self.pool_size)
        g = self.g_conv(x)
        h = _same_max_pool2d(self.h_conv(x), self.pool_size, self.pool_size)

        g_flat = g.flatten(2).transpose(1, 2)  # B x N x Cg
        f_flat = f.flatten(2)  # B x Cg x Nf
        h_flat = h.flatten(2).transpose(1, 2)  # B x Nf x Ch

        attention = torch.bmm(g_flat, f_flat)  # B x N x Nf
        attention = torch.softmax(attention, dim=-1)
        out = torch.bmm(attention, h_flat)  # B x N x Ch
        out = out.transpose(1, 2).reshape(batch, h_flat.shape[-1], height, width)
        out = self.attn_conv(out)
        return self.gamma * out + x


class ResBlockUp(nn.Module):
    """Residual block that upsamples by 2x (``resblock_up`` in the reference)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.res1_bn = _batch_norm(in_channels)
        self.res1_conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False,
        )
        self.res2_bn = _batch_norm(out_channels)
        self.res2_conv = nn.ConvTranspose2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.skip_conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.res1_bn(x), inplace=True)
        out = self.res1_conv(out)
        out = F.relu(self.res2_bn(out), inplace=True)
        out = self.res2_conv(out)
        return out + self.skip_conv(x)


class DeepCODEncoder(nn.Module):
    """Compressive-sensing encoder: 4x4 convolution with stride 4."""

    def __init__(self, in_channels: int = 3, compress_ratio: float = 0.1) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        if not 0.0 < compress_ratio <= 1.0:
            raise ValueError("compress_ratio must be in (0, 1]")

        self.in_channels = int(in_channels)
        self.compress_ratio = float(compress_ratio)
        self.out_channels = max(
            int(self.in_channels * self.compress_ratio * ENCODER_STRIDE**2), 1
        )
        if self.in_channels > 255:
            raise ValueError("in_channels must be at most 255")
        if self.out_channels > 255:
            raise ValueError(
                "compress_ratio produces more than 255 latent channels"
            )
        self.samp_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=4,
            stride=4,
            padding=0,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected a 4-D tensor, got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        if x.shape[-2] < 4 or x.shape[-1] < 4:
            raise ValueError("input spatial dimensions must be at least 4x4")
        return self.samp_conv(x)


class VectorQuantizer(nn.Module):
    """Straight-through scalar quantizer with learnable centers.

    Mirrors the reference's ``quant_centers`` logic::

        quant_dist = square(abs(c_sample - quant_centers))
        phi_soft   = softmax(-quant_dist)
        phi_hard   = one_hot(argmax(phi_soft))
        c_sample_q = sum(phi_soft * centers)
                     + stop_gradient(sum(phi_hard * centers) - sum(phi_soft * centers))

    The forward value is therefore the hard nearest center, while gradients
    flow through the soft assignment.
    """

    def __init__(self, num_centers: int = 8, init_range: float = 16.0) -> None:
        super().__init__()
        if num_centers < 2:
            raise ValueError("num_centers must be at least 2")
        if num_centers > 256:
            raise ValueError("num_centers must be at most 256 (8 bits per symbol)")
        self.num_centers = int(num_centers)
        self.init_range = float(init_range)
        self.centers = nn.Parameter(
            torch.empty(self.num_centers).uniform_(-self.init_range, self.init_range)
        )

    @property
    def bits_per_symbol(self) -> int:
        return max(1, (self.num_centers - 1).bit_length())

    def forward(
        self, z: torch.Tensor, hard: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize ``z``.

        Returns ``(z_quantized, symbol_indices, soft_assignment)``.
        """

        distance = (z.unsqueeze(-1) - self.centers).pow(2)
        phi_soft = torch.softmax(-distance, dim=-1)
        symbols = phi_soft.argmax(dim=-1)
        phi_hard = F.one_hot(symbols, self.num_centers).to(dtype=z.dtype)

        soft = (phi_soft * self.centers).sum(dim=-1)
        hard_value = (phi_hard * self.centers).sum(dim=-1)
        if hard:
            quantized = soft + (hard_value - soft).detach()
        else:
            quantized = soft
        return quantized, symbols, phi_soft


class DeepCODDecoder(nn.Module):
    """DeepCOD decoder: attention + two residual upsampling stages."""

    def __init__(
        self,
        latent_channels: int,
        out_channels: int = 3,
        image_mean: Sequence[float] = IMAGENET_MEANS,
    ) -> None:
        super().__init__()
        if len(image_mean) != out_channels:
            raise ValueError(
                f"image_mean has {len(image_mean)} values for {out_channels} channels"
            )

        self.latent_channels = int(latent_channels)
        self.out_channels = int(out_channels)
        self.attention1 = SelfAttention(self.latent_channels, pool_size=4)
        self.up1 = ResBlockUp(self.latent_channels, 64)
        self.attention2 = SelfAttention(
            64,
            pool_size=8,
            f_channels=max(64 // 8, 1),
            h_channels=max(64 // 4, 1),
        )
        self.up2 = ResBlockUp(64, 32)
        self.out_bn = _batch_norm(32)
        self.out_conv = nn.Conv2d(32, self.out_channels, kernel_size=3, padding=1, bias=False)
        self.register_buffer(
            "_image_mean",
            torch.tensor(tuple(image_mean), dtype=torch.float32).view(1, out_channels, 1, 1),
            persistent=False,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.attention1(z)
        out = self.up1(out)
        out = self.attention2(out)
        out = self.up2(out)
        out = F.relu(self.out_bn(out), inplace=True)
        out = self.out_conv(out)
        out = torch.tanh(out)
        mean = self._image_mean.to(device=out.device, dtype=out.dtype)
        return (out + 1.0) * 127.5 - mean


# ---------------------------------------------------------------------------
# Bitstream helpers
# ---------------------------------------------------------------------------
def _pack_symbols(symbols: np.ndarray, bits: int) -> bytes:
    """Pack integer symbols into a big-endian bitstream."""

    raw = np.asarray(symbols)
    if raw.size == 0:
        return b""
    if not 1 <= bits <= 8:
        raise ValueError("bits must be in [1, 8]")
    if raw.min() < 0 or raw.max() > 255:
        raise ValueError("symbols must be in [0, 255]")

    flat = raw.astype(np.uint8).reshape(-1)
    if int(flat.max()) >= (1 << bits):
        raise ValueError("symbol value does not fit in the requested bit width")

    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint8)
    bit_matrix = ((flat[:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(bit_matrix.reshape(-1)).tobytes()


def _unpack_symbols(data: bytes, count: int, bits: int) -> np.ndarray:
    """Inverse of :func:`_pack_symbols`."""

    if not 1 <= bits <= 8:
        raise ValueError("bits must be in [1, 8]")
    if count == 0:
        return np.empty(0, dtype=np.uint8)

    raw = np.frombuffer(data, dtype=np.uint8)
    needed_bits = count * bits
    if raw.size * 8 < needed_bits:
        raise ValueError("bitstream is shorter than the declared symbol count")

    bit_matrix = np.unpackbits(raw)[:needed_bits].reshape(count, bits)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint16)
    values = (bit_matrix.astype(np.uint16) << shifts).sum(axis=1)
    return values.astype(np.uint8)


@dataclass(frozen=True)
class CompressedImage:
    """A DeepCOD bitstream plus the metadata needed to decode it."""

    data: bytes
    original_size: tuple[int, int]
    latent_shape: tuple[int, int, int]
    image_channels: int
    num_symbols: int
    bits_per_symbol: int

    @property
    def header_size(self) -> int:
        return _HEADER.size

    @property
    def payload(self) -> bytes:
        return self.data[_HEADER.size :]

    @property
    def size_bytes(self) -> int:
        return len(self.data)

    @property
    def raw_size_bytes(self) -> int:
        height, width = self.original_size
        return height * width * self.image_channels

    @property
    def bpp(self) -> float:
        """Bits per original pixel, including the bitstream header."""

        height, width = self.original_size
        return (self.size_bytes * 8) / (height * width)

    @property
    def compression_ratio(self) -> float:
        """Original bytes divided by compressed bytes."""

        return self.raw_size_bytes / self.size_bytes

    def to_bytes(self) -> bytes:
        return self.data

    def __bytes__(self) -> bytes:
        return self.data

    def __getitem__(self, key: str):
        """Dict-like access for parity with the ``jpeg.py`` result records."""

        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default=None):
        """Dict-like ``get`` for parity with the ``jpeg.py`` result records."""

        return getattr(self, key, default)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> "CompressedImage":
        raw = bytes(data)
        if len(raw) < _HEADER.size:
            raise ValueError("data is too short to contain a DeepCOD header")

        (
            magic,
            version,
            bits,
            latent_channels,
            image_channels,
            latent_height,
            latent_width,
            original_height,
            original_width,
            num_symbols,
        ) = _HEADER.unpack_from(raw)

        if magic != _MAGIC:
            raise ValueError("not a DeepCOD bitstream (bad magic)")
        if version != _FORMAT_VERSION:
            raise ValueError(f"unsupported DeepCOD bitstream version {version}")
        if not 1 <= bits <= 8:
            raise ValueError("corrupt DeepCOD header: invalid bit width")
        if latent_channels < 1 or latent_height < 1 or latent_width < 1:
            raise ValueError("corrupt DeepCOD header: empty latent shape")
        if image_channels < 1 or original_height < 1 or original_width < 1:
            raise ValueError("corrupt DeepCOD header: empty image shape")
        if (
            original_height > latent_height * ENCODER_STRIDE
            or original_width > latent_width * ENCODER_STRIDE
        ):
            raise ValueError(
                "corrupt DeepCOD header: original image exceeds the decoded size"
            )

        expected_symbols = latent_channels * latent_height * latent_width
        if num_symbols != expected_symbols:
            raise ValueError(
                "corrupt DeepCOD header: symbol count does not match latent shape"
            )
        expected_payload = (num_symbols * bits + 7) // 8
        payload = raw[_HEADER.size :]
        if len(payload) != expected_payload:
            raise ValueError(
                "corrupt DeepCOD bitstream: payload length does not match header"
            )

        return cls(
            data=raw,
            original_size=(original_height, original_width),
            latent_shape=(latent_channels, latent_height, latent_width),
            image_channels=image_channels,
            num_symbols=num_symbols,
            bits_per_symbol=bits,
        )


# ---------------------------------------------------------------------------
# Image conversion helpers
# ---------------------------------------------------------------------------
def load_image(path: str | Path, channel_order: str = "rgb") -> np.ndarray:
    """Load an image as ``uint8`` HxWx3, optionally converted to BGR."""

    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Pillow is required to load image files") from exc

    if channel_order.lower() not in {"rgb", "bgr"}:
        raise ValueError("channel_order must be 'rgb' or 'bgr'")
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    if channel_order.lower() == "bgr":
        array = array[..., ::-1]
    return np.ascontiguousarray(array)


def save_image(path: str | Path, image: np.ndarray, channel_order: str = "rgb") -> None:
    """Save an ``uint8`` HxWx3 image, converting BGR back to RGB if needed."""

    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Pillow is required to save image files") from exc

    if channel_order.lower() not in {"rgb", "bgr"}:
        raise ValueError("channel_order must be 'rgb' or 'bgr'")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("save_image expects an HxWx3 image")
    if channel_order.lower() == "bgr":
        array = array[..., ::-1]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).round().astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(array)).save(path)


def preprocess_image(
    image: object,
    channel_order: str = "rgb",
    image_mean: Sequence[float] = IMAGENET_MEANS,
) -> torch.Tensor:
    """Convert an image to the reference's model space.

    Returns a ``1 x 3 x H x W`` float32 tensor: RGB, ``[0, 255]``, with the
    supplied channel means subtracted (ImageNet means by default).
    """

    means = np.asarray(image_mean, dtype=np.float32).reshape(-1)
    if means.size != 3:
        raise ValueError("image_mean must contain 3 values")

    if isinstance(image, (str, Path)):
        image = load_image(image, channel_order=channel_order)
        channel_order = "rgb"

    if hasattr(image, "convert"):  # PIL.Image.Image
        image = np.asarray(image.convert("RGB"))  # type: ignore[union-attr]

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3:
        raise ValueError(f"expected an HxW or HxWxC image, got shape {array.shape}")
    if array.shape[2] == 4:
        array = array[..., :3]
    if array.shape[2] != 3:
        raise ValueError(f"expected 3 channels, got {array.shape[2]}")

    if channel_order.lower() == "bgr":
        array = array[..., ::-1]
    elif channel_order.lower() != "rgb":
        raise ValueError("channel_order must be 'rgb' or 'bgr'")

    array = array.astype(np.float32)
    if (
        np.issubdtype(np.asarray(image).dtype, np.floating)
        and array.size > 0
        and float(array.min()) >= 0.0
        and float(array.max()) <= 1.0
    ):
        array = array * 255.0

    array = array - means
    tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
    return tensor.unsqueeze(0)


def postprocess_image(
    recon: torch.Tensor,
    channel_order: str = "rgb",
    image_mean: Sequence[float] = IMAGENET_MEANS,
) -> np.ndarray:
    """Convert a model-space reconstruction back to ``uint8`` HxWx3."""

    means = np.asarray(image_mean, dtype=np.float32).reshape(-1)
    if means.size != 3:
        raise ValueError("image_mean must contain 3 values")

    if recon.ndim == 4:
        if recon.shape[0] != 1:
            raise ValueError("postprocess_image expects a single image")
        recon = recon[0]
    if recon.ndim != 3 or recon.shape[0] != 3:
        raise ValueError("postprocess_image expects a 3xHxW tensor")

    array = recon.detach().float().cpu().permute(1, 2, 0).numpy()
    array = array + means
    array = np.clip(array, 0.0, 255.0)
    array = np.rint(array).astype(np.uint8)

    if channel_order.lower() == "bgr":
        array = array[..., ::-1]
    elif channel_order.lower() != "rgb":
        raise ValueError("channel_order must be 'rgb' or 'bgr'")
    return np.ascontiguousarray(array)


# ---------------------------------------------------------------------------
# DeepCOD model
# ---------------------------------------------------------------------------
class DeepCOD(nn.Module):
    """Standalone DeepCOD endecoder.

    Args:
        compress_ratio: Target ratio before quantization.  The latent has
            ``max(int(in_channels * compress_ratio * 16), 1)`` channels and
            1/16 of the spatial resolution.
        num_centers: Number of scalar quantization centers (8 in the paper).
        spectral_norm: Apply spectral normalization to every convolution,
            matching the reference training configuration.
        in_channels: Input image channels (3 for RGB).
        out_channels: Reconstructed image channels (3 for RGB).
        image_mean: Channel means used for de-normalization.
    """

    def __init__(
        self,
        compress_ratio: float = 0.1,
        num_centers: int = 8,
        spectral_norm: bool | str = True,
        in_channels: int = 3,
        out_channels: int = 3,
        image_mean: Sequence[float] = IMAGENET_MEANS,
    ) -> None:
        super().__init__()
        self.compress_ratio = float(compress_ratio)
        self.num_centers = int(num_centers)
        self.spectral_norm = _as_bool(spectral_norm)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.image_mean = tuple(float(value) for value in image_mean)
        if not 1 <= self.in_channels <= 255:
            raise ValueError("in_channels must be in [1, 255]")
        if self.out_channels < 1:
            raise ValueError("out_channels must be positive")

        self.encoder = DeepCODEncoder(
            in_channels=self.in_channels,
            compress_ratio=self.compress_ratio,
        )
        self.quantizer = VectorQuantizer(num_centers=self.num_centers)
        self.decoder = DeepCODDecoder(
            latent_channels=self.encoder.out_channels,
            out_channels=self.out_channels,
            image_mean=self.image_mean,
        )

        _init_conv_weights(self)
        if self.spectral_norm:
            _apply_spectral_norm(self)

    # -- properties --------------------------------------------------------
    @property
    def latent_channels(self) -> int:
        return self.encoder.out_channels

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    # -- core model --------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode model-space images to the compressive latent."""

        return self.encoder(x)

    def quantize(
        self, z: torch.Tensor, hard: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize a latent with the reference's straight-through estimator."""

        return self.quantizer(z, hard=hard)

    def decode(self, z_quantized: torch.Tensor) -> torch.Tensor:
        """Decode quantized latents to model-space images."""

        return self.decoder(z_quantized)

    def forward(
        self,
        x: torch.Tensor,
        hard: bool = True,
        return_latent: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the endecoder.

        By default returns only the reconstruction, which is the convenient
        PyTorch convention.  With ``return_latent=True`` returns
        ``(latent, reconstruction)`` in the same order as the reference
        implementation.
        """

        latent = self.encode(x)
        quantized, _, _ = self.quantize(latent, hard=hard)
        reconstruction = self.decode(quantized)
        if return_latent:
            return latent, reconstruction
        return reconstruction

    def reconstruct(self, x: torch.Tensor, hard: bool = True) -> torch.Tensor:
        """Return only the reconstruction for model-space input."""

        return self.forward(x, hard=hard)

    # -- image codec -------------------------------------------------------
    def compress(self, image, channel_order: str = "rgb") -> CompressedImage:
        """Compress an image into a DeepCOD bitstream.

        ``image`` may be a path, a PIL image, or an HxWx3 ``uint8`` array.
        """

        if self.in_channels != 3:
            raise ValueError(
                "compress() is only defined for 3-channel models; "
                "use compress_tensor() for other channel counts"
            )
        tensor = preprocess_image(
            image,
            channel_order=channel_order,
            image_mean=self.image_mean,
        )
        return self.compress_tensor(tensor)

    def decompress(
        self, compressed: CompressedImage | bytes, channel_order: str = "rgb"
    ) -> np.ndarray:
        """Decode a DeepCOD bitstream back to an ``uint8`` HxWx3 image."""

        if self.out_channels != 3:
            raise ValueError(
                "decompress() is only defined for 3-channel models; "
                "use decompress_tensor() for other channel counts"
            )
        recon = self.decompress_tensor(compressed)
        return postprocess_image(
            recon,
            channel_order=channel_order,
            image_mean=self.image_mean,
        )

    @torch.no_grad()
    def compress_tensor(self, image: torch.Tensor) -> CompressedImage:
        """Compress a model-space ``1 x C x H x W`` tensor."""

        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4:
            raise ValueError(f"expected a 4-D tensor, got shape {tuple(image.shape)}")
        if image.shape[0] != 1:
            raise ValueError("compress_tensor supports one image at a time")
        if image.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, got {image.shape[1]}"
            )

        height, width = int(image.shape[-2]), int(image.shape[-1])
        if height < 1 or width < 1:
            raise ValueError("image dimensions must be positive")
        if height > 65535 or width > 65535:
            raise ValueError("image dimensions must fit in 16 bits")

        was_training = self.training
        self.eval()
        try:
            x = image.to(device=self.device, dtype=self.dtype)
            pad_height = (-height) % ENCODER_STRIDE
            pad_width = (-width) % ENCODER_STRIDE
            if pad_height or pad_width:
                x = F.pad(x, (0, pad_width, 0, pad_height), mode="replicate")

            latent = self.encode(x)
            _, symbols, _ = self.quantize(latent, hard=True)

            latent_channels, latent_height, latent_width = (
                int(symbols.shape[1]),
                int(symbols.shape[2]),
                int(symbols.shape[3]),
            )
            symbol_array = symbols[0].reshape(-1).cpu().numpy()
            payload = _pack_symbols(
                symbol_array, self.quantizer.bits_per_symbol
            )
            header = _HEADER.pack(
                _MAGIC,
                _FORMAT_VERSION,
                self.quantizer.bits_per_symbol,
                latent_channels,
                self.in_channels,
                latent_height,
                latent_width,
                height,
                width,
                int(symbol_array.size),
            )
            return CompressedImage(
                data=header + payload,
                original_size=(height, width),
                latent_shape=(latent_channels, latent_height, latent_width),
                image_channels=self.in_channels,
                num_symbols=int(symbol_array.size),
                bits_per_symbol=self.quantizer.bits_per_symbol,
            )
        finally:
            self.train(was_training)

    @torch.no_grad()
    def decompress_tensor(
        self, compressed: CompressedImage | bytes
    ) -> torch.Tensor:
        """Decode a bitstream to a model-space ``1 x C x H x W`` tensor."""

        if isinstance(compressed, (bytes, bytearray, memoryview)):
            compressed = CompressedImage.from_bytes(compressed)
        if not isinstance(compressed, CompressedImage):
            raise TypeError("compressed must be CompressedImage or bytes")

        if compressed.latent_shape[0] != self.latent_channels:
            raise ValueError(
                "bitstream latent channels do not match this model: "
                f"{compressed.latent_shape[0]} != {self.latent_channels}"
            )
        if compressed.bits_per_symbol != self.quantizer.bits_per_symbol:
            raise ValueError(
                "bitstream bit width does not match this model: "
                f"{compressed.bits_per_symbol} != {self.quantizer.bits_per_symbol}"
            )

        symbols = _unpack_symbols(
            compressed.payload,
            compressed.num_symbols,
            compressed.bits_per_symbol,
        )
        if symbols.size and int(symbols.max()) >= self.quantizer.num_centers:
            raise ValueError("bitstream contains a symbol outside the codebook")

        was_training = self.training
        self.eval()
        try:
            indices = torch.from_numpy(symbols.astype(np.int64)).view(
                1, *compressed.latent_shape
            )
            indices = indices.to(device=self.device)
            centers = self.quantizer.centers.detach().to(device=self.device)
            z_quantized = centers[indices]
            recon = self.decode(z_quantized)

            original_height, original_width = compressed.original_size
            return recon[..., :original_height, :original_width]
        finally:
            self.train(was_training)

    # -- persistence -------------------------------------------------------
    def config(self) -> dict:
        """Constructor arguments needed to rebuild this model."""

        return {
            "compress_ratio": self.compress_ratio,
            "num_centers": self.num_centers,
            "spectral_norm": self.spectral_norm,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "image_mean": self.image_mean,
        }

    def save(
        self,
        path: str | Path,
        optimizer: torch.optim.Optimizer | None = None,
        **metadata,
    ) -> None:
        """Save a checkpoint that :meth:`load` can restore."""

        payload = {
            "format_version": _FORMAT_VERSION,
            "config": self.config(),
            "state_dict": self.state_dict(),
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        payload.update(metadata)

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> "DeepCOD":
        """Rebuild a model from a checkpoint written by :meth:`save`."""

        payload = torch.load(path, map_location=map_location, weights_only=False)
        if not isinstance(payload, dict) or "config" not in payload:
            raise ValueError("checkpoint does not contain a DeepCOD config")
        model = cls(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


# ---------------------------------------------------------------------------
# Loss and convenience functions
# ---------------------------------------------------------------------------
def reconstruction_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    scale: float = 10.0,
) -> torch.Tensor:
    """Reference reconstruction loss: ``scale * mean(((recon - target) / 127.5)^2)``."""

    if reconstruction.shape != target.shape:
        raise ValueError(
            f"shape mismatch: {tuple(reconstruction.shape)} != {tuple(target.shape)}"
        )
    return scale * torch.mean(((reconstruction - target) / 127.5) ** 2)


def _resolve_model(
    model: DeepCOD | None,
    checkpoint: str | Path | None,
    device: str | torch.device | None,
) -> DeepCOD:
    if model is None:
        if checkpoint is None:
            raise ValueError("either model or checkpoint must be provided")
        model = DeepCOD.load(checkpoint, map_location=device or "cpu")
    if device is not None:
        model = model.to(device)
    model.eval()
    return model


def compress_image(
    image,
    model: DeepCOD | None = None,
    *,
    checkpoint: str | Path | None = None,
    channel_order: str = "rgb",
    device: str | torch.device | None = None,
) -> CompressedImage:
    """Convenience wrapper around :meth:`DeepCOD.compress`."""

    model = _resolve_model(model, checkpoint, device)
    return model.compress(image, channel_order=channel_order)


def decompress_image(
    compressed: CompressedImage | bytes,
    model: DeepCOD | None = None,
    *,
    checkpoint: str | Path | None = None,
    channel_order: str = "rgb",
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Convenience wrapper around :meth:`DeepCOD.decompress`."""

    model = _resolve_model(model, checkpoint, device)
    return model.decompress(compressed, channel_order=channel_order)


# ---------------------------------------------------------------------------
# Context-aware tiling
# ---------------------------------------------------------------------------
_CONTEXT_MODULE = None


def _load_context_module():
    """Load ``src/context_derivation.py`` without requiring it at import time.

    ``context_derivation`` imports OpenCV, while the core DeepCOD codec only
    needs PyTorch and Pillow.  Keeping the import lazy means the normal codec
    still works in torch-only environments; only the context-aware helpers
    need OpenCV (or a caller-supplied ``quality_grid``).
    """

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
                "context-aware DeepCOD compression requires OpenCV "
                "(install opencv-python or opencv-contrib-python)"
            ) from exc
        _CONTEXT_MODULE = module
    return _CONTEXT_MODULE


@dataclass(frozen=True)
class ContextTile:
    """One independently coded tile and the context values that chose it."""

    box: tuple[int, int, int, int]
    quality: float
    model_index: int
    compressed: CompressedImage
    scale: float = 1.0

    @property
    def size_bytes(self) -> int:
        return self.compressed.size_bytes

    @property
    def data(self) -> bytes:
        return self.compressed.data

    def __getitem__(self, key: str):
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc


@dataclass
class ContextCompressedImage:
    """A context-aware DeepCOD image made of independently coded tiles."""

    tiles: tuple[ContextTile, ...]
    original_size: tuple[int, int]
    tile_size: int
    quality_grid: np.ndarray
    model_count: int
    quality_scaling: bool

    @property
    def size_bytes(self) -> int:
        return sum(tile.size_bytes for tile in self.tiles)

    @property
    def raw_size_bytes(self) -> int:
        height, width = self.original_size
        return height * width * 3

    @property
    def bpp(self) -> float:
        """Bits per original pixel, including each tile's bitstream header."""

        height, width = self.original_size
        return (self.size_bytes * 8.0) / (height * width)

    @property
    def compression_ratio(self) -> float:
        return self.raw_size_bytes / self.size_bytes if self.size_bytes else 0.0

    def __getitem__(self, key: str):
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default=None):
        return getattr(self, key, default)


def _as_bgr_array(image, channel_order: str = "bgr") -> np.ndarray:
    """Return a contiguous uint8 BGR image from a path, PIL image or array."""

    if channel_order.lower() not in {"rgb", "bgr"}:
        raise ValueError("channel_order must be 'rgb' or 'bgr'")

    if isinstance(image, (str, Path)):
        array = load_image(image, channel_order="bgr")
    elif hasattr(image, "convert"):  # PIL.Image.Image
        array = np.array(image.convert("RGB"), dtype=np.uint8)[..., ::-1]
    else:
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        if array.ndim != 3:
            raise ValueError(f"expected an HxW or HxWxC image, got shape {array.shape}")
        if array.shape[2] == 4:
            array = array[..., :3]
        if array.shape[2] != 3:
            raise ValueError(f"expected 3 channels, got {array.shape[2]}")
        if channel_order.lower() == "rgb":
            array = array[..., ::-1]

    if np.issubdtype(array.dtype, np.floating):
        if array.size and float(array.min()) >= 0.0 and float(array.max()) <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0.0, 255.0)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255)
    return np.ascontiguousarray(array.astype(np.uint8, copy=False))


def _normalize_quality_grid(grid: np.ndarray) -> np.ndarray:
    array = np.asarray(grid, dtype=np.float32)
    if array.size == 0:
        return array
    low = float(array.min())
    high = float(array.max())
    if high - low < 1e-8:
        return np.full_like(array, 0.5)
    return (array - low) / (high - low)


def _quality_to_model_index(quality: float, count: int) -> int:
    if count <= 1:
        return 0
    return max(0, min(count - 1, int(float(quality) * count)))


def _resize_tile(tile: np.ndarray, scale: float) -> tuple[np.ndarray, float]:
    """Resize a tile for single-model quality scaling."""

    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Pillow is required for quality scaling") from exc

    height, width = tile.shape[:2]
    new_height = max(ENCODER_STRIDE, int(round(height * scale)))
    new_width = max(ENCODER_STRIDE, int(round(width * scale)))
    if new_height == height and new_width == width:
        return tile, 1.0
    resized = np.asarray(
        Image.fromarray(tile).resize((new_width, new_height), Image.BICUBIC)
    )
    return np.ascontiguousarray(resized), new_height / height


def _resize_reconstruction(
    image: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    if image.shape[1] == width and image.shape[0] == height:
        return image
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Pillow is required for quality scaling") from exc
    resized = np.asarray(Image.fromarray(image).resize((width, height), Image.BICUBIC))
    return np.ascontiguousarray(resized)


def _as_model_list(models) -> list[DeepCOD]:
    if isinstance(models, DeepCOD):
        model_list = [models]
    else:
        try:
            model_list = list(models)
        except TypeError as exc:
            raise TypeError(
                "models must be a DeepCOD or a sequence of DeepCOD models"
            ) from exc
    if not model_list:
        raise ValueError("at least one DeepCOD model is required")
    if not all(isinstance(model, DeepCOD) for model in model_list):
        raise TypeError("every entry in models must be a DeepCOD instance")
    return model_list


def compress_with_context(
    image,
    models: DeepCOD | Sequence[DeepCOD],
    *,
    tile_size: int = 64,
    weights: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    quality_grid: np.ndarray | Sequence[Sequence[float]] | None = None,
    normalize_quality: bool = True,
    quality_scaling: bool | None = None,
    channel_order: str = "bgr",
) -> ContextCompressedImage:
    """Compress an image with a context-derived choice for every tile.

    Args:
        image: Path, PIL image, or HxWx3 array.
        models: One model or an ordered sequence of models.  With several
            models, each tile uses the model selected by its quality value;
            order them from lowest to highest rate/quality.
        tile_size: Square tile size in pixels (minimum 4).
        weights: FAST, STAR and ORB feature weights.
        quality_grid: Optional precomputed quality grid.  When omitted,
            :mod:`context_derivation` is imported lazily and used.
        normalize_quality: Min-max normalize the grid before choosing models.
        quality_scaling: With one model, resize low-quality tiles before
            encoding and upsample the reconstruction.  ``None`` enables this
            automatically for a single model and disables it for a model bank.
        channel_order: Channel order of ``image`` and of the returned
            reconstruction (``"bgr"`` by default, matching OpenCV).
    """

    if tile_size < ENCODER_STRIDE:
        raise ValueError(f"tile_size must be at least {ENCODER_STRIDE}")
    model_list = _as_model_list(models)
    bgr = _as_bgr_array(image, channel_order=channel_order)
    height, width = bgr.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("image dimensions must be positive")
    rows = math.ceil(height / tile_size)
    columns = math.ceil(width / tile_size)

    if quality_grid is None:
        context = _load_context_module()
        grid = context.extract_quality_grid(
            bgr,
            tile_size=tile_size,
            weights=list(weights),
            pad=True,
        )
        if grid is None:
            raise RuntimeError("context derivation could not build a quality grid")
    else:
        grid = np.asarray(quality_grid, dtype=np.float32)

    grid = np.asarray(grid, dtype=np.float32)
    if grid.ndim != 2:
        raise ValueError("quality_grid must be a 2-D array")
    if not np.isfinite(grid).all():
        raise ValueError("quality_grid must contain only finite values")
    if grid.shape[0] < rows or grid.shape[1] < columns:
        raise ValueError(
            "quality_grid is smaller than the image tile grid: "
            f"{grid.shape} vs {(rows, columns)}"
        )
    grid = np.ascontiguousarray(grid[:rows, :columns])
    if normalize_quality:
        grid = _normalize_quality_grid(grid)
    else:
        grid = np.clip(grid, 0.0, 1.0)

    if quality_scaling is None:
        quality_scaling = len(model_list) == 1
    if quality_scaling and len(model_list) != 1:
        raise ValueError("quality_scaling is only supported with a single model")
    quality_scaling = bool(quality_scaling)

    tiles: list[ContextTile] = []
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            right = min(left + tile_size, width)
            bottom = min(top + tile_size, height)
            quality = float(grid[top // tile_size, left // tile_size])
            tile = bgr[top:bottom, left:right]
            scale = 1.0
            if quality_scaling:
                scale = 0.5 + 0.5 * quality
                tile, scale = _resize_tile(tile, scale)
            model_index = _quality_to_model_index(quality, len(model_list))
            compressed = model_list[model_index].compress(
                tile,
                channel_order="bgr",
            )
            tiles.append(
                ContextTile(
                    box=(left, top, right, bottom),
                    quality=quality,
                    model_index=model_index,
                    compressed=compressed,
                    scale=scale,
                )
            )

    return ContextCompressedImage(
        tiles=tuple(tiles),
        original_size=(height, width),
        tile_size=tile_size,
        quality_grid=grid,
        model_count=len(model_list),
        quality_scaling=quality_scaling,
    )


def decompress_with_context(
    result: ContextCompressedImage,
    models: DeepCOD | Sequence[DeepCOD],
    channel_order: str = "bgr",
) -> np.ndarray:
    """Decode a :class:`ContextCompressedImage` back to an HxWx3 image."""

    if not isinstance(result, ContextCompressedImage):
        raise TypeError("result must be a ContextCompressedImage")
    if channel_order.lower() not in {"rgb", "bgr"}:
        raise ValueError("channel_order must be 'rgb' or 'bgr'")

    model_list = _as_model_list(models)
    if len(model_list) < result.model_count:
        raise ValueError(
            "not enough models to decode this result: "
            f"{len(model_list)} < {result.model_count}"
        )

    height, width = result.original_size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for tile in result.tiles:
        if not 0 <= tile.model_index < len(model_list):
            raise ValueError(f"invalid model index {tile.model_index} in tile")
        left, top, right, bottom = tile.box
        recon = model_list[tile.model_index].decompress(
            tile.compressed,
            channel_order="bgr",
        )
        recon = _resize_reconstruction(recon, right - left, bottom - top)
        canvas[top:bottom, left:right] = recon

    if channel_order.lower() == "rgb":
        canvas = canvas[..., ::-1]
    return np.ascontiguousarray(canvas)


def context_aware_roundtrip(
    image,
    models: DeepCOD | Sequence[DeepCOD],
    *,
    output_path: str | Path | None = None,
    channel_order: str = "bgr",
    **kwargs,
) -> tuple[np.ndarray, ContextCompressedImage]:
    """Compress and reconstruct an image with context-aware tile quality."""

    result = compress_with_context(
        image,
        models,
        channel_order=channel_order,
        **kwargs,
    )
    reconstructed = decompress_with_context(
        result,
        models,
        channel_order=channel_order,
    )
    if output_path is not None:
        save_image(output_path, reconstructed, channel_order=channel_order)
    return reconstructed, result


def save_checkpoint(
    model: DeepCOD,
    path: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    **metadata,
) -> None:
    """Module-level alias for :meth:`DeepCOD.save`."""

    model.save(path, optimizer=optimizer, **metadata)


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> DeepCOD:
    """Module-level alias for :meth:`DeepCOD.load`."""

    return DeepCOD.load(path, map_location=map_location)


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def _iter_image_paths(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            child
            for child in path.rglob("*")
            if child.is_file() and child.suffix.lower() in _IMAGE_SUFFIXES
        )
    raise FileNotFoundError(path)


def _run_self_test() -> int:
    """Small smoke test used by ``python DeepCOD.py --self-test``."""

    torch.manual_seed(0)
    np.random.seed(0)
    model = DeepCOD(compress_ratio=0.1, num_centers=8, spectral_norm=True).eval()

    x = torch.rand(1, 3, 64, 64) * 255.0
    x = x - torch.tensor(IMAGENET_MEANS).view(1, 3, 1, 1)
    with torch.no_grad():
        latent, recon = model(x, return_latent=True)
    assert recon.shape == x.shape, (recon.shape, x.shape)
    assert latent.shape[1] == model.latent_channels

    image = (np.random.rand(65, 67, 3) * 255).astype(np.uint8)
    payload = model.compress(image)
    restored = model.decompress(payload)
    assert restored.shape == image.shape, (restored.shape, image.shape)
    assert restored.dtype == np.uint8

    context_grid = np.array(
        [[0.1, 0.9], [0.8, 0.2]],
        dtype=np.float32,
    )
    context_image = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    context_payload = compress_with_context(
        context_image,
        model,
        tile_size=32,
        quality_grid=context_grid,
        quality_scaling=True,
        channel_order="bgr",
    )
    context_restored = decompress_with_context(
        context_payload,
        model,
        channel_order="bgr",
    )
    assert context_restored.shape == context_image.shape
    assert len(context_payload.tiles) == 4
    assert context_payload.size_bytes > 0

    model_bank = [
        model,
        DeepCOD(compress_ratio=0.1, num_centers=8, spectral_norm=True).eval(),
    ]
    bank_payload = compress_with_context(
        context_image,
        model_bank,
        tile_size=32,
        quality_grid=context_grid,
        quality_scaling=False,
        channel_order="bgr",
    )
    assert {tile.model_index for tile in bank_payload.tiles} == {0, 1}
    bank_restored = decompress_with_context(
        bank_payload,
        model_bank,
        channel_order="bgr",
    )
    assert bank_restored.shape == context_image.shape

    print(
        "DeepCOD self-test passed: "
        f"latent={tuple(latent.shape)}, recon={tuple(recon.shape)}, "
        f"compressed={payload.size_bytes} B, raw={payload.raw_size_bytes} B, "
        f"bpp={payload.bpp:.3f}, "
        f"context_tiles={len(context_payload.tiles)}, "
        f"context_bpp={context_payload.bpp:.3f}"
    )
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compress images with the DeepCOD endecoder."
    )
    parser.add_argument("--input", type=Path, help="input image or directory")
    parser.add_argument("--output", type=Path, help="output image or directory")
    parser.add_argument("--checkpoint", type=Path, help="trained DeepCOD checkpoint")
    parser.add_argument(
        "--channel-order",
        choices=("rgb", "bgr"),
        default="rgb",
        help="channel order of input and output images (default: rgb)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compress-ratio", type=float, default=0.1)
    parser.add_argument("--num-centers", type=int, default=8)
    parser.add_argument(
        "--no-spectral-norm",
        action="store_true",
        help="disable spectral normalization (only for a randomly initialized model)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run a small synthetic validation instead of compressing files",
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="derive per-tile quality from context_derivation.py",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=64,
        help="tile size for --context (default: 64)",
    )
    parser.add_argument(
        "--no-quality-scaling",
        action="store_true",
        help=(
            "with --context and one model, keep every tile at full resolution "
            "instead of scaling low-quality tiles"
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test or args.input is None:
        return _run_self_test()
    if args.output is None:
        parser.error("--output is required when --input is provided")
    if args.context and args.tile_size < ENCODER_STRIDE:
        parser.error(f"--tile-size must be at least {ENCODER_STRIDE} for DeepCOD")

    if args.checkpoint is not None:
        model = DeepCOD.load(args.checkpoint, map_location=args.device)
    else:
        print(
            "Warning: no --checkpoint given; using random weights. "
            "The output will not be a meaningful reconstruction."
        )
        model = DeepCOD(
            compress_ratio=args.compress_ratio,
            num_centers=args.num_centers,
            spectral_norm=not args.no_spectral_norm,
        )
    model.to(args.device).eval()

    inputs = _iter_image_paths(args.input)
    if not inputs:
        raise FileNotFoundError(f"no images found under {args.input}")

    output_is_dir = args.input.is_dir() or args.output.suffix.lower() not in _IMAGE_SUFFIXES
    if output_is_dir:
        args.output.mkdir(parents=True, exist_ok=True)

    for input_path in inputs:
        if output_is_dir:
            output_path = args.output / f"{input_path.stem}.png"
        else:
            output_path = args.output

        if args.context:
            _, context_result = context_aware_roundtrip(
                input_path,
                model,
                output_path=output_path,
                tile_size=args.tile_size,
                channel_order=args.channel_order,
                quality_scaling=not args.no_quality_scaling,
            )
            print(
                f"{input_path} -> {output_path}: "
                f"{context_result.size_bytes} B "
                f"({context_result.compression_ratio:.2f}x, "
                f"{context_result.bpp:.3f} bpp, "
                f"{len(context_result.tiles)} context tiles)"
            )
        else:
            payload = model.compress(input_path, channel_order=args.channel_order)
            reconstructed = model.decompress(
                payload, channel_order=args.channel_order
            )
            save_image(output_path, reconstructed, channel_order=args.channel_order)
            print(
                f"{input_path} -> {output_path}: "
                f"{payload.size_bytes} B "
                f"({payload.compression_ratio:.2f}x, {payload.bpp:.3f} bpp)"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
