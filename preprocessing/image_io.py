"""Load satellite GeoTIFF, SAR, and standard images into CLIP-ready RGB previews."""

from __future__ import annotations

import re
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

TIFF_SUFFIXES = {".tif", ".tiff"}
TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
CLIP_IMAGE_SIZE = (224, 224)
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
# Defence-in-depth limits shared with upload validation. They bound decoded
# memory before any band/pixel data is materialised, while remaining far
# above the tile sizes used by the manual's datasets and demo pairs.
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_BANDS = 16
MAX_IMAGE_SAMPLES = 128_000_000  # width * height * bands


def check_image_dimensions(width: int, height: int, bands: int = 1) -> None:
    """Raise ValueError when decoded image dimensions exceed safe limits."""
    width, height, bands = int(width), int(height), int(bands)
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}.")
    if bands <= 0 or bands > MAX_IMAGE_BANDS:
        raise ValueError(f"Image has {bands} bands; the limit is {MAX_IMAGE_BANDS}.")
    pixels = width * height
    if pixels > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image has {pixels} pixels; the limit is {MAX_IMAGE_PIXELS}."
        )
    if pixels * bands > MAX_IMAGE_SAMPLES:
        raise ValueError(
            f"Image has {pixels * bands} band samples; "
            f"the limit is {MAX_IMAGE_SAMPLES}."
        )
_SAR_TAG_PATTERN = re.compile(r"\b(risat|sentinel-?1|sar|sigma0|gamma0|beta0|vv|vh|hh|hv)\b", re.IGNORECASE)

ImageSource = bytes | bytearray | memoryview | str | Path


def _is_tiff(filename: str, raw: bytes | None = None) -> bool:
    """Return True if the filename or magic header indicates a TIFF/GeoTIFF."""
    if Path(filename).suffix.lower() in TIFF_SUFFIXES:
        return True
    if raw is not None and len(raw) >= 4:
        return raw[:4] in TIFF_MAGIC
    return False


def _dataset_looks_like_sar(dataset: Any) -> bool:
    """Inspect GeoTIFF tags and band descriptions for SAR sensor hints."""
    parts: list[str] = []
    try:
        tags = dataset.tags()
        parts.extend(f"{k} {v}" for k, v in tags.items())
    except Exception:
        pass
    try:
        descriptions = getattr(dataset, "descriptions", None) or ()
        parts.extend(str(d) for d in descriptions if d)
    except Exception:
        pass
    return bool(parts and _SAR_TAG_PATTERN.search(" ".join(parts)))


def _extract_band_values(band: np.ma.MaskedArray) -> tuple[np.ndarray, np.dtype]:
    """Convert a masked rasterio band (including complex SAR) to float32 with NaN masks."""
    raw = np.asarray(band.data)
    source_dtype = raw.dtype
    values = np.abs(raw).astype(np.float32) if np.iscomplexobj(raw) else raw.astype(np.float32)
    mask = np.ma.getmaskarray(band)
    if mask is not np.ma.nomask and mask.shape == values.shape:
        values = np.where(mask, np.nan, values)
    return values, source_dtype


def _scale_band(band: np.ndarray, percentiles: tuple[float, float] = (2.0, 98.0)) -> np.ndarray:
    """Percentile-stretch a band to uint8 [0, 255] with safe fallback for sparse/constant tiles."""
    values = np.asarray(band, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)
    valid = values[finite]
    low, high = np.percentile(valid, percentiles)
    if high <= low:
        low, high = float(valid.min()), float(valid.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = np.clip((values - low) * (255.0 / (high - low)), 0.0, 255.0)
    return np.where(finite, scaled, 0.0).astype(np.uint8)


def normalize_sar_band(
    band: np.ndarray,
    *,
    source_dtype: np.dtype | None = None,
    percentiles: tuple[float, float] = (2.0, 98.0),
) -> np.ndarray:
    """Normalize a single-channel SAR band (linear, complex amplitude, or dB) to uint8 [0, 255]."""
    raw = np.asarray(band)
    dtype = source_dtype or raw.dtype
    values = np.abs(raw).astype(np.float32) if np.iscomplexobj(raw) else raw.astype(np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)

    valid = values[finite]
    # Negative values indicate already log-transformed dB backscatter; uint8 is already quantized.
    if float(valid.min()) < 0.0 or (np.issubdtype(dtype, np.uint8) and float(valid.max()) <= 255.0):
        return _scale_band(values, percentiles)

    positive = valid[valid > 0.0]
    if positive.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)

    eps = max(float(np.percentile(positive, 1)) * 0.1, 1e-6)
    log_band = np.where(finite, np.log10(np.maximum(values, eps)), np.nan)
    return _scale_band(log_band, percentiles)


def _select_band_indexes(
    dataset: Any,
    is_sar: bool,
    band_indices: Sequence[int] | None,
) -> list[int]:
    """Choose 1-based band indices for RGB preview or SAR replication."""
    count = int(dataset.count)
    if count == 0:
        raise ValueError("GeoTIFF has no raster bands.")

    if band_indices is not None:
        indexes = [int(idx) for idx in band_indices]
        if not indexes or any(idx < 1 or idx > count for idx in indexes):
            raise ValueError(f"Requested band indices {indexes} out of range for {count}-band GeoTIFF.")
        return indexes

    if is_sar:
        return [1] if count == 1 else ([1, 2] if count == 2 else [1, 2, 3])

    if count == 1:
        return [1]
    if count == 2:
        return [1, 2]

    try:
        from rasterio.enums import ColorInterp

        interp = tuple(dataset.colorinterp)
        if {ColorInterp.red, ColorInterp.green, ColorInterp.blue}.issubset(interp):
            return [
                interp.index(ColorInterp.red) + 1,
                interp.index(ColorInterp.green) + 1,
                interp.index(ColorInterp.blue) + 1,
            ]
    except Exception:
        pass
    return [1, 2, 3]


def _channels_to_rgb_image(channels: list[np.ndarray]) -> Image.Image:
    """Stack 1, 2, or 3+ uint8 channels into a 3-channel RGB PIL Image."""
    if len(channels) == 1:
        rgb_channels = [channels[0], channels[0], channels[0]]
    elif len(channels) == 2:
        mid = ((channels[0].astype(np.uint16) + channels[1].astype(np.uint16)) // 2).astype(np.uint8)
        rgb_channels = [channels[0], channels[1], mid]
    else:
        rgb_channels = channels[:3]
    return Image.fromarray(np.stack(rgb_channels, axis=-1), mode="RGB")


def _read_geotiff_dataset(
    dataset: Any,
    *,
    modality: str | None = None,
    band_indices: Sequence[int] | None = None,
) -> Image.Image:
    """Read an open rasterio GeoTIFF dataset into a 3-channel RGB PIL Image."""
    if dataset.count == 0:
        raise ValueError("GeoTIFF has no raster bands.")
    check_image_dimensions(dataset.width, dataset.height, dataset.count)

    is_sar = (modality.strip().lower() == "sar") if modality else _dataset_looks_like_sar(dataset)

    if not is_sar and band_indices is None and dataset.count == 1:
        try:
            from rasterio.enums import ColorInterp

            if dataset.colorinterp[0] == ColorInterp.palette:
                cmap = dataset.colormap(1)
                if cmap:
                    band = dataset.read(1)
                    lookup = np.zeros((max(cmap.keys()) + 1, 3), dtype=np.uint8)
                    for key, rgba in cmap.items():
                        if key >= 0:
                            lookup[key] = rgba[:3]
                    clipped = np.clip(band.astype(np.int64), 0, lookup.shape[0] - 1)
                    return Image.fromarray(lookup[clipped], mode="RGB")
        except Exception:
            pass

    indexes = _select_band_indexes(dataset, is_sar=is_sar, band_indices=band_indices)
    bands = dataset.read(indexes, masked=True)
    channels: list[np.ndarray] = []
    for index in range(bands.shape[0]):
        values, src_dtype = _extract_band_values(bands[index])
        if is_sar or np.iscomplexobj(bands[index].data):
            channels.append(normalize_sar_band(values, source_dtype=src_dtype))
        else:
            channels.append(_scale_band(values))
    return _channels_to_rgb_image(channels)


def _pil_to_rgb(image: Image.Image, *, is_sar: bool = False) -> Image.Image:
    """Convert a standard PIL image (including 16-bit/float/grayscale SAR) to 3-channel RGB."""
    check_image_dimensions(image.width, image.height, len(image.getbands()) or 1)
    # Match the display orientation used in the browser and by Focus area.
    if image.getexif().get(274, 1) != 1:
        image = ImageOps.exif_transpose(image)
    if image.mode in {"I", "I;16", "I;16B", "I;16L", "F"} or (is_sar and image.mode == "L"):
        arr = np.asarray(image)
        if arr.ndim == 2:
            ch = normalize_sar_band(arr) if is_sar else _scale_band(arr)
            return _channels_to_rgb_image([ch])
        channels = [
            normalize_sar_band(arr[..., i]) if is_sar else _scale_band(arr[..., i])
            for i in range(min(arr.shape[-1], 3))
        ]
        return _channels_to_rgb_image(channels)

    rgb = image.convert("RGB").copy()
    if is_sar:
        arr = np.asarray(rgb)
        gray = arr.mean(axis=-1)
        ch = normalize_sar_band(gray, source_dtype=arr.dtype)
        return _channels_to_rgb_image([ch])
    return rgb


def load_rgb(
    data: ImageSource,
    filename: str | None = None,
    *,
    modality: str | None = None,
    band_indices: Sequence[int] | None = None,
) -> Image.Image:
    """Return a 3-channel RGB preview from bytes or a file path.

    Reads `.tif` / `.tiff` GeoTIFFs via `rasterio` (supporting ISRO Cartosat-2S
    optical and RISAT SAR imagery, single-band replication to 3 channels, and
    percentile/log normalization). Standard PNG/JPEG inputs are loaded via Pillow.

    This produces a 3-channel preview suitable for display and CLIP encoders, not
    radiometrically calibrated surface reflectance.
    """
    is_sar = bool(modality and modality.strip().lower() == "sar")

    if isinstance(data, (str, Path)):
        path = Path(data)
        resolved_name = filename or path.name
        if _is_tiff(resolved_name):
            import rasterio

            with rasterio.open(path) as dataset:
                return _read_geotiff_dataset(dataset, modality=modality, band_indices=band_indices)
        with Image.open(path) as image:
            return _pil_to_rgb(image, is_sar=is_sar)

    raw = bytes(data)
    resolved_name = filename or ""
    if _is_tiff(resolved_name, raw=raw):
        from rasterio.io import MemoryFile

        with MemoryFile(raw) as memory_file:
            with memory_file.open() as dataset:
                return _read_geotiff_dataset(dataset, modality=modality, band_indices=band_indices)
    with Image.open(BytesIO(raw)) as image:
        return _pil_to_rgb(image, is_sar=is_sar)


def load_sar_rgb(
    data: ImageSource,
    filename: str | None = None,
    *,
    band_indices: Sequence[int] | None = None,
) -> Image.Image:
    """Load single- or dual-channel SAR imagery normalized and replicated to 3 RGB channels."""
    return load_rgb(data, filename, modality="sar", band_indices=band_indices)


def resize_pair(
    image_a: Image.Image,
    image_b: Image.Image,
    size: tuple[int, int] | None = CLIP_IMAGE_SIZE,
) -> tuple[Image.Image, Image.Image]:
    """Resize paired images to identical spatial dimensions (default 224x224).

    When `size` is None, images with matching dimensions are kept as-is, and
    mismatched pairs are resized to their common minimum `(width, height)`.
    """
    rgb_a = image_a.convert("RGB")
    rgb_b = image_b.convert("RGB")
    if size is None:
        if rgb_a.size == rgb_b.size:
            return rgb_a, rgb_b
        target_size = (max(1, min(rgb_a.width, rgb_b.width)), max(1, min(rgb_a.height, rgb_b.height)))
    else:
        width, height = int(size[0]), int(size[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"Target size must be positive, got {size}.")
        target_size = (width, height)

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    out_a = rgb_a if rgb_a.size == target_size else rgb_a.resize(target_size, resampling)
    out_b = rgb_b if rgb_b.size == target_size else rgb_b.resize(target_size, resampling)
    return out_a, out_b


def load_pair(
    source_a: ImageSource,
    source_b: ImageSource,
    filename_a: str | None = None,
    filename_b: str | None = None,
    *,
    modality_a: str | None = None,
    modality_b: str | None = None,
    size: tuple[int, int] | None = CLIP_IMAGE_SIZE,
) -> tuple[Image.Image, Image.Image]:
    """Load two images (GeoTIFF/SAR/optical/standard) and auto-resize to identical dimensions."""
    image_a = load_rgb(source_a, filename_a, modality=modality_a)
    image_b = load_rgb(source_b, filename_b, modality=modality_b)
    return resize_pair(image_a, image_b, size=size)


def to_clip_array(image: Image.Image, size: tuple[int, int] = CLIP_IMAGE_SIZE) -> np.ndarray:
    """Convert an image into a CLIP-normalized float32 CHW array of shape (3, H, W)."""
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Target size must be positive, got {size}.")
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    rgb = image.convert("RGB")
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), resampling)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    normalized = (arr - CLIP_MEAN) / CLIP_STD
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32)
