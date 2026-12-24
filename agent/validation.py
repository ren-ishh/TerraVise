"""Input checks shared by the UI and analysis controller."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from preprocessing.image_io import (
    MAX_IMAGE_BANDS,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SAMPLES,
    check_image_dimensions,
)

SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
GEOTIFF_EXTENSIONS = {".tif", ".tiff"}
SINGLE_IMAGE_TASKS = {"manual_count", "scene", "vqa", "captioning", "grounding", "statistics", "green"}
PAIRED_IMAGE_TASKS = {"change_detection", "optical_sar", "difference", "aligned", "composite", "green_change"}
SUPPORTED_TASKS = SINGLE_IMAGE_TASKS | PAIRED_IMAGE_TASKS
SUPPORTED_MODALITIES = {"optical", "sar"}

# Re-exported for callers/tests that need the enforced limits.
__all__ = [
    "GEOTIFF_EXTENSIONS",
    "MAX_IMAGE_BANDS",
    "MAX_IMAGE_PIXELS",
    "MAX_IMAGE_SAMPLES",
    "PAIRED_IMAGE_TASKS",
    "SINGLE_IMAGE_TASKS",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_MODALITIES",
    "SUPPORTED_TASKS",
    "Validation",
    "validate_inputs",
]

_EXPECTED_PIL_FORMATS = {
    ".png": {"PNG"},
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
}

_TASK_LABELS = {
    "manual_count": "Count by hand",
    "scene": "Scene matches",
    "statistics": "Image statistics", "green": "Green cover",
    "vqa": "VQA",
    "captioning": "Captioning",
    "grounding": "Grounding",
    "change_detection": "Change detection",
    "optical_sar": "Optical-SAR fusion",
}


@dataclass(frozen=True)
class Validation:
    ok: bool
    message: str
    warnings: tuple[str, ...] = ()


def _upload_name(file: object) -> str:
    return getattr(file, "name", None) or getattr(file, "filename", None) or "image"


def _normalise_modalities(modalities: Sequence[str]) -> list[str]:
    return [str(modality).strip().lower() for modality in modalities]


def _validate_task_and_count(task: str, count: int) -> Validation | None:
    if task not in SUPPORTED_TASKS:
        return Validation(False, f"Unsupported analysis task: {task!r}.")
    if task in SINGLE_IMAGE_TASKS:
        if count < 1:
            return Validation(False, "Upload at least one image to analyze.")
        if count != 1:
            return Validation(
                False,
                f"{_TASK_LABELS[task]} requires exactly 1 image; received {count}.",
            )
    elif task in {"change_detection", "difference", "aligned", "green_change"} and count != 2:
        return Validation(False, "Change detection requires 2 images from different dates.")
    elif task in {"optical_sar", "composite"} and count != 2:
        return Validation(False, "Optical-SAR fusion requires 1 Optical image and 1 SAR image.")
    return None


def _validate_modalities(
    task: str,
    count: int,
    modalities: Sequence[str],
) -> Validation | None:
    selected = _normalise_modalities(modalities)
    # Modalities are optional metadata for non-fusion tasks (older callers
    # may omit them), but when supplied they must line up with the uploads
    # and use only the manual's Optical/SAR labels.
    if len(selected) != count:
        return Validation(
            False,
            "Modality labels must match the uploaded images in order.",
        )
    invalid = [modality for modality in selected if modality not in SUPPORTED_MODALITIES]
    if invalid:
        return Validation(
            False,
            "Image modality must be Optical or SAR.",
        )
    if task in {"optical_sar", "composite"}:
        if len(selected) != 2 or sorted(selected) != ["optical", "sar"]:
            return Validation(
                False,
                "Optical-SAR fusion requires 1 Optical image and 1 SAR image.",
            )
    if task in {"scene", "vqa", "captioning", "grounding", "green", "green_change", "aligned", "change_detection"} and "sar" in selected:
        return Validation(False, "This tool requires optical imagery. Choose RGB statistics or pixel difference for SAR.")
    return None


def _validate_geotiff(file: object, name: str) -> tuple[int, int] | Validation:
    try:
        import rasterio
    except ImportError:
        return Validation(
            False,
            "GeoTIFF support requires rasterio. Install project requirements first.",
        )
    try:
        payload = file.read()  # type: ignore[attr-defined]
        if not payload:
            raise ValueError("empty file")
        with rasterio.MemoryFile(payload) as memory_file:
            with memory_file.open() as dataset:
                # A PNG/JPEG renamed to .tif can be opened by GDAL through
                # another driver; only a real TIFF driver is a GeoTIFF here.
                if str(getattr(dataset, "driver", "")).lower() != "gtiff":
                    return Validation(
                        False,
                        f"{name} does not contain GeoTIFF data matching its "
                        "file extension. Upload a GeoTIFF, PNG, or JPEG image.",
                    )
                width, height, count = int(dataset.width), int(dataset.height), int(dataset.count)
                try:
                    check_image_dimensions(width, height, count)
                except ValueError as exc:
                    return Validation(False, f"{name} is too large: {exc}")
                dtypes = tuple(getattr(dataset, "dtypes", ()) or ())
                if len(dtypes) != count or any(not str(dtype) for dtype in dtypes):
                    return Validation(
                        False,
                        f"{name} could not be opened as a valid GeoTIFF. "
                        "Check that the file is not corrupt.",
                    )
                # Touch band metadata without decoding the full raster; the
                # dimension/sample limits above bound later decoding.
                indexes = tuple(getattr(dataset, "indexes", ()) or ())
                if indexes and indexes != tuple(range(1, count + 1)):
                    return Validation(
                        False,
                        f"{name} could not be opened as a valid GeoTIFF. "
                        "Check that the file is not corrupt.",
                    )
                return width, height, (dataset.crs, dataset.bounds) if dataset.crs else None
    except Exception:
        return Validation(
            False,
            f"{name} could not be opened as a valid GeoTIFF. "
            "Check that the file is not corrupt.",
        )


def _validate_standard_image(
    file: object,
    name: str,
    suffix: str,
) -> tuple[int, int] | Validation:
    try:
        with Image.open(file) as image:  # type: ignore[arg-type]
            detected_format = str(image.format or "").upper()
            expected_formats = _EXPECTED_PIL_FORMATS[suffix]
            if detected_format not in expected_formats:
                expected = " or ".join(sorted(expected_formats))
                return Validation(
                    False,
                    f"{name} contains {detected_format or 'unknown'} data, which does "
                    f"not match its file extension (expected {expected}).",
                )
            width, height = image.size
            bands = len(image.getbands()) or 1
            try:
                check_image_dimensions(width, height, bands)
            except ValueError as exc:
                return Validation(False, f"{name} is too large: {exc}")
            image.verify()
        file.seek(0)  # type: ignore[attr-defined]
        with Image.open(file) as image:  # type: ignore[arg-type]
            # Decode after the dimension check so truncated files are
            # rejected here rather than inside a model tool.
            image.load()
            if image.getexif().get(274) in {5,6,7,8}:
                return image.height, image.width
            return image.size
    except Exception:
        return Validation(
            False,
            f"{name} could not be opened as a valid image. "
            "Use an uncorrupted PNG or JPEG file.",
        )


def validate_inputs(
    files: Sequence[object],
    task: str,
    modalities: Sequence[str],
) -> Validation:
    count = len(files)
    task_error = _validate_task_and_count(task, count)
    if task_error is not None:
        return task_error
    modality_error = _validate_modalities(task, count, modalities)
    if modality_error is not None:
        return modality_error

    warnings: list[str] = []
    sizes: list[tuple[int, int]] = []
    georefs = []
    for file in files:
        name = _upload_name(file)
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            return Validation(
                False,
                f"Unsupported file type for {name}. Upload a GeoTIFF, PNG, or JPEG image.",
            )

        try:
            file.seek(0)  # type: ignore[attr-defined]
            if suffix in GEOTIFF_EXTENSIONS:
                result = _validate_geotiff(file, name)
            else:
                result = _validate_standard_image(file, name, suffix)
            if isinstance(result, Validation):
                return result
            if suffix in GEOTIFF_EXTENSIONS:
                w, h, georef = result
                sizes.append((w,h))
                if georef: georefs.append(georef)
            else:
                sizes.append(result)
            file.seek(0)  # type: ignore[attr-defined]
        except Exception:
            return Validation(False, f"Could not read {name}. The uploaded file is not readable.")

    if task == "aligned":
        if sizes[0] != sizes[1] or min(sizes[0]) < 64 or min(sizes[0])*1024 < 64*max(sizes[0]):
            return Validation(False, "Use two equal-sized optical images with at least 64 pixels per side on the analysis grid.")
        if len(georefs) == 2 and georefs[0] != georefs[1]:
            return Validation(False, "Reproject both GeoTIFFs to the same grid before checking small shifts.")
    if len(georefs) == 2 and georefs[0] != georefs[1]:
        warnings.append("GeoTIFF coordinates or bounds differ. Images were not reprojected or registered.")
    if len(sizes) >= 2 and sizes[0] != sizes[1]:
        warnings.append("Images had different dimensions; auto-resized to match.")

    return Validation(True, "Input checks passed.", tuple(warnings))
