"""Input checks shared by the UI and analysis controller."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image

SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
GEOTIFF_EXTENSIONS = {".tif", ".tiff"}
SINGLE_IMAGE_TASKS = {"vqa", "captioning", "grounding", "statistics", "green"}


@dataclass(frozen=True)
class Validation:
    ok: bool
    message: str
    warnings: tuple[str, ...] = ()


def _upload_name(file: object) -> str:
    return getattr(file, "name", None) or getattr(file, "filename", None) or "image"


def validate_inputs(
    files: Sequence[object],
    task: str,
    modalities: Sequence[str],
) -> Validation:
    count = len(files)
    if task in SINGLE_IMAGE_TASKS and count < 1:
        return Validation(False, "Upload at least one image to analyze.")
    if task in SINGLE_IMAGE_TASKS and count > 1:
        return Validation(False, "This tool uses one image. Remove one or select a comparison tool.")
    if task in {"change_detection", "difference"} and count != 2:
        return Validation(False, "Change detection requires 2 images from different dates.")
    if task in {"optical_sar","composite"} and count != 2:
        return Validation(False, "Optical-SAR fusion requires 1 Optical image and 1 SAR image.")
    if count < 1:
        return Validation(False, "Upload at least one image to analyze.")

    if len(modalities)<count or any(m.strip().lower() not in {"optical", "sar"} for m in modalities):
        return Validation(False, "Choose Optical or SAR for each input.")
    if task in {"vqa", "captioning", "grounding", "green"} and modalities[0].strip().lower() == "sar":
        return Validation(False, "This tool requires optical imagery. Try RGB statistics for SAR.")
    if task == "change_detection" and any(m.lower()=="sar" for m in modalities):
        return Validation(False, "Use two optical images for CLIP or choose pixel difference for SAR.")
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
            file.seek(0)
            if suffix in GEOTIFF_EXTENSIONS:
                try:
                    import rasterio
                except ImportError:
                    return Validation(
                        False,
                        "GeoTIFF support requires rasterio. Install project requirements first.",
                    )
                try:
                    payload = file.read()
                    with rasterio.MemoryFile(payload) as memory_file:
                        with memory_file.open() as dataset:
                            if dataset.driver != "GTiff":
                                return Validation(False, "Upload a GeoTIFF raster.")
                            sizes.append((dataset.width, dataset.height))
                            if dataset.crs:
                                georefs.append((dataset.crs, dataset.bounds))
                except Exception:
                    return Validation(
                        False,
                        f"{name} could not be opened as a valid GeoTIFF. "
                        "Check that the file is not corrupt.",
                    )
            else:
                try:
                    with Image.open(file) as image:
                        if image.format not in {"PNG", "JPEG"}:
                            return Validation(False, "Expected a PNG or JPEG image.")
                        image.verify()
                    file.seek(0)
                    with Image.open(file) as image:
                        sizes.append(image.size)
                except Exception:
                    return Validation(
                        False,
                        f"{name} could not be opened as a valid image. "
                        "Use an uncorrupted PNG or JPEG file.",
                    )
            width, height = sizes[-1]
            if width * height > 25_000_000:
                return Validation(False, "Use an image of at most 25 megapixels.")
            file.seek(0)
        except Exception:
            return Validation(False, f"Could not read {name}. The uploaded file is not readable.")

    if task in {"optical_sar","composite"}:
        selected = [str(modality).strip().lower() for modality in modalities[:2]]
        if len(selected) != 2 or "optical" not in selected or "sar" not in selected:
            return Validation(
                False,
                "Optical-SAR fusion requires 1 Optical image and 1 SAR image.",
            )

    if len(georefs) == 2 and georefs[0] != georefs[1]:
        warnings.append("GeoTIFF coordinates or bounds differ. Images were not reprojected or registered.")
    if len(sizes) >= 2 and sizes[0] != sizes[1]:
        warnings.append("Images had different dimensions; auto-resized to match.")

    return Validation(True, "Input checks passed.", tuple(warnings))
