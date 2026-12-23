"""Map a normalized, top-left-origin selection to the original raster."""

import json
import math
from io import BytesIO

from preprocessing.image_io import load_rgb


def parse_region(value):
    if not isinstance(value, str) or len(value) > 256:
        raise ValueError("Invalid region")
    try:
        coords = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid region") from exc
    if (
        not isinstance(coords, list)
        or len(coords) != 4
        or not all(type(c) in (float, int) and 0 <= c <= 1 for c in coords)
    ):
        raise ValueError("Invalid region")
    x, y, right, bottom = coords
    if x >= right or y >= bottom:
        raise ValueError("Empty region")
    return coords


def crop(data, name, box):
    image = load_rgb(data, name, modality="Optical")
    w, h = image.size
    x, y, right, bottom = box
    pixels = (
        math.floor(x * w),
        math.floor(y * h),
        math.ceil(right * w),
        math.ceil(bottom * h),
    )
    region = image.crop(pixels)
    if min(region.size) < 8:
        raise ValueError("Select at least 8 pixels along each edge.")
    buf = BytesIO()
    region.save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), pixels
