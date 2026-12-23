"""Reproducible display-space measurements, independent of learned checkpoints."""

import numpy as np
from PIL import Image

from preprocessing.image_io import load_rgb

METHODS = {
    "composite": "Optical and radar false color",
    "statistics": "RGB & luminance statistics",
    "green": "Visible green excess",
    "green_change": "Visible green gain and loss",
    "difference": "Absolute RGB difference",
}


def green_mask(rgb):
    red, green, blue = rgb.transpose(2, 0, 1)
    return (2 * green - red - blue) > 30


def measure(task, files, modalities):
    def preview(index):
        file = files[index]
        image = load_rgb(file.getvalue(), file.name, modality=modalities[index])
        size = image.size
        image.thumbnail((1024, 1024))
        return image, size

    image, original = preview(0)
    pixels = np.asarray(image, dtype=np.float32)
    metrics = {
        "Source": f"{original[0]} × {original[1]}",
        "Analysis grid": f"{image.width} × {image.height}",
    }
    if task == "composite":
        second, _ = preview(1)
        optical, radar = (
            (image, second) if modalities[0].lower() == "optical" else (second, image)
        )
        brightness = optical.convert("L")
        intensity = radar.convert("L").resize(optical.size, Image.Resampling.BILINEAR)
        image = Image.merge("RGB", (intensity, brightness, brightness))
        metrics = {
            "Optical mean": f"{np.mean(brightness):.1f} / 255",
            "Radar mean": f"{np.mean(intensity):.1f} / 255",
            "Analysis grid": f"{image.width} × {image.height}",
        }
        answer = "Red shows stronger radar display values. Cyan shows brighter optical detail. Gray indicates similar intensity."
        definition = (
            "False-color composite of aligned previews. Radar fills red, optical luminance fills green and blue. "
            "The channels have different scales. This view does not classify land cover."
        )
    elif task == "green_change":
        after, _ = preview(1)
        image = after.resize(image.size, Image.Resampling.BILINEAR)
        a = green_mask(pixels)
        b = green_mask(np.asarray(image, dtype=np.float32))
        gained, lost = b & ~a, a & ~b
        metrics.update(
            {
                "Green in A": f"{100 * a.mean():.2f}%",
                "Green in B": f"{100 * b.mean():.2f}%",
                "Gained": f"{100 * gained.mean():.2f}%",
                "Lost": f"{100 * lost.mean():.2f}%",
            }
        )
        answer = (
            f"Visible green went from {100 * a.mean():.2f}% in A to {100 * b.mean():.2f}% in B. "
            f"The net change was {100 * (b.mean() - a.mean()):+.2f} percentage points."
        )
        for mask, color in ((gained, (63, 255, 166)), (lost, (241, 108, 149))):
            image = Image.composite(
                Image.new("RGB", image.size, color),
                image,
                Image.fromarray(mask.astype("uint8") * 175),
            )
        definition = (
            "Mint marks new green pixels and pink marks losses on B. Both use 2G − R − B > 30. "
            "This measures display color only. Check registration, lighting and season before interpreting a change."
        )
    elif task == "statistics":
        light = np.asarray(image.convert("L"))
        mean = float(light.mean())
        contrast = float(light.std())
        answer = f"Average brightness is {mean:.1f} on a 0–255 scale. The standard deviation is {contrast:.1f}."
        metrics.update(
            {
                "Mean RGB": " / ".join(f"{v:.1f}" for v in pixels.mean(axis=(0, 1))),
                "Darkest": int(light.min()),
                "Brightest": int(light.max()),
            }
        )
        definition = "Computed on the RGB preview. Brightness uses Pillow luminance weights. No reflectance calibration."
    else:
        if task == "green":
            mask = green_mask(pixels)
            label = "show excess green"
            color = (63, 255, 166)
            definition = (
                "Mint marks pixels with 2G − R − B > 30 in the 8-bit RGB preview. "
                "Color alone cannot establish vegetation health or NDVI."
            )
        else:
            after, _ = preview(1)
            image = after.resize(image.size, Image.Resampling.BILINEAR)
            delta = np.abs(pixels - np.asarray(image)).mean(axis=2)
            mask = delta > 30
            metrics["Mean difference"] = f"{delta.mean():.1f} / 255"
            label = "exceed the change threshold"
            color = (255, 126, 50)
            definition = (
                "Orange marks mean absolute RGB differences above 30/255 on the second image. "
                "Images are resized, not registered. Lighting, alignment and display stretches can affect results."
            )
        answer = f"{100 * mask.mean():.2f}% of preview pixels {label}."
        metrics["Marked pixels"] = f"{mask.sum():,} / {mask.size:,}"
        overlay = Image.new("RGB", image.size, color)
        image = Image.composite(
            overlay, image, Image.fromarray(mask.astype("uint8") * 175)
        )
    return {
        "answer": answer,
        "metrics": metrics,
        "confidence": None,
        "confidence_definition": definition,
        "evidence_image": image,
    }
