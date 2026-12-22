"""Reproducible display-space measurements, independent of learned checkpoints."""

import numpy as np
from PIL import Image

from preprocessing.image_io import load_rgb

METHODS = {
    "composite": "Optical and radar false color",
    "statistics": "RGB & luminance statistics",
    "green": "Visible green excess",
    "difference": "Absolute RGB difference",
}


def measure(task, files, modalities):
    def preview(index):
        file = files[index]
        image = load_rgb(file.getvalue(), file.name, modality=modalities[index])
        size = image.size
        image.thumbnail((1024, 1024))
        return image, size

    image, original = preview(0)
    pixels = np.asarray(image, dtype=np.float32)
    metrics = {"Source": f"{original[0]} × {original[1]}", "Analysis grid": f"{image.width} × {image.height}"}
    if task == "composite":
        second, _ = preview(1)
        optical, radar = (image, second) if modalities[0].lower() == "optical" else (second, image)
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
    elif task == "statistics":
        light = np.asarray(image.convert("L"))
        mean = float(light.mean())
        contrast = float(light.std())
        answer = (
            f"Average brightness is {mean:.1f} on a 0–255 scale. The standard deviation is {contrast:.1f}."
        )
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
            red, green, blue = pixels.transpose(2, 0, 1)
            mask = (2 * green - red - blue) > 30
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
        image = Image.composite(overlay, image, Image.fromarray(mask.astype("uint8") * 175))
    return {
        "answer": answer,
        "metrics": metrics,
        "confidence": None,
        "confidence_definition": definition,
        "evidence_image": image,
    }
