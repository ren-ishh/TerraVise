"""Conservative translation estimates on equal-sized optical display grids.

Match A(x,y) to B(x+dx,y+dy). Every candidate is scored at the same
interior sample positions. Only the common rectangle contributes to change.
"""

import numpy as np
from PIL import Image


def _gray(rgb):
    # Use integer weights to match the browser exactly without a color library.
    rgb = np.asarray(rgb, dtype=np.uint32)
    return ((77 * rgb[:, :, 0] + 150 * rgb[:, :, 1] + 29 * rgb[:, :, 2]) >> 8).astype(
        np.float64
    )


def estimate(a, b):
    if a.size != b.size or min(a.size) < 64:
        return None
    w, h = a.size
    radius = min(24, min(w, h) // 16)
    # One extra ring detects maxima beyond the supported search window.
    pad = radius + 1
    axis = lambda n: np.arange(pad, n - pad, max(1, (n - 2 * pad) // 48))
    y, x = np.meshgrid(axis(h), axis(w), indexing="ij")
    y, x = y.ravel(), x.ravel()
    reference = _gray(a)[y, x]
    target = _gray(b)

    def correlation(u, v):
        u = u - u.mean()
        v = v - v.mean()
        uu = u @ u
        vv = v @ v
        if min(uu, vv) < 16 * len(u):
            return -1.0
        return float((u @ v) / np.sqrt(uu * vv))

    scores = {
        (dx, dy): correlation(reference, target[y + dy, x + dx])
        for dy in range(-pad, pad + 1)
        for dx in range(-pad, pad + 1)
    }
    dx, dy = max(scores, key=scores.get)
    peak = scores[dx, dy]
    if peak < 0.65 or max(abs(dx), abs(dy)) > radius:
        return None
    # Reject repeated patterns, broad peaks and marginal improvements.
    rival = max(v for (i, j), v in scores.items() if max(abs(i - dx), abs(j - dy)) > 1)
    if peak - rival < 0.025 or ((dx or dy) and peak - scores[0, 0] < 0.015):
        return None
    match = target[y + dy, x + dx]
    quadrants = (x >= w / 2).astype(int) + 2 * (y >= h / 2).astype(int)
    if (
        sum(
            correlation(reference[quadrants == q], match[quadrants == q]) >= 0.5
            for q in range(4)
        )
        < 3
    ):
        return None
    return {
        "dx": int(dx),
        "dy": int(dy),
        "grid": [w, h],
        "correlation": round(peak, 4),
        "radius": radius,
        "a": [max(0, -dx), max(0, -dy), w - max(0, dx), h - max(0, dy)],
        "b": [max(0, dx), max(0, dy), w - max(0, -dx), h - max(0, -dy)],
    }


def aligned_difference(a, b, metrics):
    shift = estimate(a, b)
    if not shift:
        return {
            "answer": "I couldn’t verify a single shift across these views. Check that both images show the same ground at the same scale. Repeating patterns, low contrast or large changes can make the offset ambiguous.",
            "confidence": None,
            "answer_status": "uncertain",
            "metrics": metrics,
            "confidence_definition": "No change percentage calculated. The preview shows the original first image.",
            "evidence_image": a,
        }
    reference = np.asarray(a.crop(shift["a"]), dtype=np.int16)

    def mask(box):
        return np.abs(reference - np.asarray(b.crop(box))).sum(axis=2) > 90

    before = mask(shift["a"])
    marked = mask(shift["b"])
    image = b.crop(shift["b"])
    matched = int(marked.sum())
    total = marked.size
    shift.update(
        {"overlap_pixels": total, "marked": matched, "raw_marked": int(before.sum())}
    )
    image = Image.composite(
        Image.new("RGB", image.size, (255, 126, 50)),
        image,
        Image.fromarray(marked.astype("uint8") * 175),
    )
    dx, dy = shift["dx"], shift["dy"]
    percent = f"{100 * matched / total:.2f}%"
    raw = f"{100 * before.mean():.2f}%"
    metrics.update(
        {
            "B offset (x, y)": f"{dx:+}, {dy:+} px",
            "Overlap": f"{100 * total / (a.width * a.height):.2f}%",
            "Before alignment": raw,
            "After alignment": percent,
            "Marked pixels": f"{matched:,} / {total:,}",
        }
    )
    motion = (
        f"Matching points in B are offset by {dx:+} pixels horizontally and {dy:+} vertically on the analysis grid."
        if dx or dy
        else "The best match was at the original position."
    )
    return {
        "alignment": shift,
        "metrics": metrics,
        "answer": f"{percent} of the overlapping pixels exceed the change threshold after alignment, compared with {raw} before. {motion} Orange marks remaining differences. Check shadows and seasonal variation before interpreting them as surface change.",
        "confidence": None,
        "confidence_definition": "Integer translation only. Positive offsets point right and down from A to B. Both rates use the same area of A and a mean absolute RGB difference above 30/255. Rotation, scale and terrain distortion are uncorrected.",
        "evidence_image": image,
    }
