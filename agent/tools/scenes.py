"""Rank land-use candidates and locate specific changes on an image-space grid."""

from __future__ import annotations

import re

import numpy as np
from PIL import ImageDraw

from agent.tools import landuse, remote
from preprocessing.image_io import load_rgb

POSITIONS = (
    "top left",
    "top center",
    "top right",
    "middle left",
    "center",
    "middle right",
    "bottom left",
    "bottom center",
    "bottom right",
)
TARGETS = {
    "buildings": r"buildings?|houses?|rooftops?|construction",
    "forest": r"forests?|trees?|deforestation|woodland",
    "water": r"water|flooding|floodwater|rivers?|lakes?",
    "roads": r"roads?|highways?",
    "farmland": r"crops?|fields?|farmland",
    "snow": r"snow|ice",
    "ships": r"boats?|ships?",
    "vehicles": r"cars?|vehicles?",
    "vegetation": r"vegetation|grass",
}


def scene_subject(query):
    """Only whole-scene questions qualify. Preserve spatial and presence qualifiers."""
    match = re.fullmatch(
        r"is (?:this|the) (?:(?:image|scene|area|view) )?(?:mostly |mainly )?(?:an? )?([a-z ]+?)[?.!]*",
        query.lower().strip(),
    )
    if not match:
        return None
    label = match[1]
    return label if label in remote.LABELS else None


def is_overview(query, route):
    if route.task == "captioning" and route.method in {
        "keyword-fallback",
        "sentence-transformers/all-MiniLM-L6-v2",
    }:
        return bool(
            re.fullmatch(
                r"(?:give (?:me )?(?:a |an )?(?:detailed )?overview|describe|summari[sz]e)(?: of)? (?:this|the) (?:satellite |aerial )?(?:image|scene|photo|landscape)[.!?]*",
                query,
                re.IGNORECASE,
            )
        )
    return route.task == "vqa" and bool(
        re.fullmatch(
            r"what (?:type of )?land cover (?:dominates (?:this|the) (?:scene|image|area|place)|is visible)[.!?]*",
            query,
            re.IGNORECASE,
        )
    )


def change_target(query):
    """Do not silently reduce a compound or spatial question to a single noun."""
    query = re.sub(r"\bbefore and after\b", "over time", query, flags=re.IGNORECASE)
    if re.search(
        r"\b(?:near|beside|without|except|behind|between the roads|next to|left|right|not|south|north|east|west|top|bottom|and|or|instead|by the)\b",
        query,
        re.IGNORECASE,
    ):
        return None
    found = [
        label
        for label, pattern in TARGETS.items()
        if re.search(rf"\b(?:{pattern})\b", query, re.IGNORECASE)
    ]
    return found[0] if len(found) == 1 else None


def tiles(image, n):
    # Equal grid cores with a small shared margin so roads crossing a seam keep context.
    w, h = image.size
    boxes = []
    patches = []
    for y in range(n):
        for x in range(n):
            box = tuple(
                round(v)
                for v in (x * w / n, y * h / n, (x + 1) * w / n, (y + 1) * h / n)
            )
            boxes.append(box)
            a, b, c, d = box
            patches.append(
                image.crop(
                    (
                        max(0, a - w // (6 * n)),
                        max(0, b - h // (6 * n)),
                        min(w, c + w // (6 * n)),
                        min(h, d + h // (6 * n)),
                    )
                )
            )
    return boxes, patches


def ranks(scores):
    return [
        {"label": remote.LABELS[i], "score": round(float(scores[i]), 4)}
        for i in np.argsort(-scores)[:3]
    ]


def scene_report(image, *, download=False, subject=None):
    image.thumbnail((1280, 1280))
    if min(image.size) < 32 or np.asarray(image.convert("L")).std() < 1:
        return {
            "answer": "There is too little detail to distinguish scene types. Try a larger or higher-contrast view.",
            "answer_status": "uncertain",
            "confidence": None,
            "confidence_definition": "No classification attempted.",
            "evidence_image": image,
            "inference_skipped": True,
        }
    detailed = min(image.size) >= 144
    boxes, patches = tiles(image, 3) if detailed else ([], [])
    model = remote.MODEL
    scores = None
    fallback = False
    if download or landuse.cached():
        try:
            scores = landuse.scores([image, *patches])
            model = landuse.MODEL
        except (ImportError, OSError, ValueError, RuntimeError):
            if not remote.cached():
                raise
            fallback = True
    if scores is None:
        scores = remote.vectors([image, *patches]) @ remote.vocabulary().T
    choices = ranks(scores[0])
    label = choices[0]["label"]
    first, second = np.sort(scores[0])[-2:][::-1]
    gap = float(first - second)
    weak = gap < 0.01
    answer = (
        f"The closest scene matches are {label} and {choices[1]['label']}. The scores are close."
        if weak
        else f"The closest scene match is {label}. The next two matches are {choices[1]['label']} and {choices[2]['label']}."
    )
    if subject:
        order = np.argsort(-scores[0]).tolist()
        rank = order.index(remote.LABELS.index(subject)) + 1
        answer = (
            f"For the whole image, {subject} ranked {rank} out of {len(order)}. "
            + answer
            + " A scene ranking cannot confirm or rule out a smaller feature."
        )
    evidence = image.copy()
    regions = []
    if detailed:
        draw = ImageDraw.Draw(evidence)
        for name, box, row in zip(POSITIONS, boxes, scores[1:]):
            local = ranks(row)
            regions.append(
                {
                    "position": name,
                    "box_xyxy": box,
                    "label": local[0]["label"],
                    "score": local[0]["score"],
                }
            )
            draw.rectangle(
                box, outline=(200, 235, 255), width=max(1, image.width // 600)
            )
        matches = [r for r in regions if r["label"] == label]
        if matches:
            best = max(matches, key=lambda v: v["score"])
            draw.rectangle(
                best["box_xyxy"],
                outline=(255, 175, 38),
                width=max(3, image.width // 130),
            )
            answer += f" The same label ranked first in {len(matches)} of 9 local views, most strongly at the {best['position']}."
        else:
            answer += " No local view independently ranked the same label first. Inspect the alternatives."
            weak = True
    if detailed:
        if matches:
            answer += " The yellow outline marks the strongest local match."
    else:
        answer += " This view is too small for nine useful local comparisons."
    if model == landuse.MODEL and image.width != image.height:
        answer += " Each prediction uses a center crop. Check the edges separately with Focus area."
    return {
        "answer": answer,
        "evidence_image": evidence,
        "scene_model": model,
        "scene_fallback": fallback,
        "rankings": choices,
        "regions": regions,
        "answer_status": "uncertain" if weak else "candidate",
        "confidence": None,
        "confidence_definition": "Cosine similarity to 45 aerial scene categories. All images have a closest match, even outside these categories. Tile counts are not area estimates.",
        "metrics": {
            "Top-two gap": f"{gap:.4f}",
            "Scene categories": len(remote.LABELS),
        },
    }


def targeted_change(files, target):

    images = [load_rgb(f.getvalue(), f.name) for f in files]
    for image in images:
        image.thumbnail((1280, 1280))
    if min(*images[0].size, *images[1].size) < 32:
        raise ValueError("Images too small")
    boxes, after = tiles(images[1], 4)
    _, before = tiles(images[0], 4)
    scores = remote.vectors(before + after) @ remote.text_vectors((target,))[0]
    a, b = scores.reshape(2, 16)
    delta = b - a
    i = int(np.argmax(abs(delta)))
    peak = float(delta[i])
    # Guard against highlighting arbitrary ties or tiny numerical fluctuations.
    distinct = abs(peak) >= 0.01 and float(np.ptp(delta)) >= 0.005
    overlay = images[1].copy()
    if distinct:
        draw = ImageDraw.Draw(overlay, "RGBA")
        for value, box in zip(delta, boxes):
            if abs(value) < 0.01:
                continue
            color = (254, 163, 48) if value > 0 else (40, 191, 255)
            draw.rectangle(box, fill=(*color, round(130 * abs(value / peak))))
        draw.rectangle(boxes[i], outline="white", width=max(2, overlay.width // 160))
        direction = "rose" if peak > 0 else "fell"
        answer = (
            f"The largest shift in visual similarity to {target} is in row {i // 4 + 1}, column {i % 4 + 1} "
            f"from the top left. Similarity {direction} from {a[i]:.3f} to {b[i]:.3f} there."
        )
    else:
        answer = f"No distinct local shift in visual similarity to {target} stands out on this grid."
    return {
        "answer": answer,
        "evidence_image": overlay,
        "confidence": None,
        "answer_status": "candidate" if distinct else "uncertain",
        "confidence_definition": (
            "Orange indicates higher similarity in B, blue lower. The map suppresses shifts under 0.01 and nearly uniform shifts. "
            "This comparison cannot confirm physical change. Alignment, season and lighting matter."
        ),
        "metrics": {
            "Target": target,
            "Grid": "4 × 4",
            "Mean shift": f"{delta.mean():+.3f}",
        },
        "grid_scores": delta.reshape(4, 4).tolist(),
        "target": target,
        "before_scores": a.reshape(4, 4).tolist(),
        "after_scores": b.reshape(4, 4).tolist(),
    }
