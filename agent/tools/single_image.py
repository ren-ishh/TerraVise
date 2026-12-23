"""BLIP visual question answering/captioning and CLIP patch grounding."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from agent.tools.model_cache import load_blip_models, load_clip_model
from preprocessing.image_io import ImageSource, load_rgb

VQA_CONFIDENCE_DEFINITION = "Mean softmax probability across generated BLIP-VQA answer tokens."
CAPTION_CONFIDENCE_DEFINITION = (
    "Mean softmax probability across generated BLIP-image-captioning tokens; "
    "reflects token-level generation likelihood, not semantic caption accuracy."
)
GROUNDING_CONFIDENCE_DEFINITION = (
    "Maximum CLIP image-text cosine similarity across image grid patches (zero-shot patch grounding)."
)
_TIFF_SUFFIXES = {".tif", ".tiff"}


def _encode_png_data_url(image: Image.Image) -> str:
    """Encode an RGB PIL image as a base64 PNG data URL."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _load_image_and_evidence(
    source: ImageSource | Image.Image,
    filename: str | None = None,
) -> tuple[Image.Image, str]:
    """Load an RGB PIL image and return (image, path-or-base64-PNG evidence string)."""
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
        return image, _encode_png_data_url(image)

    image = load_rgb(source, filename)
    if isinstance(source, (str, Path)) and Path(source).suffix.lower() not in _TIFF_SUFFIXES:
        return image, str(source)
    return image, _encode_png_data_url(image)


def _generate_with_token_confidence(
    processor: Any,
    model: Any,
    encoded: Any,
    *,
    max_new_tokens: int,
) -> tuple[str, float]:
    """Run deterministic BLIP generation and return (decoded text, mean token softmax probability)."""
    import torch

    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    text = processor.decode(generated.sequences[0], skip_special_tokens=True).strip()
    confidence = 0.0
    if generated.scores:
        token_ids = generated.sequences[0, -len(generated.scores):]
        token_probabilities = [
            score[0].float().softmax(dim=-1)[int(token_id)].item()
            for score, token_id in zip(generated.scores, token_ids)
        ]
        if token_probabilities:
            confidence = float(np.clip(np.mean(token_probabilities), 0.0, 1.0))
    return text, confidence


def _execute_vqa(image: Image.Image, question: str) -> tuple[str, float]:
    """Run BLIP-VQA inference and return (answer, mean token softmax probability)."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must be a non-empty string.")

    processor, model, _ = load_blip_models()
    device = next(model.parameters()).device
    encoded = processor(image, cleaned_question, return_tensors="pt").to(device)
    return _generate_with_token_confidence(processor, model, encoded, max_new_tokens=40)


def run_vqa(
    image_or_data: ImageSource | Image.Image,
    question_or_filename: str,
    question: str | None = None,
) -> dict[str, Any]:
    """Answer a question on a single optical image using Salesforce/blip-vqa-base."""
    if question is not None:
        source: ImageSource | Image.Image = image_or_data
        filename: str | None = question_or_filename
        resolved_question = question
    else:
        source = image_or_data
        filename = None
        resolved_question = question_or_filename

    image, evidence_image = _load_image_and_evidence(source, filename)
    answer, confidence = _execute_vqa(image, resolved_question)
    return {
        "answer": answer,
        "evidence_image": evidence_image,
        "confidence": confidence,
        "confidence_definition": VQA_CONFIDENCE_DEFINITION,
        "status": "completed",
    }


def answer_question(data: bytes, filename: str, question: str) -> dict[str, Any]:
    """Backend-compatible VQA wrapper returning a PIL image for API PNG serialization."""
    image = load_rgb(data, filename)
    answer, confidence = _execute_vqa(image, question)
    result = {
        "answer": answer,
        "confidence": confidence,
        "confidence_definition": VQA_CONFIDENCE_DEFINITION,
        "evidence_image": image,
        "status": "completed",
    }
    if question == "What is visible in this image?" and min(image.size)>=64:
        from agent.tools import landuse, remote, scenes
        if landuse.cached() or remote.cached():
            try:
                context = scenes.scene_report(image.copy())
            except (ImportError, OSError, RuntimeError, ValueError):
                result["context_unavailable"] = True
                return result
            if context.get("rankings"):
                result["scene_context"] = context["answer"]
                result["scene_model"] = context["scene_model"]
                result["answer_status"] = context["answer_status"]
                result["confidence_definition"] += " " + context["confidence_definition"]
                result["rankings"] = context["rankings"]
                result["regions"] = context["regions"]
                result["evidence_image"] = context["evidence_image"]
    return result


def run_captioning(
    image_or_data: ImageSource | Image.Image,
    filename: str | None = None,
) -> dict[str, Any]:
    """Generate a scene caption using Salesforce/blip-image-captioning-base with token confidence."""
    image, evidence_image = _load_image_and_evidence(image_or_data, filename)
    processor, _, model = load_blip_models()
    device = next(model.parameters()).device
    encoded = processor(image, return_tensors="pt").to(device)
    caption, confidence = _generate_with_token_confidence(processor, model, encoded, max_new_tokens=50)
    return {
        "answer": caption,
        "evidence_image": evidence_image,
        "confidence": confidence,
        "confidence_definition": CAPTION_CONFIDENCE_DEFINITION,
        "status": "completed",
    }


def caption_image(data: bytes, filename: str) -> dict[str, Any]:
    """Backend-compatible captioning wrapper with token likelihood confidence."""
    image = load_rgb(data, filename)
    processor, _, model = load_blip_models()
    encoded = processor(image, return_tensors="pt").to(next(model.parameters()).device)
    caption, confidence = _generate_with_token_confidence(
        processor,
        model,
        encoded,
        max_new_tokens=50,
    )
    return {
        "answer": caption,
        "confidence": confidence,
        "confidence_definition": CAPTION_CONFIDENCE_DEFINITION,
        "evidence_image": image,
        "status": "completed",
    }


MAX_GROUNDING_GRID_SIZE = 32


def _grid_dimensions(image: Image.Image, grid_size: int) -> tuple[int, int]:
    """Return (rows, cols) that never create empty patches on tiny images."""
    if not isinstance(grid_size, int) or isinstance(grid_size, bool):
        raise ValueError(f"grid_size must be an integer, got {grid_size!r}.")
    if grid_size < 1 or grid_size > MAX_GROUNDING_GRID_SIZE:
        raise ValueError(
            f"grid_size must be between 1 and {MAX_GROUNDING_GRID_SIZE}, got {grid_size}."
        )
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("Image dimensions must be positive.")
    return min(grid_size, height), min(grid_size, width)


def _build_grid_patches(
    image: Image.Image,
    grid_size: int,
) -> tuple[list[Image.Image], list[tuple[int, int, int, int]]]:
    """Split an RGB image into a grid of non-empty crops and xyxy boxes.

    The requested grid is capped independently per axis by the image size,
    so a 3x2 image with ``grid_size=8`` yields a 2-row x 3-column grid
    instead of empty/degenerate patches.
    """
    rows, cols = _grid_dimensions(image, grid_size)
    width, height = image.size
    patches: list[Image.Image] = []
    boxes: list[tuple[int, int, int, int]] = []
    for row in range(rows):
        y1 = round(row * height / rows)
        y2 = round((row + 1) * height / rows)
        for col in range(cols):
            x1 = round(col * width / cols)
            x2 = round((col + 1) * width / cols)
            # rows/cols <= image dimensions guarantees x2 > x1 and y2 > y1.
            box = (x1, y1, x2, y2)
            boxes.append(box)
            patches.append(image.crop(box))
    return patches, boxes


def _render_grounding_overlay(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    scores: np.ndarray,
) -> Image.Image:
    """Render a semi-transparent patch similarity heatmap and highlight top-scoring box(es)."""
    base = image.convert("RGBA")
    tint = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(tint)

    scores = np.asarray(scores, dtype=float).reshape(-1)
    min_score = float(scores.min())
    max_score = float(scores.max())
    span = max(max_score - min_score, 1e-6)
    best_index = int(scores.argmax())
    box_width = max(1, min(3, base.width // 160 or 1))

    for idx, (box, score) in enumerate(zip(boxes, scores)):
        rel = float(np.clip((float(score) - min_score) / span, 0.0, 1.0))
        if rel <= 0.15:
            continue
        alpha = int(round(145 * (rel ** 1.4)))
        green = int(round(200 * (1.0 - rel)))
        draw.rectangle(box, fill=(255, green, 30, alpha))
        if idx != best_index and rel >= 0.88:
            draw.rectangle(box, outline=(255, 180, 40, 200), width=max(1, box_width - 1))

    # PIL rectangle outlines are inclusive; clamp to the last valid pixel so
    # tiny images still render instead of drawing outside the canvas.
    bx1, by1, bx2, by2 = boxes[best_index]
    draw.rectangle(
        (bx1, by1, max(bx1, bx2 - 1), max(by1, by2 - 1)),
        outline=(255, 45, 35, 245),
        width=box_width,
    )
    return Image.alpha_composite(base, tint).convert("RGB")


def _as_numpy_array(value: Any) -> np.ndarray:
    """Convert a torch tensor or array-like embedding output to NumPy."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=float)


def _clip_cosine_scores(
    patches: list[Image.Image],
    query: str,
) -> np.ndarray:
    """Return raw CLIP image-text cosine similarity for every patch.

    This is the manual's grounding score. It is deliberately *not* a
    softmax over patches: softmax values depend on grid size and are not
    comparable to the cosine-similarity confidence definition.
    """
    processor, model, device = load_clip_model()
    inputs = processor(
        text=[query],
        images=patches,
        return_tensors="pt",
        padding=True,
    )
    if hasattr(inputs, "to"):
        inputs = inputs.to(device)

    def _call_model() -> Any:
        return model(**inputs) if isinstance(inputs, dict) or hasattr(inputs, "keys") else model(inputs)

    try:
        import torch

        with torch.inference_mode():
            outputs = _call_model()
            image_embeds = getattr(outputs, "image_embeds", None)
            text_embeds = getattr(outputs, "text_embeds", None)
            if image_embeds is None or text_embeds is None:
                raw_img = model.get_image_features(pixel_values=inputs["pixel_values"])
                raw_txt = model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
                image_embeds = (
                    raw_img
                    if hasattr(raw_img, "shape") and not hasattr(raw_img, "image_embeds")
                    else getattr(raw_img, "image_embeds", getattr(raw_img, "pooler_output", raw_img))
                )
                text_embeds = (
                    raw_txt
                    if hasattr(raw_txt, "shape") and not hasattr(raw_txt, "text_embeds")
                    else getattr(raw_txt, "text_embeds", getattr(raw_txt, "pooler_output", raw_txt))
                )
    except ImportError:
        # Offline tests inject fake CLIP objects returning NumPy embeddings;
        # real inference always has torch installed with transformers.
        outputs = _call_model()
        image_embeds = getattr(outputs, "image_embeds", None)
        text_embeds = getattr(outputs, "text_embeds", None)
        if image_embeds is None or text_embeds is None:
            raise

    image_matrix = _as_numpy_array(image_embeds)
    text_matrix = _as_numpy_array(text_embeds)
    if image_matrix.ndim == 1:
        image_matrix = image_matrix.reshape(1, -1)
    if text_matrix.ndim == 1:
        text_matrix = text_matrix.reshape(1, -1)
    if (
        image_matrix.ndim != 2
        or text_matrix.ndim != 2
        or image_matrix.shape[0] != len(patches)
        or text_matrix.shape[0] < 1
        or image_matrix.shape[1] != text_matrix.shape[1]
        or image_matrix.shape[1] == 0
    ):
        raise RuntimeError("CLIP returned embeddings with unexpected shapes.")

    image_matrix = np.where(np.isfinite(image_matrix), image_matrix, 0.0)
    text_vector = np.where(np.isfinite(text_matrix[0]), text_matrix[0], 0.0)
    image_norms = np.linalg.norm(image_matrix, axis=1)
    text_norm = float(np.linalg.norm(text_vector))
    if text_norm == 0.0:
        return np.zeros(len(patches), dtype=float)
    denominators = image_norms * text_norm
    scores = np.zeros(len(patches), dtype=float)
    nonzero = denominators > 0
    scores[nonzero] = (image_matrix[nonzero] @ text_vector) / denominators[nonzero]
    return np.clip(np.where(np.isfinite(scores), scores, 0.0), -1.0, 1.0)


def _grounding_result(
    image: Image.Image,
    query: str,
    grid_size: int,
) -> dict[str, Any]:
    image.thumbnail((1280, 1280))
    rows, cols = _grid_dimensions(image, grid_size)
    patches, boxes = _build_grid_patches(image, grid_size)
    cosine_scores = _clip_cosine_scores(patches, query)
    best_index = int(cosine_scores.argmax())
    peak_cosine = float(np.clip(float(cosine_scores[best_index]), 0.0, 1.0))
    width, height = image.size
    bx1, by1, bx2, by2 = boxes[best_index]
    norm_box = [
        round(bx1 / width, 4),
        round(by1 / height, 4),
        round(bx2 / width, 4),
        round(by2 / height, 4),
    ]
    flat = float(np.ptp(cosine_scores)) < 1e-6
    overlay = image if flat else _render_grounding_overlay(image, boxes, cosine_scores)
    return {
        "overlay": overlay,
        "confidence": peak_cosine,
        "box_xyxy": None if flat else boxes[best_index],
        "box_normalized": None if flat else norm_box,
        "grid_scores": cosine_scores.reshape(rows, cols).tolist(),
        "grid_size": [rows, cols],
    }


def run_grounding(
    image_or_data: ImageSource | Image.Image,
    query_or_filename: str,
    query: str | int | None = None,
    *,
    grid_size: int = 12,
) -> dict[str, Any]:
    """Locate the query in a single optical image via fine-grid CLIP patch cosine similarity."""
    if isinstance(query, int):
        grid_size = query
        query = None

    if query is not None:
        source: ImageSource | Image.Image = image_or_data
        filename: str | None = query_or_filename
        resolved_query = query
    else:
        source = image_or_data
        filename = None
        resolved_query = query_or_filename

    cleaned_query = resolved_query.strip()
    if not cleaned_query:
        raise ValueError("Query must be a non-empty string.")

    image, _ = _load_image_and_evidence(source, filename)
    result = _grounding_result(image, cleaned_query, grid_size)
    norm_box = result["box_normalized"]
    answer = "No patch stands out for this query." if norm_box is None else (
        f"Most relevant region for '{cleaned_query}' located at normalized box "
        f"[{norm_box[0]:.4f}, {norm_box[1]:.4f}, {norm_box[2]:.4f}, {norm_box[3]:.4f}]."
    )
    return {
        "answer": answer,
        "evidence_image": _encode_png_data_url(result["overlay"]),
        "confidence": result["confidence"],
        "confidence_definition": GROUNDING_CONFIDENCE_DEFINITION,
        "box_xyxy": result["box_xyxy"],
        "box_normalized": norm_box,
        "grid_scores": result["grid_scores"],
        "grid_size": result["grid_size"],
        "status": "completed",
    }


def ground_query(data: bytes, filename: str, query: str, grid_size: int = 8) -> dict[str, Any]:
    """Backend grounding wrapper using cosine-similarity heatmap/box/grid scores."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Query must be a non-empty string.")
    image = load_rgb(data, filename)
    result = _grounding_result(image, cleaned_query, grid_size)
    scores = np.asarray(result["grid_scores"])
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    unclear = result["box_xyxy"] is None or result["confidence"] == 0
    answer = (
        "No distinct positive match stands out for this query." if unclear else
        f"The closest visual match is in row {row + 1}, column {col + 1} from the top left. "
        "Check the highlighted patch against the original image."
    )
    return {
        "answer": answer,
        "answer_status": "uncertain" if unclear else "candidate",
        "metrics": {"Search grid": f"{scores.shape[0]} × {scores.shape[1]}",
                    "Median similarity": f"{np.median(scores):.3f}"},
        "confidence": result["confidence"],
        "confidence_definition": GROUNDING_CONFIDENCE_DEFINITION + " A high rank alone does not confirm presence.",
        "evidence_image": result["overlay"],
        "box_xyxy": result["box_xyxy"],
        "box_normalized": result["box_normalized"],
        "grid_scores": result["grid_scores"],
        "grid_size": result["grid_size"],
        "status": "completed",
    }
