"""BLIP visual question answering/captioning and CLIP patch grounding."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from preprocessing.image_io import ImageSource, load_rgb
from agent.tools.model_cache import load_blip_models, load_clip_model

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
    }


def answer_question(data: bytes, filename: str, question: str) -> dict[str, Any]:
    """Backend-compatible VQA wrapper returning a PIL image for API PNG serialization."""
    image = load_rgb(data, filename)
    answer, confidence = _execute_vqa(image, question)
    return {
        "answer": answer,
        "confidence": confidence,
        "confidence_definition": VQA_CONFIDENCE_DEFINITION,
        "evidence_image": image,
    }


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
    }


def _build_grid_patches(
    image: Image.Image,
    grid_size: int,
) -> tuple[list[Image.Image], list[tuple[int, int, int, int]]]:
    """Split an RGB image into a grid_size x grid_size list of crops and xyxy boxes."""
    if grid_size < 1:
        raise ValueError(f"grid_size must be at least 1, got {grid_size}.")
    width, height = image.size
    cell_w, cell_h = width / grid_size, height / grid_size
    patches: list[Image.Image] = []
    boxes: list[tuple[int, int, int, int]] = []
    for row in range(grid_size):
        for col in range(grid_size):
            box = (
                round(col * cell_w),
                round(row * cell_h),
                round((col + 1) * cell_w),
                round((row + 1) * cell_h),
            )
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

    min_score = float(scores.min())
    max_score = float(scores.max())
    span = max(max_score - min_score, 1e-6)
    best_index = int(scores.argmax())
    box_width = max(3, base.width // 160)

    for idx, (box, score) in enumerate(zip(boxes, scores)):
        rel = float(np.clip((float(score) - min_score) / span, 0.0, 1.0))
        if rel <= 0.15:
            continue
        alpha = int(round(145 * (rel ** 1.4)))
        green = int(round(200 * (1.0 - rel)))
        draw.rectangle(box, fill=(255, green, 30, alpha))
        if idx != best_index and rel >= 0.88:
            draw.rectangle(box, outline=(255, 180, 40, 200), width=max(2, box_width - 1))

    draw.rectangle(boxes[best_index], outline=(255, 45, 35, 245), width=box_width)
    return Image.alpha_composite(base, tint).convert("RGB")


def run_grounding(
    image_or_data: ImageSource | Image.Image,
    query_or_filename: str,
    query: str | int | None = None,
    *,
    grid_size: int = 12,
) -> dict[str, Any]:
    """Locate the query in a single optical image via fine-grid CLIP patch cosine similarity."""
    import torch
    import torch.nn.functional as F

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
    patches, boxes = _build_grid_patches(image, grid_size)

    processor, model, device = load_clip_model()
    inputs = processor(text=[cleaned_query], images=patches, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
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
                if isinstance(raw_img, torch.Tensor)
                else getattr(raw_img, "image_embeds", raw_img.pooler_output)
            )
            text_embeds = (
                raw_txt
                if isinstance(raw_txt, torch.Tensor)
                else getattr(raw_txt, "text_embeds", raw_txt.pooler_output)
            )
        image_embeds = F.normalize(image_embeds.float(), dim=-1)
        text_embeds = F.normalize(text_embeds.float(), dim=-1)
        cosine_scores = (image_embeds @ text_embeds[0]).detach().cpu().numpy()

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

    overlay = _render_grounding_overlay(image, boxes, cosine_scores)
    evidence_image = _encode_png_data_url(overlay)
    answer = (
        f"Most relevant region for '{cleaned_query}' located at normalized box "
        f"[{norm_box[0]:.4f}, {norm_box[1]:.4f}, {norm_box[2]:.4f}, {norm_box[3]:.4f}]."
    )
    return {
        "answer": answer,
        "evidence_image": evidence_image,
        "confidence": peak_cosine,
        "confidence_definition": GROUNDING_CONFIDENCE_DEFINITION,
    }


def ground_query(data: bytes, filename: str, query: str, grid_size: int = 8) -> dict[str, Any]:
    import torch

    processor, model, device = load_clip_model()
    image = load_rgb(data, filename)
    # Bound extra crop and overlay memory even for multi-megapixel sources.
    image.thumbnail((1280, 1280))
    grid_size = min(grid_size, *image.size)
    patches, boxes = _build_grid_patches(image, grid_size)
    inputs = processor(text=[query], images=patches, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        similarities = outputs.logits_per_image[:, 0].softmax(dim=0).detach().cpu().numpy()
    best_index = int(similarities.argmax())
    row, col = divmod(best_index, grid_size)
    flat = float(np.ptp(similarities)) < 1e-6
    overlay = image if flat else _render_grounding_overlay(image, boxes, similarities)
    answer = ("No patch stands out for this query." if flat else
              f"The strongest match is in row {row+1}, column {col+1} of the {grid_size} × {grid_size} grid, counting from the top left. "
              "Warmer areas show stronger relative matches. The red box marks the peak.")
    return {"answer": answer, "confidence": float(similarities[best_index]),
            "confidence_definition": "Highest CLIP softmax score across the image grid. Relative relevance does not confirm object presence.",
            "evidence_image": overlay, "box_xyxy": None if flat else boxes[best_index],
            "evidence_size": image.size,
            "grid_scores": similarities.reshape(grid_size, grid_size).tolist()}
