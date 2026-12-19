"""Explainable semantic routing for SatQuery analysis requests."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any


TOOL_EXAMPLES = {
    "vqa": [
        "What is visible in this image?",
        "How many buildings are there?",
        "What is the dominant land cover?",
        "Is there a road near the river?",
        "How many buildings are visible in this image?",
        "Is there flooding here?",
        "What type of vegetation is present?",
        "Are there any vehicles on the road?",
        "Is this area urban or rural?",
        "What crop is growing in these fields?",
    ],
    "grounding": [
        "Highlight the water body",
        "Show me the river",
        "Point out the forest area",
        "Where are the buildings located?",
        "Locate the urban buildings",
        "Mark the roads in this image",
        "Draw a box around the flooded area",
        "Highlight the agricultural fields",
        "Show the boundary of the lake",
        "Where is the bridge in this scene?",
    ],
    "captioning": [
        "Describe this image",
        "Give a summary of this scene",
        "Write a caption for the satellite image",
        "Summarize what is visible in this satellite photo",
        "Provide an overview of this scene",
        "Caption this aerial view",
        "Describe the overall landscape",
        "Summarize the main features in this image",
        "Give me a short description of the scene",
        "Write a one-sentence description of this image",
    ],
    "change_detection": [
        "What changed between these images?",
        "Compare these two dates",
        "Has the area changed over time?",
        "Show the differences between the before and after images",
        "Detect new construction between the two timestamps",
        "Which areas were deforested since the earlier image?",
        "Analyze the change from the first date to the second",
        "Find differences between these two satellite captures",
        "What is different in the second image compared with the first?",
        "Compare land cover before and after the event",
    ],
    "optical_sar": [
        "Use optical and SAR together",
        "Combine both images to identify land cover",
        "Joint analysis of optical and radar sensors",
        "Fuse the optical and SAR images",
        "Merge the optical and radar data for one analysis",
        "Use both sensors to classify this scene",
        "Combine radar and optical imagery for land-cover mapping",
        "Analyze the optical image together with the SAR image",
        "Fuse the multispectral and SAR inputs",
        "Run a joint optical-SAR interpretation",
    ],
}

_KEYWORDS = {
    "vqa": {
        "what", "how many", "how much", "is there", "are there", "which",
        "identify", "is this", "are any", "what type", "what crop",
    },
    "grounding": {
        "highlight", "locate", "where", "point out", "mark", "show me",
        "draw a box", "boundary", "show the",
    },
    "captioning": {
        "describe", "caption", "summarize", "summary", "overview",
        "description", "aerial view", "overall", "main features",
    },
    "change_detection": {
        "change", "changed", "compare", "before", "after", "different",
        "differences", "date", "timestamps", "deforested", "construction",
    },
    "optical_sar": {
        "sar", "radar", "optical", "fusion", "fuse", "both sensors",
        "both images", "joint analysis", "multispectral",
    },
}


@dataclass(frozen=True)
class Route:
    task: str
    confidence: float
    scores: dict[str, float]
    method: str


@lru_cache(maxsize=1)
def _semantic_model() -> Any | None:
    """Load the manual's MiniLM router on demand; never download at import time."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None


@lru_cache(maxsize=1)
def _example_embeddings() -> dict[str, Any] | None:
    model = _semantic_model()
    if model is None:
        return None
    try:
        return {
            task: model.encode(examples, normalize_embeddings=True)
            for task, examples in TOOL_EXAMPLES.items()
        }
    except Exception:
        # A partially downloaded/corrupt local model can load far enough to
        # construct the object but fail when encoding the examples. Treat
        # that exactly like an unavailable semantic router.
        return None


def _clamped_scores(scores: dict[str, float]) -> dict[str, float]:
    """Return finite router scores bounded to the documented [0, 1] range."""
    clamped: dict[str, float] = {}
    for task, score in scores.items():
        value = float(score)
        if value != value or value in (float("inf"), float("-inf")):
            value = 0.0
        clamped[task] = min(1.0, max(0.0, value))
    return clamped


def _contains_phrase(normalized: str, phrases: tuple[str, ...]) -> bool:
    """Match whole words/phrases only (so 'sar' does not match 'sardines')."""
    return any(
        re.search(rf"\b{re.escape(phrase)}\b", normalized) is not None
        for phrase in phrases
    )


def route_query(query: str) -> Route:
    """Route with MiniLM cosine similarity, falling back to transparent keywords."""
    try:
        model = _semantic_model()
        embeddings = _example_embeddings()
    except Exception:
        model = None
        embeddings = None
    if model is not None and embeddings:
        try:
            import numpy as np

            query_embedding = np.asarray(
                model.encode(query, normalize_embeddings=True), dtype=float
            ).reshape(-1)
            if query_embedding.size == 0 or not np.isfinite(query_embedding).all():
                raise ValueError("Router model returned an invalid query embedding.")
            scores: dict[str, float] = {}
            for task, examples in embeddings.items():
                example_matrix = np.asarray(examples, dtype=float)
                if (
                    example_matrix.ndim != 2
                    or example_matrix.shape[0] == 0
                    or example_matrix.shape[1] != query_embedding.size
                    or not np.isfinite(example_matrix).all()
                ):
                    raise ValueError("Router model returned invalid example embeddings.")
                scores[task] = float((example_matrix @ query_embedding).max())
            if set(scores) != set(TOOL_EXAMPLES):
                raise ValueError("Router embeddings do not cover every task.")
            scores = _clamped_scores(scores)
            best = max(scores, key=scores.get)
            return Route(
                best,
                round(scores[best], 3),
                scores,
                "sentence-transformers/all-MiniLM-L6-v2",
            )
        except Exception:
            # Model loading can succeed while tokenization or encoding fails offline.
            pass

    normalized = re.sub(r"[^a-z0-9 ]", " ", query.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    scores = {
        task: sum(
            1 for phrase in phrases
            if re.search(rf"\b{re.escape(phrase)}\b", normalized)
        ) / len(phrases)
        for task, phrases in _KEYWORDS.items()
    }
    # Explicit modality and pair language are strong indicators in fallback
    # mode. These boosts use the same word-boundary matching as the base
    # keyword scores; substring matches caused false routes (e.g. "sar" in
    # "sardines", "where" in "elsewhere", "after" in "aftermath").
    if _contains_phrase(normalized, (
        "sar", "radar", "fusion", "fuse", "both sensors", "both images", "multispectral",
    )):
        scores["optical_sar"] += 1.0
    if _contains_phrase(normalized, (
        "between", "before", "after", "changed", "compare", "differences",
        "timestamps", "deforested",
    )):
        scores["change_detection"] += 0.75
    if _contains_phrase(normalized, (
        "describe", "caption", "summarize", "summary", "overview", "description", "overall",
    )):
        scores["captioning"] += 0.75
    if _contains_phrase(normalized, (
        "highlight", "locate", "point out", "where", "draw a box", "boundary", "show the",
    )):
        scores["grounding"] += 0.75
    scores = _clamped_scores(scores)
    best = max(scores, key=scores.get)
    return Route(best, round(scores[best], 3), scores, "keyword-fallback")
