"""Explainable semantic routing for SatQuery analysis requests."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from agent.questions import canonical_question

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
    return {task: model.encode(examples, normalize_embeddings=True) for task, examples in TOOL_EXAMPLES.items()}


def _explicit_route(task: str, method: str = "question-intent") -> Route:
    return Route(task, 1.0, {name: float(name == task) for name in TOOL_EXAMPLES}, method)


def route_query(query: str) -> Route:
    """Route with MiniLM cosine similarity, falling back to transparent keywords."""
    if re.fullmatch(
        r"(?:please )?(?:classify (?:this |the )?(?:scene|image|land cover)|scene matches|scene analysis|analy[sz]e (?:this|the) (?:image|scene)|what (?:kind|type) of scene is this)[?.!]*",
        query.strip(),
        re.IGNORECASE,
    ):
        return Route("scene", 1.0, {"scene": 1.0}, "explicit-specialist")
    if re.fullmatch(
        r"(?:please )?(?:align (?:and compare |& compare )?(?:the |these |both )?(?:images|scenes|photos)|align (?:and|&) compare|aligned (?:pixel )?difference[s]?|correct (?:small )?shifts?)[.!?]*",
        query.strip(), re.IGNORECASE,
    ):
        return Route("aligned", 1.0, {"aligned": 1.0}, "measurement-keyword")
    # Explicit measurement requests should not trigger a model download.
    if re.search(
        r"\b(?:green cover|green excess|excess green|green pixels|greenness)\b",
        query,
        re.IGNORECASE,
    ) and re.search(
        r"\b(?:chang(?:e|es|ed)|gain(?:ed)?|loss|lost|increase[ds]?|decrease[ds]?|compare|before|after|between|over time|difference)\b",
        query,
        re.IGNORECASE,
    ):
        return Route("green_change", 1.0, {"green_change": 1.0}, "measurement-keyword")
    for task, pattern in {
        "statistics": r"brightness|contrast|image statistics|mean rgb|luminance",
        "green": r"green cover|green excess|excess green|green pixels|greenness",
        "difference": r"pixel differences?|rgb differences?|pixel change",
        "composite": r"false[ -]colou?r composite|radar composite",
    }.items():
        if re.search(rf"\b(?:{pattern})\b", query, re.IGNORECASE):
            return Route(task, 1.0, {task: 1.0}, "measurement-keyword")
    # Route clear intents before similarity. A paraphrased textual question
    # must not become an unrelated caption or heatmap because of embeddings.
    normalized_query = re.sub(
        r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", query.lower())
    ).strip()
    if canonical_question(query).answer_type:
        return _explicit_route("vqa")
    paired = re.search(
        r"\b(?:between (?:these|the two|both) (?:images|dates|scenes)|"
        r"before and after|before.*after|over time|(?:first.*second|second.*first) image|"
        r"two (?:dates|timestamps)|both images|what (?:has )?changed)\b",
        normalized_query,
    )
    fusion = re.search(
        r"\b(?:sar|radar|both sensors|multispectral)\b", normalized_query
    )
    if fusion and re.search(
        r"\b(?:fuse|fusion|merge|combine|together|joint|both)\b", normalized_query
    ):
        return _explicit_route("optical_sar", "explicit-specialist")
    change_question = re.search(
        r"\b(?:change[ds]?|increase[ds]?|decrease[ds]?|expand(?:ed)?|disappear(?:ed)?|appeared|grown|shrunk|lost|gained)\b",
        normalized_query,
    )
    if change_question and re.match(
        r"^(?:has|have|did|which|where|how|what)\b", normalized_query
    ):
        return _explicit_route("change_detection", "explicit-specialist")
    if paired or re.match(
        r"^(?:compare|detect (?:the )?changes?|show (?:the )?differences)\b",
        normalized_query,
    ):
        return _explicit_route("change_detection", "explicit-specialist")
    if re.match(r"^(?:please |could you |can you )?(?:where|highlight|locate|point out|mark|draw (?:a )?box|show (?:me )?where)\b", normalized_query):
        return _explicit_route("grounding", "explicit-specialist")
    if re.match(
        r"^(?:(?:please |can you |could you |tell me |show me )?"
        r"(?:how many|how much|what|which|who|why|how|is|are|does|do|has|have|"
        r"count|identify|tell me if|can you see|can we see|could you see))\b",
        normalized_query,
    ):
        return _explicit_route("vqa")
    model = _semantic_model()
    try:
        embeddings = _example_embeddings() if model is not None else None
    except Exception:
        embeddings = None
    if embeddings is not None:
        try:
            import numpy as np

            query_embedding = np.asarray(model.encode(query, normalize_embeddings=True), dtype=float).reshape(-1)
            if query_embedding.size == 0 or not np.isfinite(query_embedding).all():
                raise ValueError("Invalid query embedding")
            if set(embeddings) != set(TOOL_EXAMPLES):
                raise ValueError("Incomplete router embeddings")
            raw_scores = {}
            for task, examples in embeddings.items():
                matrix = np.asarray(examples, dtype=float)
                if (matrix.ndim != 2 or not matrix.shape[0] or
                    matrix.shape[1] != query_embedding.size or not np.isfinite(matrix).all()):
                    raise ValueError("Invalid example embedding")
                raw_scores[task] = float((matrix @ query_embedding).max())
            if not all(np.isfinite(score) for score in raw_scores.values()):
                raise ValueError("Invalid router scores")
            best = max(raw_scores, key=raw_scores.get)
            scores = {task: min(1.0, max(0.0, value)) for task, value in raw_scores.items()}
            return Route(best, round(scores[best], 3), scores, "sentence-transformers/all-MiniLM-L6-v2")
        except Exception:
            # Model loading can succeed while tokenization or encoding fails offline.
            pass

    normalized = re.sub(r"[^a-z0-9]+", " ", query.lower())

    def mentions(*terms):
        return any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in terms)
    scores = {
        task: sum(
            1 for phrase in phrases
            if re.search(rf"\b{re.escape(phrase)}\b", normalized)
        ) / len(phrases)
        for task, phrases in _KEYWORDS.items()
    }
    # Explicit modality and pair language are strong indicators in fallback mode.
    if mentions(
        "sar", "radar", "fusion", "fuse", "both sensors", "multispectral",
    ):
        scores["optical_sar"] += 1.0
    if mentions(
        "before", "after", "changed", "compare", "differences", "change", "changes",
        "timestamps", "deforested",
    ):
        scores["change_detection"] += 0.75
    if mentions(
        "describe", "caption", "summarize", "summary", "overview", "description", "overall",
    ):
        scores["captioning"] += 0.75
    if mentions(
        "highlight", "locate", "point out", "where", "draw a box", "boundary", "show the", "mark",
    ):
        scores["grounding"] += 0.75
    scores = {task: min(1.0, score) for task, score in scores.items()}
    best = max(scores, key=scores.get)
    return Route(best, round(scores[best], 3), scores, "keyword-fallback")
