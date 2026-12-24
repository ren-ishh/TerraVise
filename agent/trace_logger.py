"""Build truthful, serializable execution traces."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence


from agent.tools.model_cache import get_active_blip_vqa_model_id


def _normalise_inputs(
    inputs: Sequence[Mapping[str, Any]] | None,
    image_count: int,
) -> list[dict[str, Any]]:
    normalised: list[dict[str, Any]] = []
    for index, item in enumerate(inputs or ()):
        entry: dict[str, Any] = {"index": index}
        name = item.get("name") or item.get("filename")
        if name is not None:
            entry["name"] = str(name)
        modality = item.get("modality")
        if modality is not None:
            entry["modality"] = str(modality)
        normalised.append(entry)
    # Keep the trace internally consistent even if a legacy caller only
    # supplied a count.
    while len(normalised) < image_count:
        normalised.append({"index": len(normalised)})
    return normalised[:image_count] if image_count >= 0 else normalised


def make_trace(task: str, model_used: str | None, image_count: int, router_score: float | None,
               validation: str, output: str, router_scores: dict[str, float],
               router_method: str, warnings: Sequence[str] | None = None,
               latency_ms: float | None = None,
               query: str | None = None,
               inputs: Sequence[Mapping[str, Any]] | None = None,
               status: str = "completed",
               used_images: Sequence[str | int] | None = None) -> dict[str, Any]:
    definitions = {
        "manual": "The operator selected the tool. No routing score.",
        "keyword-fallback": "Keyword match score, not a probability or answer correctness score.",
        "measurement-keyword": "Explicit measurement keyword matched. Not a confidence estimate.",
        "question-intent": "Explicit single-image question matched. Not answer correctness.",
        "explicit-specialist": "Explicit specialist intent matched. Not answer correctness."
    }
    warning_list = list(warnings) if warnings else []
    if model_used is None and task == "vqa" and status != "blocked":
        model_used = get_active_blip_vqa_model_id()
    rounded_latency = round(float(latency_ms), 2) if latency_ms is not None else None
    normalised_inputs = _normalise_inputs(inputs, image_count)
    if used_images is None:
        used: list[str | int] = [
            str(item["name"]) if "name" in item else int(item["index"])
            for item in normalised_inputs
        ]
    else:
        used = [item if isinstance(item, int) else str(item) for item in used_images]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "query": query,
        "task_detected": task,
        "model_used": model_used,
        "input_images": image_count,
        "inputs": normalised_inputs,
        "input_image_names": [item.get("name") for item in normalised_inputs],
        "input_modalities": [item.get("modality") for item in normalised_inputs],
        "used_images": used,
        "used_image_count": len(used),
        "router_score": router_score,
        "router_confidence": router_score,
        "router_score_method": router_method,
        "router_score_definition": definitions.get(router_method, "Cosine similarity to example queries, not answer correctness."),
        "validation": validation,
        "validation_status": validation,
        "warnings": warning_list,
        "latency_ms": rounded_latency,
        "router_scores": router_scores,
        "output": output,
    }
