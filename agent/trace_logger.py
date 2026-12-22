"""Build truthful, serializable execution traces."""

from datetime import datetime, timezone
from typing import Any, Sequence


def make_trace(task: str, model_used: str, image_count: int, router_score: float | None,
               validation: str, output: str, router_scores: dict[str, float],
               router_method: str, warnings: Sequence[str] | None = None,
               latency_ms: float | None = None) -> dict[str, Any]:
    warning_list = list(warnings) if warnings else []
    rounded_latency = round(float(latency_ms), 2) if latency_ms is not None else None
    definitions = {
        "manual": "The operator selected the tool. No routing score.",
        "keyword-fallback": "Keyword match score, not a probability or answer correctness score.",
        "measurement-keyword": "Explicit measurement keyword matched. Not a confidence estimate.",
    }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_detected": task,
        "model_used": model_used,
        "input_images": image_count,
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
