"""FastAPI backend that serves the existing frontend and SatQuery analysis API."""

from __future__ import annotations

import logging
from base64 import b64encode
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from agent.router import TOOL_EXAMPLES, Route, route_query
from agent.tools.measurements import METHODS, measure
from agent.tools.model_cache import get_active_blip_vqa_model_id
from agent.tools.paired_image import (
    DEFAULT_FUSION_CHECKPOINT,
    compare_changes,
    fuse_optical_sar,
)
from agent.tools.single_image import answer_question, caption_image, ground_query
from agent.trace_logger import make_trace
from agent.validation import validate_inputs
from preprocessing.image_io import load_rgb

logger = logging.getLogger(__name__)
MAX_BYTES = 25 * 1024 * 1024
# Bound concurrent decoding and prevent duplicate lazy model loads on first use.
analysis_slot = BoundedSemaphore(1)
preview_slots = BoundedSemaphore(2)

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
app = FastAPI(title="TerraVise", version="0.1.0")


class NamedBytesIO(BytesIO):
    def __init__(self, content: bytes, filename: str):
        super().__init__(content)
        self.name = filename


def _image_data_url(image: Image.Image | None) -> str | None:
    if image is None:
        return None
    buffer = BytesIO()
    image.thumbnail((1280, 1280))
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "TerraVise",
        "ai_dependencies": all(find_spec(name) for name in ("transformers", "torch", "torchvision")),
        "fusion_checkpoint": DEFAULT_FUSION_CHECKPOINT.is_file(),
    }


@app.post("/api/preview")
def preview(image: UploadFile, modality: str = Form("Optical")) -> JSONResponse:
    with preview_slots:
        return render_preview(image, modality)


def render_preview(image, modality):
    content = image.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        return JSONResponse({"error": "File exceeds 25 MiB."}, status_code=413)
    file = NamedBytesIO(content, image.filename or "image")
    validation = validate_inputs([file], "statistics", [modality])
    if not validation.ok:
        return JSONResponse({"error": validation.message}, status_code=422)
    try:
        rgb = load_rgb(content, file.name, modality=modality)
        width, height = rgb.size
        rgb.thumbnail((768, 768))
        return JSONResponse({"src": _image_data_url(rgb), "width": width, "height": height})
    except (ValueError, OSError):
        return JSONResponse({"error": "Unable to decode image."}, status_code=422)


@app.post("/api/ask")
def ask(
    query: str = Form(..., max_length=2000),
    task: str = Form("auto"),
    image_a: UploadFile | None = File(default=None),
    image_b: UploadFile | None = File(default=None),
    modality_a: str = Form(default="Optical"),
    modality_b: str = Form(default="Optical"),
    image1: UploadFile | None = File(default=None),
    image2: UploadFile | None = File(default=None),
    modality1: str | None = Form(default=None),
    modality2: str | None = Form(default=None),
) -> JSONResponse:
    t0 = perf_counter()
    query = query.strip()
    if not query:
        return JSONResponse({"error": "Enter a question about the uploaded image."}, status_code=400)

    # Accept both the documented image1/image2 names and the older image_a/image_b names.
    first_image = image1 or image_a
    second_image = image2 or image_b
    first_modality = modality1 if modality1 is not None else modality_a
    second_modality = modality2 if modality2 is not None else modality_b
    if not first_image and second_image:
        return JSONResponse({"error": "Provide the first image."}, status_code=422)
    if task != "auto" and task not in METHODS and task not in TOOL_EXAMPLES:
        return JSONResponse({"error": "Unknown analysis tool."}, status_code=422)
    uploads = [upload for upload in (first_image, second_image) if upload is not None]
    modalities = [first_modality.strip()] + ([second_modality.strip()] if second_image is not None else [])
    with analysis_slot:
        return analyze(task, query, uploads, modalities, t0)


def analyze(task, query, uploads, modalities, t0):
    files: list[NamedBytesIO] = []
    contents: list[bytes] = []
    for upload in uploads:
        content = upload.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            return JSONResponse({"error": "File exceeds 25 MiB."}, status_code=413)
        contents.append(content)
        files.append(NamedBytesIO(content, upload.filename or "image"))
    route = route_query(query) if task == "auto" else Route(task, 1.0, {}, "manual")
    validation = validate_inputs(files, route.task, modalities)
    if not validation.ok:
        return JSONResponse({"error": validation.message}, status_code=422)

    try:
        if route.task in METHODS:
            result = measure(route.task, files, modalities)
            model_used = METHODS[route.task]
        elif route.task == "vqa":
            result = answer_question(contents[0], files[0].name, query)
            model_used = get_active_blip_vqa_model_id()
        elif route.task == "captioning":
            result = caption_image(contents[0], files[0].name)
            model_used = "Salesforce/blip-image-captioning-base"
        elif route.task == "grounding":
            result = ground_query(contents[0], files[0].name, query)
            model_used = "openai/clip-vit-base-patch32 · zero-shot patch similarity"
        elif route.task == "change_detection":
            result = compare_changes(contents[0], files[0].name, contents[1], files[1].name)
            model_used = "openai/clip-vit-base-patch32 · feature difference"
        else:
            result = fuse_optical_sar(contents[0], files[0].name, contents[1], files[1].name, modalities)
            model_used = "BigEarthNet optical-SAR fusion checkpoint"
    except ImportError:
        return JSONResponse(
            {"error": "AI dependencies are not installed. Run: pip install -r requirements-ai.txt"},
            status_code=503,
        )
    except (OSError, RuntimeError):
        logger.exception("Tool unavailable")
        return JSONResponse(
            {
                "error": "Could not process the image or load model files. Check the input and server setup, or try image statistics."
            },
            status_code=503,
        )
    except ValueError:
        return JSONResponse(
            {"error": "Unable to process this input. Check image dimensions and question length."},
            status_code=422,
        )
    except Exception:
        logger.exception("Analysis failed")
        return JSONResponse({"error": "Analysis failed. Check the server log for details."}, status_code=500)

    trace = make_trace(
        route.task,
        model_used,
        len(files),
        None if route.method == "manual" else route.confidence,
        "passed",
        result["answer"],
        route.scores,
        route.method,
        warnings=validation.warnings,
        latency_ms=(perf_counter() - t0) * 1000,
    )
    trace["modalities"] = modalities
    trace["tool_confidence"] = result.get("confidence")
    trace["tool_confidence_definition"] = result.get("confidence_definition")
    report = {key: value for key, value in result.items() if key != "evidence_image"}
    report["trace"] = trace
    report["evidence_image"] = _image_data_url(result.get("evidence_image"))
    return JSONResponse(report)


app.mount("/samples", StaticFiles(directory=ROOT / "samples"), name="samples")
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
