"""FastAPI backend that serves the existing frontend and SatQuery analysis API."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from agent.router import route_query
from agent.trace_logger import make_trace
from agent.validation import validate_inputs
from agent.tools.single_image import answer_question, caption_image, ground_query
from agent.tools.paired_image import compare_changes, fuse_optical_sar
from agent.tools.model_cache import get_active_blip_vqa_model_id

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
app = FastAPI(title="SatQuery AI", version="0.1.0")


class NamedBytesIO(BytesIO):
    def __init__(self, content: bytes, filename: str):
        super().__init__(content)
        self.name = filename


def _image_data_url(image: Image.Image | None) -> str | None:
    if image is None:
        return None
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "SatQuery AI"}


@app.post("/api/ask")
async def ask(
    query: str = Form(...),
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
    uploads = [upload for upload in (first_image, second_image) if upload is not None]
    files: list[NamedBytesIO] = []
    contents: list[bytes] = []
    for upload in uploads:
        content = await upload.read()
        contents.append(content)
        files.append(NamedBytesIO(content, upload.filename or "image"))
    modalities = [first_modality] + ([second_modality] if second_image is not None else [])

    route = route_query(query)
    validation = validate_inputs(files, route.task, modalities)
    if not validation.ok:
        return JSONResponse({"error": validation.message}, status_code=422)

    try:
        if route.task == "vqa":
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
            result = fuse_optical_sar(contents[0], files[0].name,
                                      contents[1], files[1].name, modalities)
            model_used = "BigEarthNet optical-SAR fusion checkpoint"
    except ImportError:
        return JSONResponse({"error": "AI dependencies are not installed. Run: pip install -r requirements-ai.txt"}, status_code=503)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:
        return JSONResponse({"error": f"Analysis failed: {exc}"}, status_code=500)

    trace = make_trace(
        route.task,
        model_used,
        len(files),
        route.confidence,
        "passed",
        result["answer"],
        route.scores,
        route.method,
        warnings=validation.warnings,
        latency_ms=(perf_counter() - t0) * 1000,
    )
    trace["tool_confidence"] = result.get("confidence")
    trace["tool_confidence_definition"] = result.get("confidence_definition")
    report = {key: value for key, value in result.items() if key != "evidence_image"}
    report["trace"] = trace
    report["evidence_image"] = _image_data_url(result.get("evidence_image"))
    return JSONResponse(report)


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
