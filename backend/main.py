"""FastAPI backend that serves the existing frontend and SatQuery analysis API."""

from __future__ import annotations

import importlib.util
import logging
import threading
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

from agent.router import route_query
from agent.trace_logger import make_trace
from agent.validation import validate_inputs
from agent.tools.single_image import answer_question, caption_image, ground_query
from agent.tools.paired_image import compare_changes, fuse_optical_sar
from agent.tools.model_cache import get_active_blip_vqa_model_id, model_capability_flags

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
app = FastAPI(title="SatQuery AI", version="0.1.0")
logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 1000
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = 64 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024

# Model objects are process-wide and not assumed thread-safe. Serialise the
# routing/validation/inference section, but run it in a threadpool so the
# event loop (and /api/health) stays responsive during inference.
_INFERENCE_LOCK = threading.Lock()

_CACHEABLE_SUFFIXES = frozenset(
    {".css", ".js", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".woff", ".woff2"}
)
_STATIC_MAX_AGE = 604800  # one week


def _cache_control_for(path: str, query_string: str = "") -> str | None:
    """Cache-Control for a frontend response, or None to leave it untouched.

    HTML (and anything unversioned outside ``assets/``) must revalidate so a
    redesign is never masked by a stale copy. Versioned assets (``?v=...``)
    may be cached immutably because the URL changes with the content;
    unversioned ``assets/`` files get the same lifetime without ``immutable``
    so a replaced file is still picked up within the week. API responses are
    never given cache headers here.
    """
    if path == "/api" or path.startswith("/api/"):
        return None
    suffix = Path(path).suffix.lower()
    versioned = any(parse_qs(query_string).get("v", []))
    if suffix in _CACHEABLE_SUFFIXES and (versioned or "/assets/" in path):
        value = f"public, max-age={_STATIC_MAX_AGE}"
        return f"{value}, immutable" if versioned else value
    return "no-cache"


class _CacheHeadersMiddleware:
    """Pure-ASGI middleware adding Cache-Control to frontend responses.

    Header-only: response bodies (including file responses) pass through
    untouched, unlike BaseHTTPMiddleware which buffers them.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        cache_control = _cache_control_for(
            scope.get("path", "/"),
            scope.get("query_string", b"").decode("latin-1"),
        )
        if cache_control is None:
            await self.app(scope, receive, send)
            return

        async def send_with_cache_header(message: dict) -> None:
            if message["type"] == "http.response.start" and message["status"] in (200, 304):
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"cache-control"
                ]
                headers.append((b"cache-control", cache_control.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_cache_header)


app.add_middleware(_CacheHeadersMiddleware)


class NamedBytesIO(BytesIO):
    def __init__(self, content: bytes, filename: str):
        super().__init__(content)
        self.name = filename


class _ClientError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _image_data_url(image: Any) -> str | None:
    if image is None:
        return None
    if isinstance(image, str):
        return image
    if not isinstance(image, Image.Image):
        return None
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


@app.get("/api/health")
async def health() -> dict[str, Any]:
    ai_dependencies = _module_available("torch") and _module_available("transformers")
    flags = model_capability_flags()
    fusion_ready = bool(ai_dependencies and flags["optical_sar_fusion_checkpoint"])
    return {
        "status": "ok",
        "service": "SatQuery AI",
        "capabilities": {
            "vqa": ai_dependencies,
            "captioning": ai_dependencies,
            "grounding": ai_dependencies,
            "change_detection": ai_dependencies,
            "optical_sar": fusion_ready,
            "semantic_router": _module_available("sentence_transformers"),
            "geotiff": _module_available("rasterio"),
        },
        "models": flags,
    }


async def _read_upload_bounded(upload: UploadFile) -> bytes:
    """Read an upload in chunks, rejecting it as soon as it exceeds the cap."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise _ClientError(
                413,
                f"Each uploaded image must be at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _dispatch(
    task: str,
    query: str,
    contents: list[bytes],
    files: list[NamedBytesIO],
    modalities: list[str],
) -> tuple[dict[str, Any], str | None, list[str]]:
    """Exhaustively dispatch a validated task; unknown tasks never fall through."""
    if task == "vqa":
        result = answer_question(contents[0], files[0].name, query)
        model_used: str | None = get_active_blip_vqa_model_id()
        used = [files[0].name]
    elif task == "captioning":
        result = caption_image(contents[0], files[0].name)
        model_used = "Salesforce/blip-image-captioning-base"
        used = [files[0].name]
    elif task == "grounding":
        result = ground_query(contents[0], files[0].name, query)
        model_used = "openai/clip-vit-base-patch32 · zero-shot patch similarity"
        used = [files[0].name]
    elif task == "change_detection":
        result = compare_changes(contents[0], files[0].name, contents[1], files[1].name)
        model_used = "openai/clip-vit-base-patch32 · feature difference"
        used = [files[0].name, files[1].name]
    elif task == "optical_sar":
        result = fuse_optical_sar(
            contents[0],
            files[0].name,
            contents[1],
            files[1].name,
            modalities,
        )
        # Truthful blocked state: a missing checkpoint means no fusion
        # model ran, so the trace/report must not name one as used.
        if result.get("status") == "blocked":
            model_used = result.get("model_used")
        else:
            model_used = result.get("model_used") or "BigEarthNet optical-SAR fusion checkpoint"
        used = [files[0].name, files[1].name]
    else:
        raise _ClientError(422, f"Unsupported analysis task: {task!r}.")
    return result, model_used, used


def _analyze_sync(
    query: str,
    contents: list[bytes],
    files: list[NamedBytesIO],
    modalities: list[str],
    started_at: float,
) -> dict[str, Any]:
    """Run routing, validation, and inference off the event loop, serialised."""
    with _INFERENCE_LOCK:
        route = route_query(query)
        validation = validate_inputs(files, route.task, modalities)
        if not validation.ok:
            raise _ClientError(422, validation.message)

        result, model_used, used_images = _dispatch(
            route.task,
            query,
            contents,
            files,
            modalities,
        )
        status = str(result.get("status") or "completed")
        inputs = [
            {
                "name": file.name,
                "modality": modalities[index] if index < len(modalities) else None,
            }
            for index, file in enumerate(files)
        ]
        trace = make_trace(
            route.task,
            model_used,
            len(files),
            route.confidence,
            "passed",
            str(result.get("answer", "")),
            route.scores,
            route.method,
            warnings=validation.warnings,
            latency_ms=(perf_counter() - started_at) * 1000,
            query=query,
            inputs=inputs,
            status=status,
            used_images=used_images,
        )
        trace["tool_confidence"] = result.get("confidence")
        trace["tool_confidence_definition"] = result.get("confidence_definition")

        report = {key: value for key, value in result.items() if key != "evidence_image"}
        # JSON cannot represent tuples distinctly; normalise the grounding
        # box explicitly so clients always receive a list.
        if isinstance(report.get("box_xyxy"), tuple):
            report["box_xyxy"] = list(report["box_xyxy"])
        report["status"] = status
        report["query"] = query
        report["model_used"] = model_used
        report["inputs"] = trace["inputs"]
        report["used_images"] = used_images
        report["trace"] = trace
        report["evidence_image"] = _image_data_url(result.get("evidence_image"))
        return report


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
    if len(query) > MAX_QUERY_CHARS:
        return JSONResponse(
            {"error": f"Question must be at most {MAX_QUERY_CHARS} characters."},
            status_code=413,
        )

    # Accept both the documented image1/image2 names and the older image_a/image_b names.
    first_image = image1 or image_a
    second_image = image2 or image_b
    first_modality = modality1 if modality1 is not None else modality_a
    second_modality = modality2 if modality2 is not None else modality_b
    uploads = [upload for upload in (first_image, second_image) if upload is not None]

    files: list[NamedBytesIO] = []
    contents: list[bytes] = []
    try:
        total_bytes = 0
        for upload in uploads:
            content = await _read_upload_bounded(upload)
            total_bytes += len(content)
            if total_bytes > MAX_TOTAL_UPLOAD_BYTES:
                raise _ClientError(
                    413,
                    "Uploaded images are too large in total "
                    f"(limit {MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MiB).",
                )
            contents.append(content)
            files.append(NamedBytesIO(content, upload.filename or "image"))
    except _ClientError as exc:
        return JSONResponse({"error": exc.message}, status_code=exc.status_code)
    except Exception:
        logger.exception("Failed to read uploaded images")
        return JSONResponse(
            {"error": "Could not read the uploaded images. Please try again."},
            status_code=400,
        )
    modalities = [first_modality] + ([second_modality] if second_image is not None else [])

    try:
        report = await run_in_threadpool(
            _analyze_sync,
            query,
            contents,
            files,
            modalities,
            t0,
        )
    except _ClientError as exc:
        return JSONResponse({"error": exc.message}, status_code=exc.status_code)
    except ImportError:
        logger.exception("Analysis dependencies are unavailable")
        return JSONResponse(
            {"error": "AI dependencies are not available on the server."},
            status_code=503,
        )
    except RuntimeError:
        logger.exception("Analysis runtime failure")
        return JSONResponse(
            {"error": "Analysis is temporarily unavailable. Please try again."},
            status_code=503,
        )
    except Exception:
        logger.exception("Analysis failed")
        return JSONResponse(
            {"error": "Analysis failed. Please try again."},
            status_code=500,
        )
    return JSONResponse(report)


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
