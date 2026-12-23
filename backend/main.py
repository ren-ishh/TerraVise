"""FastAPI backend that serves the existing frontend and SatQuery analysis API."""

from __future__ import annotations

import logging
from base64 import b64encode
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from agent import conversation
from agent.tools.explain import short_answer
from agent.questions import answer_matches_type, canonical_question
from agent.region import crop, parse_region
from agent.router import TOOL_EXAMPLES, Route, route_query
from agent.tools import landuse, reasoning, remote, scenes
from agent.tools.measurements import METHODS, measure
from agent.tools.model_cache import get_active_blip_vqa_model_id, model_capability_flags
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
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_QUERY_CHARS = 2000
# Bound concurrent decoding and prevent duplicate lazy model loads on first use.
_INFERENCE_LOCK = Lock()
preview_slots = BoundedSemaphore(2)

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
app = FastAPI(title="TerraVise", version="0.1.0")


_CACHEABLE_SUFFIXES = frozenset(
    {
        ".css",
        ".js",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".webp",
        ".ico",
        ".woff",
        ".woff2",
    }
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


# The frontend is fully self-hosted (no CDN scripts/fonts; the only data:
# URLs are the inline SVG favicon, a CSS noise texture, and the base64
# evidence image; report download uses a blob: URL), so a strict CSP is
# safe. style-src keeps 'unsafe-inline' because the UI sets inline style
# attributes for dynamic bars/overlays. /docs and /redoc are excluded:
# FastAPI's Swagger/ReDoc pages load CDN assets and inline scripts, which
# this policy would break.
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
    "font-src 'self' data:; connect-src 'self'; object-src 'none'; "
    "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
_CSP_EXEMPT_PATHS = frozenset({"/docs", "/redoc"})


def _security_headers_for(path: str) -> list[tuple[bytes, bytes]]:
    headers = [
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"same-origin"),
        (b"x-frame-options", b"DENY"),
        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    ]
    if path not in _CSP_EXEMPT_PATHS:
        headers.append(
            (b"content-security-policy", _CONTENT_SECURITY_POLICY.encode("latin-1"))
        )
    return headers


class _ResponseHeadersMiddleware:
    """Pure-ASGI middleware adding cache + security headers.

    Header-only: response bodies (including file responses) pass through
    untouched, unlike BaseHTTPMiddleware which buffers them. Cache-Control
    keeps its previous behaviour (frontend 200/304 only, never /api/*);
    security headers go on every HTTP response, including API errors.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "/")
        cache_control = _cache_control_for(
            path,
            scope.get("query_string", b"").decode("latin-1"),
        )
        security_headers = _security_headers_for(path)
        managed = {name for name, _ in security_headers}

        async def send_with_headers(message: dict) -> None:
            if message["type"] == "http.response.start":
                set_cache = cache_control is not None and message["status"] in (
                    200,
                    304,
                )
                strip = managed | ({b"cache-control"} if set_cache else set())
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() not in strip
                ]
                headers.extend(security_headers)
                if set_cache:
                    headers.append(
                        (b"cache-control", cache_control.encode("latin-1"))  # type: ignore[union-attr]
                    )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(_ResponseHeadersMiddleware)


# One error shape for the whole API: {"error": "<message>"}. FastAPI's
# defaults ({"detail": ...} for 404/405, a detail list for request
# validation) forced clients to handle two shapes; the frontend already
# reads "error" first, so normalising here is contract-safe.
@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(
        {"error": message},
        status_code=exc.status_code,
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    # Field names + messages only; never echo submitted values back.
    problems = []
    for error in exc.errors():
        location = ".".join(
            str(part) for part in error.get("loc", ()) if part != "body"
        )
        problems.append(f"{location}: {error.get('msg', 'invalid value')}")
    detail = "; ".join(problems) or "invalid request"
    return JSONResponse({"error": f"Invalid request: {detail}."}, status_code=422)


class NamedBytesIO(BytesIO):
    def __init__(self, content: bytes, filename: str):
        super().__init__(content)
        self.name = filename


def _image_data_url(image: Image.Image | None) -> str | None:
    if image is None:
        return None
    if isinstance(image, str):
        return image if image.startswith("data:image/png;base64,") else None
    buffer = BytesIO()
    image.thumbnail((1280, 1280))
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    def available(name):
        try:
            return find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    ai = all(available(name) for name in ("transformers", "torch", "torchvision"))
    flags = model_capability_flags()
    fusion = flags["optical_sar_fusion_checkpoint"]
    return {
        "status": "ok",
        "service": "TerraVise",
        "ai_dependencies": ai,
        "fusion_checkpoint": fusion,
        "models": flags,
        "capabilities": {
            "chat": conversation.available(),
            "scene_classifier_cached": landuse.cached(),
            "qwen_local": reasoning.enabled(),
            "remote_clip_cached": remote.cached(),
            "scene": ai,
            "vqa": ai,
            "captioning": ai,
            "grounding": ai,
            "change_detection": ai,
            "optical_sar": ai and fusion,
            "semantic_router": available("sentence_transformers"),
            "geotiff": available("rasterio"),
        },
    }


@app.post("/api/preview")
def preview(image: UploadFile, modality: str = Form("Optical")) -> JSONResponse:
    with preview_slots:
        return render_preview(image, modality)


def render_preview(image, modality):
    content = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "File exceeds 25 MiB."}, status_code=413)
    file = NamedBytesIO(content, image.filename or "image")
    validation = validate_inputs([file], "statistics", [modality])
    if not validation.ok:
        return JSONResponse({"error": validation.message}, status_code=422)
    try:
        rgb = load_rgb(content, file.name, modality=modality)
        width, height = rgb.size
        rgb.thumbnail((768, 768))
        return JSONResponse(
            {"src": _image_data_url(rgb), "width": width, "height": height}
        )
    except (ValueError, OSError):
        return JSONResponse({"error": "Unable to decode image."}, status_code=422)


_UPLOAD_FIELDS = frozenset({"image1", "image2", "image_a", "image_b"})


async def _upload_field_error(request: Request) -> str | None:
    """Reject file fields FastAPI would otherwise silently ignore.

    Unknown fields (e.g. a third ``image3``), a repeated field, or both
    alias names for one slot (``image1`` + ``image_a``) used to drop an
    uploaded image without telling the client. Empty file parts (a form
    submitted with no file chosen) are not uploads and are ignored here,
    matching FastAPI's own handling.
    """
    try:
        form = await request.form()
    except Exception:
        return None  # FastAPI already parsed the body; don't mask its result.
    fields = [
        name for name, value in form.multi_items() if getattr(value, "filename", None)
    ]
    unknown = [name for name in fields if name not in _UPLOAD_FIELDS]
    if unknown:
        return (
            f"Unexpected file field {unknown[0]!r}. Upload at most 2 images "
            "as image1 and image2."
        )
    if len(fields) != len(set(fields)):
        return "Each image field may be uploaded only once (image1 and image2)."
    if "image1" in fields and "image_a" in fields:
        return "Upload the first image once, as either image1 or image_a, not both."
    if "image2" in fields and "image_b" in fields:
        return "Upload the second image once, as either image2 or image_b, not both."
    return None


@app.post("/api/ask")
async def ask(
    request: Request,
    query: str = Form(...),
    task: str = Form("auto"),
    region: str | None = Form(None),
    history: str | None = Form(None),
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
        return JSONResponse({"error": "Enter a question or message."}, status_code=400)

    if len(query) > MAX_QUERY_CHARS:
        return JSONResponse(
            {"error": f"Question must be at most {MAX_QUERY_CHARS} characters."},
            status_code=413,
        )
    field_error = await _upload_field_error(request)
    if field_error:
        return JSONResponse({"error": field_error}, status_code=422)

    # Accept both the documented image1/image2 names and the older image_a/image_b names.
    first_image = image1 or image_a
    second_image = image2 or image_b
    first_modality = modality1 if modality1 is not None else modality_a
    second_modality = modality2 if modality2 is not None else modality_b
    if task == "chat" or (
        task == "auto"
        and not first_image
        and not second_image
        and conversation.quick_reply(query) != conversation.CONFIG["replies"]["imagery"]
    ):
        if first_image or second_image or region is not None:
            return JSONResponse(
                {
                    "error": "Text chat accepts only messages. Choose an image tool for attachments."
                },
                status_code=422,
            )
        try:
            previous = conversation.context(history)
        except ValueError:
            return JSONResponse(
                {"error": "Use up to four question and answer pairs for history."},
                status_code=422,
            )
        return await run_in_threadpool(chat_response, query, previous, t0)
    if not first_image and second_image:
        return JSONResponse({"error": "Provide the first image."}, status_code=422)
    if (
        task not in {"auto", "scene"}
        and task not in METHODS
        and task not in TOOL_EXAMPLES
    ):
        return JSONResponse({"error": "Unknown analysis tool."}, status_code=422)
    uploads = [upload for upload in (first_image, second_image) if upload is not None]
    modalities = [first_modality.strip()] + (
        [second_modality.strip()] if second_image is not None else []
    )
    try:
        box = parse_region(region) if region is not None else None
    except ValueError:
        return JSONResponse(
            {"error": "Select a valid rectangle inside the image."}, status_code=422
        )
    return await run_in_threadpool(
        locked_analyze, task, query, uploads, modalities, t0, box
    )


def chat_response(query, history, t0):
    try:
        with _INFERENCE_LOCK:
            answer, model = conversation.reply(query, history)
    except ImportError:
        return JSONResponse(
            {"error": "Install requirements-chat.txt to enable open-ended local chat."},
            status_code=503,
        )
    except (OSError, ValueError, RuntimeError):
        logger.exception("Chat model failed")
        return JSONResponse(
            {
                "error": "Chat could not start. Check the model files or try a shorter message."
            },
            status_code=503,
        )
    trace = make_trace(
        "chat",
        model,
        0,
        None,
        "passed",
        answer,
        {},
        "manual",
        query=query,
        latency_ms=(perf_counter() - t0) * 1000,
    )
    trace["context_turns_supplied"] = len(history)
    if model == conversation.MODEL:
        trace["model_revision"] = conversation.REVISION
    return JSONResponse(
        {
            "answer": answer,
            "status": "completed",
            "query": query,
            "model_used": model,
            "inputs": [],
            "used_images": [],
            "trace": trace,
            "confidence": None,
            "evidence_image": None,
            "confidence_definition": "Text conversation. No image inference or accuracy score.",
        }
    )


def locked_analyze(task, query, uploads, modalities, t0, box=None):
    with _INFERENCE_LOCK:
        return analyze(task, query, uploads, modalities, t0, box)


def analyze(task, query, uploads, modalities, t0, box=None):
    files: list[NamedBytesIO] = []
    contents: list[bytes] = []
    for upload in uploads:
        content = upload.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            return JSONResponse({"error": "File exceeds 25 MiB."}, status_code=413)
        contents.append(content)
        files.append(NamedBytesIO(content, upload.filename or "image"))
    subject = (
        scenes.scene_subject(query) if task == "auto" and len(files) == 1 else None
    )
    if subject:
        route = Route("scene", 1.0, {"scene": 1.0}, "explicit-specialist")
    else:
        route = route_query(query) if task == "auto" else Route(task, 1.0, {}, "manual")
    # Prefer the domain classifier for broad scene requests when its dependencies
    # are present. Explicit tool selection and specific VQA prompts take priority.
    if (
        task == "auto"
        and scenes.is_overview(query, route)
        and not reasoning.enabled()
        and remote.available()
    ):
        route = Route("scene", 1.0, {"scene": 1.0}, "explicit-specialist")
    validation = validate_inputs(files, route.task, modalities)
    if not validation.ok:
        return JSONResponse({"error": validation.message}, status_code=422)

    originals = files
    selection = None
    if box is not None:
        if len(files) != 1 or modalities[0].lower() != "optical":
            return JSONResponse(
                {"error": "Focus supports one optical image."}, status_code=422
            )
        try:
            content, pixels = crop(contents[0], files[0].name, box)
        except (ValueError, OSError):
            return JSONResponse(
                {"error": "Choose an area at least 8 pixels wide and high."},
                status_code=422,
            )
        contents = [content]
        files = [NamedBytesIO(content, "focus.png")]
        selection = {"normalized_xyxy": box, "source_xyxy": pixels}
    target = None
    model_prompt = None
    warnings = list(validation.warnings)
    try:
        if route.task in METHODS:
            result = measure(route.task, files, modalities)
            model_used = METHODS[route.task]
        elif route.task == "scene":
            result = scenes.scene_report(
                load_rgb(contents[0], files[0].name), download=True, subject=subject
            )
            target = subject
            model_used = result.get("scene_model")
            if result.get("scene_fallback"):
                warnings.append(
                    "The fine-tuned scene model was unavailable. RemoteCLIP supplied this ranking instead."
                )
        elif reasoning.enabled() and (
            route.task == "vqa"
            or (task == "auto" and route.task in {"captioning", "change_detection"})
        ):
            model_prompt = query
            result = reasoning.answer(files, query)
            model_used = reasoning.MODEL
        elif route.task == "vqa":
            question = canonical_question(query)
            model_prompt = question.model_prompt
            result = answer_question(contents[0], files[0].name, model_prompt)
            model_used = get_active_blip_vqa_model_id()
            result["short_answer"] = result["answer"]
            if result.get("scene_context"):
                short = result["answer"].strip()
                result["answer"] = (
                    f"BLIP suggests “{short.rstrip('.')}”.\n"
                    f"Across the wider scene, the separate land-use model found the following. {result['scene_context']}"
                )
                warnings.append(
                    "The token score applies only to the short visual answer."
                )
            if result.get("context_unavailable"):
                warnings.append(
                    "The scene ranking could not load. The response uses the visual question model alone."
                )
            if question.answer_type == "count":
                warnings.append(
                    "The model estimates counts directly. It does not detect and count individual objects. Use Focus area to check smaller sections."
                )
            warnings.append(
                "VQA token likelihood is not answer accuracy; verify findings against the image."
            )
            if model_used == "Salesforce/blip-vqa-base":
                warnings.append(
                    "The fine-tuned satellite VQA checkpoint is not loaded; using the general-image model."
                )
            if not answer_matches_type(result["answer"], question.answer_type):
                result = dict(result)
                result["answer"] = (
                    "The model could not give a direct "
                    + (
                        "yes/no answer."
                        if question.answer_type == "presence"
                        else "numeric count."
                        if question.answer_type == "count"
                        else "rural/urban classification."
                        if question.answer_type == "rural_urban"
                        else "answer."
                    )
                    + " No result can be verified for this question."
                )
                result["confidence"] = None
                result["confidence_definition"] = (
                    "No usable answer was generated; no answer score reported."
                )
                result["answer_status"] = "uncertain"
                warnings.append(
                    "The generated response did not match the requested answer type."
                )
            elif not result.get("scene_context") and (
                question.answer_type == "count" or len(result["answer"].split()) <= 3
            ):
                result["answer"] = short_answer(question, result["short_answer"])
        elif route.task == "captioning":
            result = caption_image(contents[0], files[0].name)
            model_used = "Salesforce/blip-image-captioning-base"
        elif route.task == "grounding":
            result = ground_query(contents[0], files[0].name, query)
            model_used = "openai/clip-vit-base-patch32 · zero-shot patch similarity"
        elif route.task == "change_detection":
            if task == "auto" and remote.available():
                target = scenes.change_target(query)
            if target:
                result = scenes.targeted_change(files, target)
                model_used = remote.MODEL
            else:
                result = compare_changes(
                    contents[0], files[0].name, contents[1], files[1].name
                )
                model_used = "openai/clip-vit-base-patch32 · feature difference"
        else:
            result = fuse_optical_sar(
                contents[0], files[0].name, contents[1], files[1].name, modalities
            )
            model_used = "BigEarthNet optical-SAR fusion checkpoint"
    except ImportError:
        return JSONResponse(
            {
                "error": "AI dependencies are not installed. Run: pip install -r requirements-ai.txt"
            },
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
            {
                "error": "Unable to process this input. Check image dimensions and question length."
            },
            status_code=422,
        )
    except Exception:
        logger.exception("Analysis failed")
        return JSONResponse(
            {"error": "Analysis failed. Check the server log for details."},
            status_code=500,
        )

    if (
        model_used != reasoning.MODEL
        and not target
        and route.task in {"captioning", "change_detection", "optical_sar"}
    ):
        warnings.append(
            "This specialist is not question-conditioned; the result describes the scene or pair, not a targeted question."
        )
    status = result.get("status", "completed")
    if status == "blocked":
        model_used = None
    inputs = [
        {"index": i, "name": Path(f.name).name, "modality": modalities[i]}
        for i, f in enumerate(originals)
    ]
    trace = make_trace(
        route.task,
        model_used,
        len(files),
        None if route.method == "manual" else route.confidence,
        "passed",
        result["answer"],
        route.scores,
        route.method,
        warnings=warnings,
        query=query,
        inputs=inputs,
        status=status,
        latency_ms=(perf_counter() - t0) * 1000,
    )
    if selection:
        trace["region"] = selection
    if result.get("scene_context"):
        trace["context_model"] = result["scene_model"]
        trace["context_revision"] = (
            landuse.REVISION
            if result["scene_model"] == landuse.MODEL
            else remote.REVISION
        )
    if model_used == landuse.MODEL:
        trace["model_revision"] = landuse.REVISION
    if model_used == remote.MODEL:
        trace["model_revision"] = remote.REVISION
    if target:
        trace["target"] = target
    if model_prompt is not None:
        trace["model_prompt"] = model_prompt
    trace["modalities"] = modalities
    trace["tool_confidence"] = result.get("confidence")
    trace["tool_confidence_definition"] = result.get("confidence_definition")
    report = {key: value for key, value in result.items() if key != "evidence_image"}
    report.update(
        {
            key: trace[key]
            for key in ("status", "query", "inputs", "used_images", "model_used")
        }
    )
    report["trace"] = trace
    report["evidence_image"] = _image_data_url(result.get("evidence_image"))
    return JSONResponse(report)


app.mount("/samples", StaticFiles(directory=ROOT / "samples"), name="samples")
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
