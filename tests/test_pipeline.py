"""Pipeline tests split between offline-safe checks and model integration tests."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent import router
from agent.router import Route
from backend import main as backend_main


def _install_mock_blip_loaders(monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, str, dict[str, Any]]]) -> None:
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeModel:
        def to(self, _device: str) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeProcessor":
            calls.append(("processor", model_id, kwargs))
            return cls()

    class FakeVQA:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeModel:
            calls.append(("vqa", model_id, kwargs))
            return FakeModel()

    class FakeCaption:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeModel:
            calls.append(("caption", model_id, kwargs))
            return FakeModel()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            BlipProcessor=FakeProcessor,
            BlipForQuestionAnswering=FakeVQA,
            BlipForConditionalGeneration=FakeCaption,
        ),
    )


def test_model_cache_prefers_local_rsvqa_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from agent.tools import model_cache

    checkpoint = tmp_path / "blip_vqa_rsvqa"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"mock checkpoint")
    (checkpoint / "val_split.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(model_cache, "BLIP_VQA_RSVQA_DIR", checkpoint)
    monkeypatch.setattr(model_cache, "BLIP_VQA_LORA_DIR", tmp_path / "no-lora")
    monkeypatch.setattr(model_cache, "_active_vqa_model_id", model_cache.BLIP_VQA_BASE_ID)
    calls: list[tuple[str, str, dict[str, Any]]] = []
    _install_mock_blip_loaders(monkeypatch, calls)
    model_cache.load_blip_models.cache_clear()
    try:
        model_cache.load_blip_models()
        model_cache.load_blip_models()
    finally:
        model_cache.load_blip_models.cache_clear()

    vqa_loads = [call for call in calls if call[0] == "vqa"]
    assert vqa_loads == [("vqa", str(checkpoint), {"local_files_only": True, "trust_remote_code": False})]
    assert {call[0] for call in calls} == {"processor", "vqa", "caption"}
    assert len(calls) == 3
    assert model_cache.get_active_blip_vqa_model_id() == model_cache.BLIP_VQA_RSVQA_MODEL_ID


def test_model_cache_falls_back_to_base_when_rsvqa_checkpoint_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from agent.tools import model_cache

    monkeypatch.setattr(model_cache, "BLIP_VQA_RSVQA_DIR", tmp_path / "not-installed")
    monkeypatch.setattr(model_cache, "BLIP_VQA_LORA_DIR", tmp_path / "no-lora")
    monkeypatch.setattr(model_cache, "_active_vqa_model_id", "stale-model-id")
    calls: list[tuple[str, str, dict[str, Any]]] = []
    _install_mock_blip_loaders(monkeypatch, calls)
    model_cache.load_blip_models.cache_clear()
    try:
        model_cache.load_blip_models()
    finally:
        model_cache.load_blip_models.cache_clear()

    assert [call for call in calls if call[0] == "vqa"] == [
        ("vqa", model_cache.BLIP_VQA_BASE_ID, {"trust_remote_code": False})
    ]
    assert model_cache.get_active_blip_vqa_model_id() == model_cache.BLIP_VQA_BASE_ID


def test_model_cache_handles_incomplete_and_corrupt_rsvqa_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from agent.tools import model_cache

    incomplete = tmp_path / "incomplete_rsvqa"
    incomplete.mkdir()
    (incomplete / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(model_cache, "BLIP_VQA_RSVQA_DIR", incomplete)
    monkeypatch.setattr(model_cache, "BLIP_VQA_LORA_DIR", tmp_path / "no-lora")
    monkeypatch.setattr(model_cache, "_active_vqa_model_id", "stale")
    calls: list[tuple[str, str, dict[str, Any]]] = []
    _install_mock_blip_loaders(monkeypatch, calls)
    model_cache.load_blip_models.cache_clear()
    try:
        model_cache.load_blip_models()
    finally:
        model_cache.load_blip_models.cache_clear()
    assert model_cache.get_active_blip_vqa_model_id() == model_cache.BLIP_VQA_BASE_ID

    corrupt = tmp_path / "corrupt_rsvqa"
    corrupt.mkdir()
    (corrupt / "config.json").write_text("{}", encoding="utf-8")
    (corrupt / "model.safetensors").write_bytes(b"corrupt")
    monkeypatch.setattr(model_cache, "BLIP_VQA_RSVQA_DIR", corrupt)
    monkeypatch.setattr(model_cache, "_active_vqa_model_id", "stale")

    calls_corrupt: list[tuple[str, str, dict[str, Any]]] = []
    _install_mock_blip_loaders(monkeypatch, calls_corrupt)
    orig_vqa = sys.modules["transformers"].BlipForQuestionAnswering

    class CorruptLocalVQA:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> Any:
            if model_id == str(corrupt):
                raise OSError("corrupt safetensors")
            return orig_vqa.from_pretrained(model_id, **kwargs)

    sys.modules["transformers"].BlipForQuestionAnswering = CorruptLocalVQA
    model_cache.load_blip_models.cache_clear()
    try:
        with pytest.warns(RuntimeWarning, match="falling back"):
            model_cache.load_blip_models()
    finally:
        model_cache.load_blip_models.cache_clear()
    assert model_cache.get_active_blip_vqa_model_id() == model_cache.BLIP_VQA_BASE_ID


def test_trace_logger_reports_active_vqa_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import trace_logger

    monkeypatch.setattr(trace_logger, "get_active_blip_vqa_model_id", lambda: "models/blip_vqa_rsvqa")
    active = trace_logger.make_trace("vqa", None, 1, 0.9, "passed", "yes", {"vqa": 0.9}, "manual")
    assert active["model_used"] == "models/blip_vqa_rsvqa"

    monkeypatch.setattr(trace_logger, "get_active_blip_vqa_model_id", lambda: "Salesforce/blip-vqa-base")
    base = trace_logger.make_trace("vqa", None, 1, 0.9, "passed", "yes", {"vqa": 0.9}, "manual")
    assert base["model_used"] == "Salesforce/blip-vqa-base"

    blocked = trace_logger.make_trace(
        "vqa", None, 0, None, "failed", "missing", {}, "manual", status="blocked"
    )
    assert blocked["model_used"] is None


def test_fusion_loads_per_class_thresholds_and_falls_back(tmp_path: Path) -> None:
    from agent.tools.paired_image import load_per_class_thresholds, run_optical_sar_fusion

    classes = ["Arable land", "Inland waters", "Urban fabric"]
    defaults, loaded = load_per_class_thresholds(
        classes, default_threshold=0.5, metrics_path=tmp_path / "missing.json"
    )
    assert loaded is False
    assert defaults == {name: 0.5 for name in classes}

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    defaults, loaded = load_per_class_thresholds(classes, metrics_path=bad_json)
    assert loaded is False
    assert defaults == {name: 0.5 for name in classes}

    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(
        json.dumps(
            {
                "per_class_thresholds": {
                    "Arable land": 0.65,
                    "Inland waters": 0.30,
                    "Urban fabric": 1.5,  # invalid; falls back to 0.5
                }
            }
        ),
        encoding="utf-8",
    )
    resolved, loaded = load_per_class_thresholds(classes, metrics_path=metrics_file)
    assert loaded is True
    assert resolved == {"Arable land": 0.65, "Inland waters": 0.30, "Urban fabric": 0.5}

    torch = pytest.importorskip("torch")

    class FakeFusionModel:
        def __call__(self, _opt: Any, _sar: Any) -> Any:
            # Sigmoid probs: ~0.60, ~0.35, ~0.40
            return torch.logit(torch.tensor([[0.60, 0.35, 0.40]]))

    img = png_bytes((16, 16))
    result = run_optical_sar_fusion(
        img,
        "opt.png",
        img,
        "sar.png",
        ["Optical", "SAR"],
        metrics_path=metrics_file,
        _model_bundle=(FakeFusionModel(), classes, 0.5, "cpu"),
    )
    assert {"answer", "evidence_image", "confidence", "confidence_definition"} <= result.keys()
    assert isinstance(result["evidence_image"], Image.Image)
    assert result["confidence"] == pytest.approx(0.60, abs=1e-4)
    # Only Inland waters (0.35 >= 0.30) passes its per-class threshold;
    # Arable land (0.60 < 0.65) and Urban fabric (0.40 < 0.50) do not.
    assert "Inland waters" in result["answer"]
    assert "Arable land" not in result["answer"]
    assert "Urban fabric" not in result["answer"]

    fallback_result = run_optical_sar_fusion(
        img,
        "opt.png",
        img,
        "sar.png",
        ["Optical", "SAR"],
        metrics_path=tmp_path / "absent.json",
        _model_bundle=(FakeFusionModel(), classes, 0.5, "cpu"),
    )
    assert "Arable land" in fallback_result["answer"]
    assert "Inland waters" not in fallback_result["answer"]
    assert fallback_result["thresholds_source"] == "default"


def test_tune_per_class_thresholds_preserves_precision() -> None:
    np = pytest.importorskip("numpy")
    from scripts.evaluate_benchmarks import tune_per_class_thresholds

    # Class 0 has a clear recall win at ~0.35 with 100% precision.
    # Class 1 is cleanly separated at ~0.65 to eliminate a false positive at 0.55.
    probs = np.array(
        [
            [0.36, 0.80],
            [0.38, 0.78],
            [0.37, 0.75],
            [0.62, 0.55],
            [0.70, 0.20],
            [0.10, 0.15],
            [0.12, 0.10],
            [0.08, 0.12],
            [0.05, 0.08],
            [0.09, 0.05],
        ],
        dtype=np.float32,
    )
    targets = np.array(
        [
            [1, 1],
            [1, 1],
            [1, 1],
            [1, 0],
            [1, 0],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
        ],
        dtype=np.float32,
    )
    tuning = tune_per_class_thresholds(probs, targets, ["Class A", "Class B"], min_positives=3)
    base = tuning["baseline_val"]
    tuned = tuning["tuned_val"]
    assert tuned["micro_f1"] > base["micro_f1"]
    assert tuned["macro_f1"] > base["macro_f1"]
    assert tuned["exact_match_accuracy"] > base["exact_match_accuracy"]
    assert tuned["micro_precision"] >= base["micro_precision"]
    assert tuned["macro_precision"] >= base["macro_precision"]


@pytest.fixture
def client() -> TestClient:
    return TestClient(backend_main.app)


def png_bytes(size: tuple[int, int] = (16, 16), color: tuple[int, int, int] = (40, 110, 70)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def pin_route(monkeypatch: pytest.MonkeyPatch, task: str) -> Route:
    route = Route(task, 0.93, {task: 0.93}, "test-router")
    monkeypatch.setattr(backend_main, "route_query", lambda _query: route)
    return route


def assert_clean_error(response: Any, expected_status: int, expected_text: str) -> None:
    assert response.status_code == expected_status
    assert response.status_code != 500
    payload = response.json()
    assert isinstance(payload.get("error"), str)
    assert expected_text.lower() in payload["error"].lower()


# Five realistic prompts per tool. Hugging Face is kept offline: the suite uses
# a locally cached MiniLM model if available and otherwise exercises fallback.
ROUTER_PROMPTS = [
    ("What is visible in this image?", "vqa"),
    ("How many buildings are in this image?", "vqa"),
    ("Is there a road near this river?", "vqa"),
    ("Identify the main crop in these fields.", "vqa"),
    ("Which land cover dominates this scene?", "vqa"),
    ("Highlight the flooded area.", "grounding"),
    ("Locate the river in this scene.", "grounding"),
    ("Point out the forest area.", "grounding"),
    ("Mark the roads in the image.", "grounding"),
    ("Draw a box around the bridge.", "grounding"),
    ("Describe this satellite image.", "captioning"),
    ("Summarize the visible landscape.", "captioning"),
    ("Write a caption for this aerial view.", "captioning"),
    ("Give an overview of the scene.", "captioning"),
    ("Provide a description of the main features.", "captioning"),
    ("What changed between these images?", "change_detection"),
    ("Compare the two dates.", "change_detection"),
    ("What happened before and after the event?", "change_detection"),
    ("Show the differences in these satellite images.", "change_detection"),
    ("Find areas with new construction.", "change_detection"),
    ("Use optical and SAR together.", "optical_sar"),
    ("Fuse the optical and radar images.", "optical_sar"),
    ("Combine both sensors for land-cover mapping.", "optical_sar"),
    ("Run joint analysis on optical and SAR data.", "optical_sar"),
    ("Merge multispectral and SAR inputs.", "optical_sar"),
]


def test_router_25_prompt_suite_has_at_least_90_percent_accuracy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    router._semantic_model.cache_clear()
    router._example_embeddings.cache_clear()
    try:
        correct = sum(router.route_query(prompt).task == expected for prompt, expected in ROUTER_PROMPTS)
    finally:
        router._semantic_model.cache_clear()
        router._example_embeddings.cache_clear()

    assert len(ROUTER_PROMPTS) == 25
    assert correct / len(ROUTER_PROMPTS) >= 0.90


def test_router_uses_keyword_fallback_when_minilm_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(router, "_semantic_model", lambda: None)
    monkeypatch.setattr(router, "_example_embeddings", lambda: None)

    result = router.route_query("Describe this image")

    assert result.task == "captioning"
    assert result.method == "keyword-fallback"


def test_router_falls_back_when_minilm_encoding_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class OfflineModel:
        def encode(self, *_args: Any, **_kwargs: Any) -> Any:
            raise OSError("model files are unavailable offline")

    monkeypatch.setattr(router, "_semantic_model", lambda: OfflineModel())
    monkeypatch.setattr(router, "_example_embeddings", lambda: {})

    result = router.route_query("Describe this image")

    assert result.task == "captioning"
    assert result.method == "keyword-fallback"


def test_health_endpoint_returns_200(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_frontend_root_serves_html(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "TerraVise" in response.text


def test_empty_prompt_returns_clean_error(client: TestClient) -> None:
    response = client.post("/api/ask", data={"query": "   "})

    assert_clean_error(response, 400, "enter a question")


@pytest.mark.parametrize(
    "filename,mime_type,content,expected_text",
    [
        pytest.param("notes.txt", "text/plain", b"not an image", "unsupported file type", id="txt"),
        pytest.param("report.pdf", "application/pdf", b"%PDF-1.4", "unsupported file type", id="pdf"),
        pytest.param("scene.bmp", "image/bmp", b"bmp bytes", "unsupported file type", id="bmp"),
        pytest.param("empty.png", "image/png", b"", "could not be opened as a valid image", id="empty-png"),
        pytest.param("broken.png", "image/png", b"not a png", "could not be opened as a valid image", id="corrupt-png"),
    ],
)
def test_invalid_or_corrupt_upload_returns_clean_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    mime_type: str,
    content: bytes,
    expected_text: str,
) -> None:
    pin_route(monkeypatch, "vqa")
    response = client.post(
        "/api/ask",
        data={"query": "What is visible?"},
        files={"image1": (filename, content, mime_type)},
    )

    assert_clean_error(response, 422, expected_text)


def test_missing_image_for_single_image_task_returns_clean_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin_route(monkeypatch, "vqa")
    response = client.post("/api/ask", data={"query": "What is visible?"})

    assert_clean_error(response, 422, "upload at least one image")


def test_corrupt_geotiff_returns_clean_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("rasterio")
    pin_route(monkeypatch, "vqa")
    response = client.post(
        "/api/ask",
        data={"query": "What is visible?"},
        files={"image1": ("broken.tif", b"not a GeoTIFF", "image/tiff")},
    )

    assert_clean_error(response, 422, "could not be opened as a valid geotiff")


def test_one_image_change_detection_returns_clean_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin_route(monkeypatch, "change_detection")
    response = client.post(
        "/api/ask",
        data={"query": "What changed between these images?"},
        files={"image1": ("first.png", png_bytes(), "image/png")},
    )

    assert_clean_error(response, 422, "requires 2 images")


def test_missing_sar_tags_return_clean_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin_route(monkeypatch, "optical_sar")
    response = client.post(
        "/api/ask",
        data={"query": "Fuse optical and SAR images", "modality1": "Optical", "modality2": "Optical"},
        files={
            "image1": ("optical.png", png_bytes(), "image/png"),
            "image2": ("second.png", png_bytes(), "image/png"),
        },
    )

    assert_clean_error(response, 422, "optical-sar fusion requires")


MOCKED_DISPATCH_CASES = [
    pytest.param("vqa", "What is visible?", "answer_question", "models/blip_vqa_rsvqa", 1, id="vqa"),
    pytest.param("captioning", "Describe this image", "caption_image", "Salesforce/blip-image-captioning-base", 1, id="captioning"),
    pytest.param("grounding", "Highlight the river", "ground_query", "openai/clip-vit-base-patch32 · zero-shot patch similarity", 1, id="grounding"),
    pytest.param("change_detection", "What changed between these images?", "compare_changes", "openai/clip-vit-base-patch32 · feature difference", 2, id="change-detection"),
    pytest.param("optical_sar", "Fuse optical and SAR images", "fuse_optical_sar", "BigEarthNet optical-SAR fusion checkpoint", 2, id="optical-sar"),
]


@pytest.mark.parametrize(
    "task,query,function_name,expected_model,image_count",
    MOCKED_DISPATCH_CASES,
)
def test_mocked_dispatch_returns_contract_trace_and_json_report(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    query: str,
    function_name: str,
    expected_model: str,
    image_count: int,
) -> None:
    route = pin_route(monkeypatch, task)
    if task == "vqa":
        monkeypatch.setattr(backend_main, "get_active_blip_vqa_model_id", lambda: expected_model)
    tool_result = {
        "answer": f"Mock answer for {task}",
        "evidence_image": Image.new("RGB", (4, 4), (10, 20, 30)),
        "confidence": 0.81,
        "confidence_definition": "Mock confidence from the test tool.",
    }
    dispatch = Mock(return_value=tool_result)
    monkeypatch.setattr(backend_main, function_name, dispatch)

    sizes = [(16, 16), (24, 20)] if task == "change_detection" else [(16, 16)] * image_count
    files = {
        f"image{index + 1}": (
            f"image{index + 1}.png",
            png_bytes(size=size),
            "image/png",
        )
        for index, size in enumerate(sizes)
    }
    data = {"query": query}
    if task == "optical_sar":
        data.update({"modality1": "Optical", "modality2": "SAR"})

    response = client.post("/api/ask", data=data, files=files)

    assert response.status_code == 200
    dispatch.assert_called_once()
    report = response.json()
    encoded_report = json.dumps(report)
    assert json.loads(encoded_report)["answer"] == tool_result["answer"]
    assert report["confidence"] == tool_result["confidence"]
    assert report["confidence_definition"] == tool_result["confidence_definition"]
    assert report["evidence_image"].startswith("data:image/png;base64,")

    trace = report["trace"]
    assert trace["task_detected"] == task
    assert trace["router_confidence"] == route.confidence
    assert trace["model_used"] == expected_model
    assert trace["input_images"] == image_count
    assert trace["validation_status"] == "passed"
    assert isinstance(trace["warnings"], list)
    assert isinstance(trace["latency_ms"], (int, float))
    assert trace["latency_ms"] >= 0
    if task == "change_detection":
        assert any("different dimensions" in warning for warning in trace["warnings"])


def test_caption_wrapper_returns_token_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.tools import single_image

    model = Mock()
    model.parameters.return_value = iter([Mock(device="cpu")])
    processor = Mock()
    monkeypatch.setattr(single_image, "load_blip_models", lambda: (processor, None, model))
    monkeypatch.setattr(
        single_image,
        "_generate_with_token_confidence",
        lambda *_args, **_kwargs: ("Mock caption", 0.73),
    )

    result = single_image.caption_image(png_bytes(), "sample.png")

    assert result["answer"] == "Mock caption"
    assert result["confidence"] == 0.73
    assert isinstance(result["evidence_image"], Image.Image)
    assert "token" in result["confidence_definition"].lower()


@pytest.mark.integration
@pytest.mark.parametrize("tool_name", ["vqa", "captioning", "grounding", "change_detection"])
def test_real_tools_return_four_key_contract_with_honest_confidence(tool_name: str) -> None:
    from agent.tools import paired_image, single_image

    image = png_bytes(size=(64, 64))
    if tool_name == "vqa":
        result = single_image.answer_question(image, "sample.png", "What is in this image?")
    elif tool_name == "captioning":
        result = single_image.caption_image(image, "sample.png")
    elif tool_name == "grounding":
        result = single_image.ground_query(image, "sample.png", "water")
    else:
        result = paired_image.compare_changes(image, "before.png", image, "after.png")

    assert {"answer", "evidence_image", "confidence", "confidence_definition"} <= result.keys()
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0
    if tool_name == "captioning":
        assert "token" in result["confidence_definition"].lower()


@pytest.mark.integration
def test_missing_optical_sar_checkpoint_returns_clear_setup_message() -> None:
    from agent.tools.paired_image import fuse_optical_sar

    checkpoint = Path(__file__).resolve().parents[1] / "models" / "optical_sar_fusion.pt"
    if checkpoint.exists():
        pytest.skip("A trained Optical-SAR checkpoint is present; missing-checkpoint behavior does not apply.")

    image = png_bytes(size=(32, 32))
    result = fuse_optical_sar(
        image,
        "optical.png",
        image,
        "sar.png",
        ["Optical", "SAR"],
    )

    assert {"answer", "evidence_image", "confidence", "confidence_definition"} <= result.keys()
    assert isinstance(result["confidence"], float)
    assert result["confidence"] == 0.0
    assert result["evidence_image"] is None
    message = result["answer"].lower()
    assert "optical" in message and "checkpoint" in message
    assert "train" in message or "place" in message
    assert "missing" in result["confidence_definition"].lower()
