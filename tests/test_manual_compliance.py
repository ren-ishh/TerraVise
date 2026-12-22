"""Offline regression tests for manual-compliance and safety fixes.

No model/dataset downloads: semantic/CLIP/BLIP objects are faked, and the
integration marker remains deselected by default (see pytest.ini).
"""

from __future__ import annotations

import json
import logging
import sys
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent import router, validation
from agent.router import Route
from agent.trace_logger import make_trace
from agent.validation import validate_inputs
from backend import main as backend_main

REPO_ROOT = Path(__file__).resolve().parents[1]


class NamedBytesIO(BytesIO):
    def __init__(self, content: bytes, name: str):
        super().__init__(content)
        self.name = name


def png_bytes(size: tuple[int, int] = (16, 16)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (40, 110, 70)).save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg_bytes(size: tuple[int, int] = (16, 16)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (40, 110, 70)).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def client() -> TestClient:
    return TestClient(backend_main.app)


def pin_route(monkeypatch: pytest.MonkeyPatch, task: str) -> Route:
    route = Route(task, 0.9, {task: 0.9}, "test-router")
    monkeypatch.setattr(backend_main, "route_query", lambda _query: route)
    return route


# ---------------------------------------------------------------- router


def test_router_keyword_boosts_use_word_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(router, "_semantic_model", lambda: None)
    monkeypatch.setattr(router, "_example_embeddings", lambda: None)

    # "sar" inside "sardines" and "where" inside "elsewhere" must not boost.
    result = router.route_query("Are sardines visible elsewhere in this image?")
    assert result.task != "optical_sar"
    assert result.scores["optical_sar"] == 0.0
    assert result.scores["grounding"] == 0.0

    # Whole-word modality language still routes to fusion.
    fused = router.route_query("Fuse the optical and SAR images")
    assert fused.task == "optical_sar"
    assert 0.0 <= fused.confidence <= 1.0


def test_router_falls_back_when_example_embeddings_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom() -> Any:
        raise OSError("embedding files are corrupt")

    monkeypatch.setattr(router, "_semantic_model", lambda: object())
    monkeypatch.setattr(router, "_example_embeddings", boom)

    result = router.route_query("Describe this image")
    assert result.task == "captioning"
    assert result.method == "keyword-fallback"


def test_router_clamps_negative_cosine_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModel:
        def encode(self, *_args: Any, **_kwargs: Any) -> np.ndarray:
            return np.array([1.0, 0.0])

    embeddings = {
        task: np.array([[-1.0, 0.0], [-0.5, 0.5]])
        for task in router.TOOL_EXAMPLES
    }
    monkeypatch.setattr(router, "_semantic_model", lambda: FakeModel())
    monkeypatch.setattr(router, "_example_embeddings", lambda: embeddings)

    result = router.route_query("anything")
    assert result.method == "sentence-transformers/all-MiniLM-L6-v2"
    assert result.confidence == 0.0
    assert all(0.0 <= score <= 1.0 for score in result.scores.values())


# ------------------------------------------------------------ validation


def test_validation_exact_counts_and_unknown_task() -> None:
    one = [NamedBytesIO(png_bytes(), "a.png")]
    two = one + [NamedBytesIO(png_bytes(), "b.png")]

    assert validate_inputs(one, "vqa", ["Optical"]).ok
    assert not validate_inputs(two, "vqa", ["Optical", "Optical"]).ok
    assert not validate_inputs(one, "captioning", ["Optical", "Optical"]).ok
    assert not validate_inputs(two + one, "change_detection", ["Optical"] * 3).ok
    unknown = validate_inputs(one, "segment_everything", ["Optical"])
    assert not unknown.ok
    assert "unsupported" in unknown.message.lower()


def test_validation_modality_labels() -> None:
    two = [NamedBytesIO(png_bytes(), "a.png"), NamedBytesIO(png_bytes(), "b.png")]
    assert validate_inputs(two, "optical_sar", ["SAR", "Optical"]).ok
    assert not validate_inputs(two, "optical_sar", ["Optical", "Optical"]).ok
    assert not validate_inputs(two, "optical_sar", ["Optical"]).ok
    assert not validate_inputs(two, "change_detection", ["Optical", "Radar"]).ok
    assert not validate_inputs(two[:1], "vqa", ["Optical", "SAR"]).ok


def test_validation_format_must_match_extension() -> None:
    png_as_jpg = validate_inputs([NamedBytesIO(png_bytes(), "scene.jpg")], "vqa", ["Optical"])
    assert not png_as_jpg.ok
    assert "does not match" in png_as_jpg.message

    jpeg_as_png = validate_inputs([NamedBytesIO(jpeg_bytes(), "scene.png")], "vqa", ["Optical"])
    assert not jpeg_as_png.ok

    png_as_tif = validate_inputs([NamedBytesIO(png_bytes(), "scene.tif")], "vqa", ["Optical"])
    assert not png_as_tif.ok


def test_validation_geotiff_sanity_and_band_limit(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")

    def geotiff_bytes(count: int) -> bytes:
        path = tmp_path / f"scene_{count}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", width=4, height=4, count=count, dtype="uint8"
        ) as dataset:
            dataset.write(np.zeros((count, 4, 4), dtype=np.uint8))
        return path.read_bytes()

    assert validate_inputs(
        [NamedBytesIO(geotiff_bytes(3), "scene.tif")], "vqa", ["Optical"]
    ).ok
    too_many_bands = validate_inputs(
        [NamedBytesIO(geotiff_bytes(validation.MAX_IMAGE_BANDS + 1), "scene.tif")],
        "vqa",
        ["Optical"],
    )
    assert not too_many_bands.ok
    assert "too large" in too_many_bands.message.lower()


def test_validation_pixel_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validation, "MAX_IMAGE_PIXELS", 100)
    # check_image_dimensions reads the preprocessing constants; patch there too.
    from preprocessing import image_io

    monkeypatch.setattr(image_io, "MAX_IMAGE_PIXELS", 100)
    result = validate_inputs(
        [NamedBytesIO(png_bytes((16, 16)), "scene.png")], "vqa", ["Optical"]
    )
    assert not result.ok
    assert "too large" in result.message.lower()


# --------------------------------------------------------------- backend


def test_health_reports_capability_flags(client: TestClient) -> None:
    payload = client.get("/api/health").json()
    assert payload["status"] == "ok"
    assert set(payload["capabilities"]) >= {
        "vqa",
        "captioning",
        "grounding",
        "change_detection",
        "optical_sar",
        "semantic_router",
        "geotiff",
    }
    assert all(isinstance(value, bool) for value in payload["capabilities"].values())
    assert set(payload["models"]) == {
        "blip_vqa_local_checkpoint",
        "blip_vqa_lora_adapter",
        "optical_sar_fusion_checkpoint",
    }
    if not payload["models"]["optical_sar_fusion_checkpoint"]:
        assert payload["capabilities"]["optical_sar"] is False


def test_backend_query_and_upload_caps(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin_route(monkeypatch, "vqa")
    long_query = client.post(
        "/api/ask",
        data={"query": "x" * (backend_main.MAX_QUERY_CHARS + 1)},
        files={"image1": ("a.png", png_bytes(), "image/png")},
    )
    assert long_query.status_code == 413

    monkeypatch.setattr(backend_main, "MAX_UPLOAD_BYTES", 32)
    oversized = client.post(
        "/api/ask",
        data={"query": "What is visible?"},
        files={"image1": ("a.png", png_bytes(), "image/png")},
    )
    assert oversized.status_code == 413
    assert "MiB" in oversized.json()["error"]


def test_backend_generic_errors_are_logged_not_leaked(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pin_route(monkeypatch, "vqa")

    def explode(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("secret-internal-detail")

    monkeypatch.setattr(backend_main, "answer_question", explode)
    with caplog.at_level(logging.ERROR, logger="backend.main"):
        response = client.post(
            "/api/ask",
            data={"query": "What is visible?"},
            files={"image1": ("a.png", png_bytes(), "image/png")},
        )
    assert response.status_code == 503
    assert "secret-internal-detail" not in response.text
    assert "secret-internal-detail" in caplog.text


def test_backend_unknown_task_is_rejected_not_dispatched(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin_route(monkeypatch, "segment_everything")
    dispatch = Mock(side_effect=AssertionError("must not dispatch"))
    monkeypatch.setattr(backend_main, "fuse_optical_sar", dispatch)
    response = client.post(
        "/api/ask",
        data={"query": "Segment everything"},
        files={"image1": ("a.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 422
    dispatch.assert_not_called()


def test_backend_blocked_fusion_trace_is_truthful(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin_route(monkeypatch, "optical_sar")
    monkeypatch.setattr(
        backend_main,
        "fuse_optical_sar",
        lambda *_args, **_kwargs: {
            "answer": "Optical-SAR fusion checkpoint is not loaded yet.",
            "evidence_image": None,
            "confidence": 0.0,
            "confidence_definition": "0.0 because the checkpoint is missing.",
            "status": "blocked",
            "blocked_reason": "fusion_checkpoint_missing",
            "model_used": None,
        },
    )
    response = client.post(
        "/api/ask",
        data={
            "query": "Fuse optical and SAR images",
            "modality1": "SAR",
            "modality2": "Optical",
        },
        files={
            "image1": ("sar.png", png_bytes(), "image/png"),
            "image2": ("optical.png", png_bytes(), "image/png"),
        },
    )
    assert response.status_code == 200
    report = response.json()
    assert report["status"] == "blocked"
    assert report["model_used"] is None
    assert report["query"] == "Fuse optical and SAR images"
    assert report["inputs"] == [
        {"index": 0, "name": "sar.png", "modality": "SAR"},
        {"index": 1, "name": "optical.png", "modality": "Optical"},
    ]
    assert report["used_images"] == ["sar.png", "optical.png"]
    trace = report["trace"]
    assert trace["status"] == "blocked"
    assert trace["model_used"] is None
    assert trace["query"] == report["query"]
    assert trace["inputs"] == report["inputs"]
    assert trace["used_images"] == report["used_images"]


def test_backend_dispatch_runs_under_inference_lock(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin_route(monkeypatch, "vqa")
    observed: dict[str, bool] = {}

    def fake_answer(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        observed["locked"] = backend_main._INFERENCE_LOCK.locked()
        return {
            "answer": "A scene.",
            "evidence_image": Image.new("RGB", (4, 4)),
            "confidence": 0.5,
            "confidence_definition": "Mock.",
            "status": "completed",
        }

    monkeypatch.setattr(backend_main, "answer_question", fake_answer)
    response = client.post(
        "/api/ask",
        data={"query": "What is visible?"},
        files={"image1": ("a.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert observed["locked"] is True
    assert response.json()["trace"]["used_images"] == ["a.png"]


def test_trace_metadata_fields() -> None:
    trace = make_trace(
        "grounding",
        "clip",
        1,
        0.5,
        "passed",
        "answer",
        {"grounding": 0.5},
        "keyword-fallback",
        query="Highlight the river",
        inputs=[{"name": "scene.png", "modality": "Optical"}],
        status="completed",
        used_images=["scene.png"],
    )
    assert trace["query"] == "Highlight the river"
    assert trace["inputs"] == [{"index": 0, "name": "scene.png", "modality": "Optical"}]
    assert trace["used_images"] == ["scene.png"]
    assert trace["status"] == "completed"


# ------------------------------------------------------------- grounding


def _install_fake_clip(
    monkeypatch: pytest.MonkeyPatch,
    image_embeds: np.ndarray,
    text_embed: np.ndarray,
) -> None:
    from agent.tools import single_image

    class FakeInputs(dict):
        def to(self, _device: str) -> "FakeInputs":
            return self

    def processor(**_kwargs: Any) -> FakeInputs:
        return FakeInputs(pixel_values=None, input_ids=None, attention_mask=None)

    def model(**_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            image_embeds=image_embeds,
            text_embeds=text_embed.reshape(1, -1),
        )

    monkeypatch.setattr(single_image, "load_clip_model", lambda: (processor, model, "cpu"))


def test_grounding_backend_uses_cosine_scores_and_tiny_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.tools import single_image

    # 3 wide x 2 high with grid_size=8 -> 2 rows x 3 cols = 6 patches.
    image_embeds = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.6, 0.8],
            [0.0, -1.0],
            [0.8, 0.6],
        ]
    )
    _install_fake_clip(monkeypatch, image_embeds, np.array([1.0, 0.0]))

    result = single_image.ground_query(png_bytes((3, 2)), "tiny.png", "water", grid_size=8)

    assert result["status"] == "completed"
    assert result["grid_size"] == [2, 3]
    assert len(result["grid_scores"]) == 2
    assert all(len(row) == 3 for row in result["grid_scores"])
    # Raw cosine values, not a softmax (which would be all-positive/sum to 1).
    assert result["grid_scores"][0][2] == pytest.approx(-1.0)
    assert result["confidence"] == pytest.approx(1.0)
    assert "cosine" in result["confidence_definition"].lower()
    x1, y1, x2, y2 = result["box_xyxy"]
    assert 0 <= x1 < x2 <= 3
    assert 0 <= y1 < y2 <= 2
    assert isinstance(result["evidence_image"], Image.Image)
    assert result["evidence_image"].size == (3, 2)


def test_run_grounding_shares_cosine_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.tools import single_image

    _install_fake_clip(
        monkeypatch,
        np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        np.array([1.0, 0.0]),
    )
    result = single_image.run_grounding(
        Image.new("RGB", (2, 2)), "river", grid_size=2
    )
    assert result["confidence"] == pytest.approx(1.0)
    assert result["grid_scores"] == [[0.0, 1.0], [0.0, 0.0]]
    assert result["evidence_image"].startswith("data:image/png;base64,")


# ------------------------------------------------- checkpoint / adapters


def _fake_tensor() -> SimpleNamespace:
    return SimpleNamespace(shape=(2, 2), dtype="float32")


def _valid_checkpoint() -> dict[str, Any]:
    return {
        "model_state_dict": {"classifier.0.weight": _fake_tensor()},
        "clip_model_name": "openai/clip-vit-base-patch32",
        "clip_vision_config": {
            "hidden_size": 768,
            "num_attention_heads": 12,
            "model_type": "clip_vision_model",
            "_name_or_path": "openai/clip-vit-base-patch32",
        },
        "class_names": ["Urban fabric", "Inland waters"],
        "hidden_dim": 512,
        "dropout": 0.2,
        "threshold": 0.5,
        "metrics": {"micro_f1": 0.5},
        "training_config": {"epochs": 8},
    }


def test_fusion_checkpoint_schema_and_allowlist() -> None:
    from agent.tools.paired_image import validate_fusion_checkpoint

    validated = validate_fusion_checkpoint(_valid_checkpoint())
    assert validated["class_names"] == ["Urban fabric", "Inland waters"]
    assert "_name_or_path" not in validated["clip_vision_config"]

    for mutate in (
        lambda ckpt: ckpt.update({"surprise": 1}),
        lambda ckpt: ckpt.update({"clip_model_name": "/tmp/evil"}),
        lambda ckpt: ckpt.update({"clip_model_name": "attacker/model"}),
        lambda ckpt: ckpt.update({"class_names": ["A", "A"]}),
        lambda ckpt: ckpt.update({"threshold": 1.5}),
        lambda ckpt: ckpt.update({"hidden_dim": 10**9}),
        lambda ckpt: ckpt["clip_vision_config"].update({"auto_map": {"x": "evil"}}),
        lambda ckpt: ckpt.update({"model_state_dict": {"evil.weight": _fake_tensor()}}),
        lambda ckpt: ckpt.update({"model_state_dict": {"classifier.0.weight": object()}}),
    ):
        checkpoint = _valid_checkpoint()
        mutate(checkpoint)
        with pytest.raises(ValueError):
            validate_fusion_checkpoint(checkpoint)


def test_missing_fusion_checkpoint_reports_blocked(tmp_path: Path) -> None:
    from agent.tools.paired_image import run_optical_sar_fusion

    image = png_bytes((8, 8))
    result = run_optical_sar_fusion(
        image,
        "optical.png",
        image,
        "sar.png",
        ["Optical", "SAR"],
        checkpoint_path=tmp_path / "missing.pt",
    )
    assert result["status"] == "blocked"
    assert result["model_used"] is None
    assert result["confidence"] == 0.0


def test_no_unsafe_checkpoint_or_remote_code_defaults() -> None:
    paired = (REPO_ROOT / "agent/tools/paired_image.py").read_text(encoding="utf-8")
    evaluate = (REPO_ROOT / "scripts/evaluate_benchmarks.py").read_text(encoding="utf-8")
    assert "weights_only=True" in paired
    assert "weights_only=False" not in paired
    assert "weights_only=False" not in evaluate
    assert "load_fusion_checkpoint" in evaluate

    for script in ("download_subsets.py", "train_optical_sar.py"):
        source = (REPO_ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert "trust_remote_code=True" not in source
        assert "--allow-remote-code" in source


def test_download_script_remote_code_is_opt_in() -> None:
    from scripts.download_subsets import parse_args

    assert parse_args([]).allow_remote_code is False
    assert parse_args(["--allow-remote-code"]).allow_remote_code is True


def _install_fake_blip(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    calls: list[tuple[str, Any]] = []

    class FakeModel:
        def to(self, _device: str) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeProcessor":
            calls.append(("processor", kwargs))
            return cls()

    class FakeVQA:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeModel:
            calls.append(("vqa", kwargs))
            return FakeModel()

    class FakeCaption:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeModel:
            calls.append(("caption", kwargs))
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
    return calls


def _write_adapter(path: Path, config: dict[str, Any]) -> None:
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"fake-weights")


def test_invalid_lora_adapter_falls_back_to_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from agent.tools import model_cache

    adapter = tmp_path / "blip_vqa_lora"
    _write_adapter(
        adapter,
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "attacker/model",
            "r": 8,
            "lora_alpha": 16,
            "target_modules": ["query", "value"],
        },
    )
    monkeypatch.setattr(model_cache, "BLIP_VQA_RSVQA_DIR", tmp_path / "missing")
    monkeypatch.setattr(model_cache, "BLIP_VQA_LORA_DIR", adapter)
    monkeypatch.setattr(model_cache, "_active_vqa_model_id", "stale")
    _install_fake_blip(monkeypatch)
    model_cache.load_blip_models.cache_clear()
    try:
        with pytest.warns(RuntimeWarning, match="LoRA"):
            model_cache.load_blip_models()
    finally:
        model_cache.load_blip_models.cache_clear()
    assert model_cache.get_active_blip_vqa_model_id() == model_cache.BLIP_VQA_BASE_ID
    assert model_cache.validate_lora_adapter(adapter) is False


def test_valid_lora_adapter_is_applied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from agent.tools import model_cache

    adapter = tmp_path / "blip_vqa_lora"
    _write_adapter(
        adapter,
        {
            "peft_type": "LORA",
            "base_model_name_or_path": model_cache.BLIP_VQA_BASE_ID,
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "target_modules": ["query", "value"],
        },
    )
    monkeypatch.setattr(model_cache, "BLIP_VQA_RSVQA_DIR", tmp_path / "missing")
    monkeypatch.setattr(model_cache, "BLIP_VQA_LORA_DIR", adapter)
    monkeypatch.setattr(model_cache, "_active_vqa_model_id", "stale")
    _install_fake_blip(monkeypatch)

    wrapped = object()

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model: Any, path: str, **kwargs: Any) -> Any:
            assert path == str(adapter)
            assert kwargs == {"local_files_only": True}
            # The wrapper must still support .to().eval() chaining.
            return SimpleNamespace(to=lambda _device: SimpleNamespace(eval=lambda: wrapped))

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=FakePeftModel))
    model_cache.load_blip_models.cache_clear()
    try:
        _processor, vqa, _caption = model_cache.load_blip_models()
    finally:
        model_cache.load_blip_models.cache_clear()
    assert vqa is wrapped
    assert "blip_vqa_lora" in model_cache.get_active_blip_vqa_model_id()
    assert model_cache.validate_lora_adapter(adapter) is True


def test_pytest_defaults_deselect_integration_and_gitignore_covers_models() -> None:
    pytest_ini = (REPO_ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert 'addopts = -m "not integration"' in pytest_ini
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "/models/*" in gitignore
    assert "!/models/.gitkeep" in gitignore
    assert "/models/blip_vqa_lora/" in gitignore
