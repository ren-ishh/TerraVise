"""Evidence, selected-area and model routing contracts. No downloads in the default suite."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent.region import parse_region
from agent.router import route_query
from agent.tools import landuse, reasoning, remote, scenes, single_image
from backend.main import app

client = TestClient(app)


def png(colour="lime", alternate="black"):
    buf = BytesIO()
    im = Image.new("RGB", (200, 160), colour)
    im.paste(alternate, (100, 0, 200, 160))
    im.save(buf, format="PNG")
    return ("field.png", buf.getvalue(), "image/png")


def ask(query, *files, **fields):
    return client.post(
        "/api/ask",
        data={"query": query, **fields},
        files={f"image{i}": f for i, f in enumerate(files, 1)},
    )


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        "[]",
        "NaN",
        "[false,0,1,1]",
        "[0,0,NaN,1]",
        "[0,0,1.5,1]",
        "[0,0,0,1]",
        "[0,1,1,0]",
        "[-1,0,1,1]",
        "[" * 1100,
    ],
)
def test_invalid_region(raw):
    with pytest.raises(ValueError):
        parse_region(raw)
    assert ask("brightness", png(), region=raw).status_code == 422


def test_focused_measurement_and_trace():
    data = ask("green cover", png(), region="[0,0,0.5,1]").json()
    assert "100.00%" in data["answer"]
    assert data["trace"]["region"]["source_xyxy"] == [0, 0, 100, 160]
    assert data["inputs"][0]["name"] == "field.png"
    assert data["metrics"]["Source"] == "100 × 160"
    assert ask("brightness", png(), region="[0,0,0.01,1]").status_code == 422
    assert (
        ask("brightness", png(), region="[0,0,0.5,1]", modality1="SAR").status_code
        == 422
    )
    assert (
        ask("pixel difference", png(), png(), region="[0,0,0.5,1]").status_code == 422
    )


def test_measuring_net_change_does_not_hide_gains_and_losses():
    q = "How did green cover change?"
    report = ask(q, png(), png("black", "lime")).json()
    assert report["trace"]["task_detected"] == "green_change"
    assert report["metrics"]["Gained"] == report["metrics"]["Lost"] == "50.00%"
    assert "+0.00 percentage points" in report["answer"]
    assert "-50.00 percentage points" in ask(q, png(), png("black")).json()["answer"]
    assert ask(q, png(), png(), modality2="SAR").status_code == 422


def test_uninformative_image_skips_classification(monkeypatch):
    monkeypatch.setattr(
        remote, "vectors", lambda *_: pytest.fail("no inference expected")
    )
    result = ask("Classify this scene", png("black")).json()
    assert result["trace"]["model_used"] is None
    assert result["answer_status"] == "uncertain"
    assert "rankings" not in result
    assert ask("Classify this scene", png(), modality1="SAR").status_code == 422


def test_ranks_and_localization(monkeypatch):
    def missing(_):
        raise OSError

    monkeypatch.setattr(landuse, "scores", missing)
    monkeypatch.setattr(remote, "cached", lambda: True)
    monkeypatch.setattr(
        remote, "vectors", lambda ims: np.tile([0.22, 0.219, 0.14], (len(ims), 1))
    )
    monkeypatch.setattr(remote, "vocabulary", lambda: np.eye(3))
    data = ask("Classify this scene", png()).json()
    assert data["answer_status"] == "uncertain"
    assert data["rankings"][1] == {"label": remote.LABELS[1], "score": 0.219}
    assert len(data["regions"]) == 9
    assert data["regions"][-1]["box_xyxy"][-2:] == [200, 160]
    assert data["trace"]["model_revision"] == remote.REVISION
    assert data["confidence"] is None


def test_targeted_change(monkeypatch):
    q = "Has forest cover changed?"
    assert route_query(q).task == "change_detection"
    assert scenes.change_target("Have roads and forests changed?") is None
    assert scenes.change_target("Has forest near a lake changed?") is None
    monkeypatch.setattr(reasoning, "enabled", lambda: False)
    monkeypatch.setattr(remote, "available", lambda: True)
    monkeypatch.setattr(remote, "text_vectors", lambda labels: np.array([[1.0]]))
    scores = np.full((32, 1), 0.3)
    monkeypatch.setattr(remote, "vectors", lambda imgs: scores)
    data = ask(q, png(), png()).json()
    assert data["answer_status"] == "uncertain"
    assert np.allclose(data["grid_scores"], 0)
    scores[-1, 0] = 0.17
    data = ask(q, png(), png()).json()
    assert data["trace"]["target"] == "forest"
    assert "row 4, column 4" in data["answer"]
    assert data["grid_scores"][-1][-1] == pytest.approx(-0.13)


def test_context_failure_preserves_answer(monkeypatch):
    monkeypatch.setattr(remote, "cached", lambda: True)
    monkeypatch.setattr(single_image, "_execute_vqa", lambda *_: ("water", 0.5))

    def unavailable(_):
        raise OSError

    monkeypatch.setattr(scenes, "scene_report", unavailable)
    data = single_image.answer_question(
        png()[1], "field.png", "What is visible in this image?"
    )
    assert data["answer"] == "water"
    assert data["context_unavailable"]


def test_opt_in_reasoning_keeps_qualifiers_and_leaves_measurements_alone(monkeypatch):
    q = "Are there buildings near the river on the left?"
    monkeypatch.setattr(reasoning, "enabled", lambda: True)

    def answer(files, query):
        assert query == q and len(files) == 1
        return {
            "answer": "Mock interpretation",
            "confidence": None,
            "confidence_definition": "Test",
            "evidence_image": Image.new("RGB", (64, 64)),
        }

    monkeypatch.setattr(reasoning, "answer", answer)
    data = ask(q, png()).json()
    assert data["trace"]["model_used"] == reasoning.MODEL
    assert data["trace"]["model_prompt"] == q
    assert (
        ask("measure brightness", png()).json()["trace"]["task_detected"]
        == "statistics"
    )


@pytest.mark.integration
def test_cached_landuse_scene():
    if not landuse.cached():
        pytest.skip("Requires the pinned RESISC45 weights")
    path = Path(__file__).resolve().parents[1] / "samples/optical/optical_01.jpg"
    data = ask(
        "Classify this scene", (path.name, path.read_bytes(), "image/jpeg")
    ).json()
    assert data["trace"]["model_used"] == landuse.MODEL
    assert len(data["regions"]) == 9
    assert len(data["rankings"]) == 3
    scores = [r["score"] for r in data["rankings"]]
    assert all(-1 <= v <= 1 for v in scores)
    assert scores == sorted(scores, reverse=True)


def test_local_reasoning_generation_contract(monkeypatch):
    """Use a tiny stand-in to verify image order and decoding without loading weights."""
    torch = pytest.importorskip("torch")

    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

        @property
        def input_ids(self):
            return self["input_ids"]

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            content = messages[1]["content"]
            assert [part["type"] for part in content] == ["image", "image", "text"]
            assert content[-1]["text"].endswith("Did the surface change?")
            return "template"

        def __call__(self, text, images, return_tensors):
            assert text == ["template"] and return_tensors == "pt"
            assert images[0].getpixel((0, 0)) == (0, 255, 0)
            assert images[1].getpixel((0, 0)) == (0, 0, 0)
            return Inputs(input_ids=torch.tensor([[1, 2, 3]]))

        def batch_decode(self, tokens, **kwargs):
            assert tokens.tolist() == [[4, 5]]
            return ["Model response"]

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            assert kwargs["do_sample"] is False
            return torch.tensor([[1, 2, 3, 4, 5]])

    monkeypatch.setattr(reasoning, "load", lambda: (Processor(), Model()))
    images = [BytesIO(png(colour)[1]) for colour in ("lime", "black")]
    for im in images:
        im.name = "tile.png"
    report = reasoning.answer(images, "Did the surface change?")
    assert report["answer"] == "Model response"
    assert report["confidence"] is None


def test_specific_scene_question(monkeypatch):
    assert scenes.scene_subject("Is this mostly a forest?") == "forest"
    assert scenes.scene_subject("Is there a forest?") is None
    assert scenes.scene_subject("Is this a forest near the lake?") is None
    assert scenes.scene_subject("Is this urban or rural?") is None
    scores = np.zeros((10, len(remote.LABELS)))
    scores[:, remote.LABELS.index("river")] = 0.24
    scores[:, remote.LABELS.index("forest")] = 0.22
    monkeypatch.setattr(landuse, "scores", lambda images: scores)
    data = ask("Is this a forest?", png()).json()
    assert data["trace"]["target"] == "forest"
    assert data["trace"]["model_revision"] == landuse.REVISION
    assert "forest ranked 2 out of 45" in data["answer"]
    assert "river" in data["answer"]
