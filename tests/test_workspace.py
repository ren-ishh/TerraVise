from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent import router
from backend.main import app

client = TestClient(app)


def tile(color):
    data = BytesIO()
    Image.new("RGB", (10, 10), color).save(data, format="PNG")
    return ("tile.png", data.getvalue(), "image/png")


def ask(task, *colors):
    return client.post(
        "/api/ask",
        data={"query": "measure", "task": task},
        files={f"image{i}": tile(c) for i, c in enumerate(colors, 1)},
    )


@pytest.mark.parametrize(
    "task,colors,expected",
    [
        ("statistics", ["white"], "255.0"),
        ("green", ["lime"], "100.00%"),
        ("difference", ["white", "white"], "0.00%"),
        ("difference", ["black", "white"], "100.00%"),
    ],
)
def test_measurements(task, colors, expected):
    report = ask(task, *colors).json()
    assert expected in report["answer"]
    assert report["confidence"] is None
    assert report["trace"]["router_score_method"] == "manual"
    assert report["evidence_image"].startswith("data:image/png;base64,")
    assert report["metrics"]["Source"] == "10 × 10"


def test_preview_and_invalid_inputs():
    preview = client.post("/api/preview", files={"image": tile("black")}).json()
    assert preview["width"] == 10
    assert preview["src"].startswith("data:image/png;base64,")
    assert ask("statistics", "black", "white").status_code == 422
    assert ask("difference", "black").status_code == 422
    assert ask("invalid", "white").status_code == 422


def test_keyword_boundaries(monkeypatch):
    monkeypatch.setattr(router, "_semantic_model", lambda: None)
    assert router.route_query("What is between the roads?").task == "vqa"
    assert router.route_query("Compare both images").task == "change_detection"
    assert router.route_query("Mark the roads").task == "grounding"


def test_composite_uses_sensor_labels_in_either_order():
    def run(tags):
        return client.post(
            "/api/ask",
            data={"query": "Radar composite", "modality1": tags[0], "modality2": tags[1]},
            files={"image1": tile("white"), "image2": tile("black")},
        )

    assert run(["SAR", "SAR"]).status_code == 422
    for tags, expected in [(["Optical", "SAR"], "255.0"), (["SAR", "Optical"], "0.0")]:
        result = run(tags).json()
        assert result["trace"]["task_detected"] == "composite"
        assert result["metrics"]["Optical mean"].startswith(expected)
        assert result["confidence"] is None


@pytest.mark.parametrize(
    "prompt,task",
    [
        ("What is the average brightness?", "statistics"),
        ("Find pixels with excess green", "green"),
        ("Map pixel differences", "difference"),
    ],
)
def test_auto_measurements(prompt, task):
    assert router.route_query(prompt).task == task
