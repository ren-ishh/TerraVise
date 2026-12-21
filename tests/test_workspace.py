from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.main import app
from agent import router


client = TestClient(app)


def tile(color):
    data = BytesIO()
    Image.new("RGB", (10, 10), color).save(data, format="PNG")
    return ("tile.png", data.getvalue(), "image/png")


def ask(task, *colors):
    return client.post("/api/ask", data={"query": "measure", "task": task},
                       files={f"image{i}": tile(c) for i, c in enumerate(colors, 1)})


@pytest.mark.parametrize("task,colors,expected", [
    ("statistics", ["white"], "255.0"),
    ("green", ["lime"], "100.00%"),
    ("difference", ["white", "white"], "0.00%"),
    ("difference", ["black", "white"], "100.00%"),
])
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
