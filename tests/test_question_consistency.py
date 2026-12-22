"""Regression coverage through actual API routing with a deterministic VQA stub."""
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent import router
from agent.questions import answer_matches_type, canonical_question
from backend import main


@pytest.mark.parametrize("queries,expected,kind", [
    (["Are there buildings in this image?", "Is there a building here?",
      "Can you see any buildings?", "Does this picture contain any buildings?",
      "Are any buildings visible in the scene?", "  ARE THERE BUILDINGS?  "],
     "Are there buildings in this image?", "presence"),
    (["How many roads are there?", "How many roads can you see in this image?",
      "Count the roads", "What is the number of roads in this picture?",
      "How many roads are visible here?"],
     "How many roads are there in this image?", "count"),
])
def test_equivalent_prompts_use_identical_model_input_and_result(monkeypatch, queries, expected, kind):
    def unexpected():
        raise AssertionError("Explicit VQA intent must bypass semantic model")

    monkeypatch.setattr(router, "_semantic_model", unexpected)
    monkeypatch.setattr(main, "get_active_blip_vqa_model_id", lambda: "models/blip_vqa_rsvqa")
    seen = []
    def vqa(content, filename, query):
        seen.append((content, query))
        return {"answer": "yes" if kind == "presence" else "3",
                "confidence": .8, "confidence_definition": "Token likelihood",
                "evidence_image": Image.new("RGB", (8, 8))}
    monkeypatch.setattr(main, "answer_question", vqa)
    client = TestClient(main.app)
    buf = BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    image = buf.getvalue()
    outputs = []
    for query in queries:
        response = client.post("/api/ask", data={"query": query},
            files={"image1": ("scene.png", image, "image/png")})
        assert response.status_code == 200
        report = response.json()
        assert report["trace"]["task_detected"] == "vqa"
        assert report["trace"]["model_prompt"] == expected
        assert report["trace"]["query"] == query.strip()
        outputs.append(report["answer"])
    assert seen == [(image, expected)] * len(queries)
    assert len(set(outputs)) == 1


@pytest.mark.parametrize("query", [
    "Are there no buildings in this image?", "Are there three buildings?",
    "Are there buildings near a river?", "How many red cars are there?",
    "How many buildings are on the left?", "Is the building visible?",
    "How many buildings and roads are visible?", "Are there roads or rivers?",
])
def test_distinct_meanings_not_collapsed(query):
    assert canonical_question(query).model_prompt == query
    assert canonical_question(query).answer_type is None
    assert router.route_query(query).task == "vqa"


@pytest.mark.parametrize("query,task", [
    ("Does this scene contain water?", "vqa"),
    ("What type of land cover dominates this place?", "vqa"),
    ("Is this a rural or urban area?", "vqa"),
    ("Are any cars on the bridge?", "vqa"),
    ("Where are the roads?", "grounding"),
    ("Compare before and after scenes", "change_detection"),
    ("Combine optical and radar imagery", "optical_sar"),
    ("How much green cover is visible?", "green"),
    ("How different are the pixel differences?", "difference"),
])
def test_specific_intent_not_overridden_by_adversarial_semantics(monkeypatch, query, task):
    def unexpected():
        raise AssertionError("Explicit intent must bypass semantic model")
    monkeypatch.setattr(router, "_semantic_model", unexpected)
    assert router.route_query(query).task == task


@pytest.mark.parametrize("kind,answer,okay", [
    ("presence", "yes", True), ("presence", "No.", True),
    ("presence", "a satellite image", False),
    ("count", "3", True), ("count", "between 1 and 10", True),
    ("count", "more than 1000", True), ("count", "yes", False),
    ("count", "", False), (None, "urban", True),
])
def test_answer_type(kind, answer, okay):
    assert answer_matches_type(answer, kind) == okay


def test_wrong_answer_is_not_presented_as_a_count(monkeypatch):
    monkeypatch.setattr(main, "answer_question", lambda *_: {
        "answer": "yes", "confidence": .99, "confidence_definition": "Token likelihood",
        "evidence_image": Image.new("RGB", (8, 8)),
    })
    monkeypatch.setattr(main, "get_active_blip_vqa_model_id", lambda: "Salesforce/blip-vqa-base")
    buf = BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    response = TestClient(main.app).post("/api/ask", data={"query": "Count buildings"},
        files={"image1": ("scene.png", buf.getvalue(), "image/png")})
    assert response.status_code == 200
    report = response.json()
    assert report["answer_status"] == "uncertain"
    assert "numeric count" in report["answer"]
    assert report["confidence"] is None
    assert report["trace"]["model_used"] == "Salesforce/blip-vqa-base"
    assert any("fine-tuned" in warning for warning in report["trace"]["warnings"])


@pytest.mark.parametrize("queries,expected", [
    (["Is there water in the image?", "Does the picture contain water?", "Can you see water here?"],
     "Is there water in this image?"),
    (["What is visible in this image?", "What can you see here?", "What is in this picture?"],
     "What is visible in this image?"),
    (["Is this area urban or rural?", "Is the scene rural or urban?", "Rural or urban?"],
     "Is this area rural or urban?"),
    (["Please count buildings", "Could you tell me how many buildings are there?", "What's the number of buildings?"],
     "How many buildings are there in this image?"),
])
def test_additional_specific_paraphrase_groups(queries, expected):
    for query in queries:
        assert canonical_question(query).model_prompt == expected
        assert router.route_query(query).task == "vqa"


@pytest.mark.integration
def test_real_rsvqa_checkpoint_paraphrase_consistency():
    """Optional team acceptance check; never download/retrain missing weights."""
    from pathlib import Path
    from agent.tools.model_cache import _has_local_vqa_checkpoint, BLIP_VQA_RSVQA_MODEL_ID
    if not _has_local_vqa_checkpoint():
        pytest.skip("Install the team's exact RSVQA checkpoint first.")
    image = Path("frontend/assets/scenes/egypt.jpg").read_bytes()
    reports = []
    for query in ["Are there buildings in this image?", "Can you see any buildings here?"]:
        response = TestClient(main.app).post(
            "/api/ask", data={"query": query},
            files={"image1": ("egypt.jpg", image, "image/jpeg")},
        )
        assert response.status_code == 200
        reports.append(response.json())
    assert all(r["trace"]["model_used"] == BLIP_VQA_RSVQA_MODEL_ID for r in reports)
    assert all(r.get("answer_status") != "uncertain" for r in reports)
    assert reports[0]["answer"] == reports[1]["answer"]
    assert reports[0]["trace"]["model_prompt"] == reports[1]["trace"]["model_prompt"]
