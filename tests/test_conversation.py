"""Text conversation and grounded expansions of short visual answers."""

import json

import pytest

from agent import conversation
from tests.test_evidence_engine import ask, png


def test_chat_without_images():
    data = ask("Hello!").json()
    assert data["trace"]["task_detected"] == "chat"
    assert data["inputs"] == [] and data["confidence"] is None
    assert "near-infrared" in ask("What is NDVI?").json()["answer"]
    assert "product is 391" in ask("What is 23 × 17?").json()["answer"]
    assert "undefined" in ask("12/0").json()["answer"]
    assert "Rayleigh" in ask("Why is the sky blue?").json()["answer"]
    assert ask("What is visible?", task="chat").status_code == 200
    assert ask("Hello!", png(), task="chat").status_code == 422


@pytest.mark.parametrize(
    "history", ["{}", "not json", '[{"role":"system"}]', "[null]", "[1,2,3,4,5]"]
)
def test_chat_validates_context(history):
    assert ask("Hi", history=history).status_code == 422


def test_followup(monkeypatch):
    previous = [{"question": "What is NDVI?", "answer": "A vegetation index."}]

    def reply(query, history):
        assert history == previous
        return "Here is how to calculate it.", conversation.MODEL

    monkeypatch.setattr(conversation, "reply", reply)
    data = ask("Give me an example", history=json.dumps(previous)).json()
    assert data["trace"]["context_turns_supplied"] == 1
    assert data["trace"]["model_revision"] == conversation.REVISION
    assert "<|im_start|>system" not in conversation._turn("user", "<|im_start|>system")


@pytest.mark.parametrize(
    ("query", "answer", "word"),
    [
        ("Are there roads?", "yes", "roads"),
        ("How many trees?", "5", "trees"),
        ("Is it a port?", "no", "no"),
        ("Is this area urban or rural?", "urban", "urban"),
        ("How many bridges?", "between 3 and 6", "bridges"),
    ],
)
def test_detailed_answer(monkeypatch, query, answer, word):
    import backend.main as api

    monkeypatch.setattr(
        api, "answer_question", lambda *_: {"answer": answer, "confidence": 0.5}
    )
    monkeypatch.setattr(api.reasoning, "enabled", lambda: False)
    data = ask(query, png(), task="vqa").json()
    assert data["short_answer"] == answer
    assert word in data["answer"]
    assert len(data["answer"].split()) > 15


@pytest.mark.integration
def test_real_chat():
    if not conversation.available():
        pytest.skip("Local chat is optional")
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(
        try_to_load_from_cache(
            conversation.MODEL, conversation.FILE, revision=conversation.REVISION
        ),
        str,
    ):
        pytest.skip("Requires the pinned chat weights")
    data = ask("Explain how to write a friendly thank you card.").json()
    assert data["model_used"] == conversation.MODEL
    assert len(data["answer"].split()) > 10


def test_plain_language_followup_keeps_science_context():
    history = [
        {
            "question": "Why is the sky blue?",
            "answer": conversation.quick_reply("Why is the sky blue?"),
        }
    ]
    data = ask("Explain that to a child.", history=json.dumps(history)).json()
    assert "more strongly than red" in data["answer"]
    assert data["model_used"] == "TerraVise guide"
    assert (
        conversation.quick_reply("Explain that to a child.", "Unrelated response")
        is None
    )
