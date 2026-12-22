import numpy as np
import pytest
from agent import router


@pytest.mark.parametrize("query", ["Are there buildings in this image?", "Is there a road near the river?", "How many vehicles are visible?"])
def test_clear_questions_route_to_vqa_without_loading_semantic_model(monkeypatch, query):
    def not_needed():
        raise AssertionError("Explicit question should not call semantic model")
    monkeypatch.setattr(router, "_semantic_model", not_needed)
    route = router.route_query(query)
    assert route.task == "vqa"
    assert route.method == "question-intent"


def test_pair_question_and_location_command_keep_specialist_routes(monkeypatch):
    monkeypatch.setattr(router, "_semantic_model", lambda: None)
    assert router.route_query("Are there changes between these images?").task == "change_detection"
    assert router.route_query("Where are the buildings located?").task == "grounding"


def test_invalid_semantic_embeddings_fall_back_to_keywords(monkeypatch):
    class Model:
        def encode(self, query, **kwargs):
            return np.array([np.nan, 1.0])
    monkeypatch.setattr(router, "_semantic_model", Model)
    monkeypatch.setattr(router, "_example_embeddings", lambda: {k: np.ones((1,2)) for k in router.TOOL_EXAMPLES})
    route = router.route_query("Describe this scene.")
    assert route.task == "captioning"
    assert route.method == "keyword-fallback"
    assert all(0 <= v <= 1 for v in route.scores.values())
