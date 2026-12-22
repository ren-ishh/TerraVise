import json
from pathlib import Path
import pytest

EVAL = Path(__file__).resolve().parents[1] / "evaluation"

def read(filename):
    return json.loads((EVAL / filename).read_text())

def test_full_report_has_consistent_category_counts_and_split_metadata():
    train = read("rsvqa_training_metrics.json")
    benchmark = read("benchmark_metrics.json")["benchmarks"]["RSVQA-LR"]
    split = train["validation_split"]
    assert "full release" in benchmark["dataset"].lower()
    assert split["train_count"] + split["val_count"] == split["total_rows"]
    assert benchmark["num_evaluated"] == split["val_count"] == len(set(split["val_indices"]))
    assert not set(split["train_image_hashes"]) & set(split["val_image_hashes"])
    cats = benchmark["category_breakdown"].values()
    assert sum(c["count"] for c in cats) == benchmark["num_evaluated"]
    assert sum(c["count"] * c["exact_match_accuracy"] for c in cats) / benchmark["num_evaluated"] == pytest.approx(benchmark["exact_match_accuracy"])
    assert read("archive/rsvqa_2k_benchmark.json")["num_evaluated"] == 391
