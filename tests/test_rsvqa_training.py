"""Offline checks for the full RSVQA-LR annotation loader."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


def _load_training_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load the data helpers without installing the heavyweight torch runtime."""
    torch = ModuleType("torch")
    torch.inference_mode = lambda: (lambda function: function)  # type: ignore[attr-defined]
    torch.utils = SimpleNamespace(data=SimpleNamespace(DataLoader=object, Dataset=object))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.utils", torch.utils)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch.utils.data", torch.utils.data)  # type: ignore[attr-defined]

    module_name = "_satquery_train_rsvqa_test_module"
    spec = importlib.util.spec_from_file_location(
        module_name,
        Path(__file__).resolve().parents[1] / "scripts" / "train_rsvqa.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def _write_split(root: Path, split: str, image_id: int, image_bytes: bytes) -> None:
    image_dir = root / "Images_LR"
    image_dir.mkdir(parents=True, exist_ok=True)
    (image_dir / f"{image_id}.tif").write_bytes(image_bytes)
    (root / f"LR_split_{split}_images.json").write_text(
        json.dumps({"images": [{"id": image_id, "active": True, "questions_ids": [image_id]}]}),
        encoding="utf-8",
    )
    (root / f"LR_split_{split}_questions.json").write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": image_id,
                        "active": True,
                        "img_id": image_id,
                        "question": "How many buildings are visible?",
                        "type": "count",
                        "answers_ids": [image_id],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / f"LR_split_{split}_answers.json").write_text(
        json.dumps({"answers": [{"id": image_id, "active": True, "answer": "3"}]}),
        encoding="utf-8",
    )


def _install_fake_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = ModuleType("datasets")

    class FakeDataset(list):
        @classmethod
        def from_list(cls, rows: list[dict[str, Any]]) -> "FakeDataset":
            return cls(rows)

        def cast_column(self, _name: str, _feature: Any) -> "FakeDataset":
            return self

    class FakeDatasetDict(dict):
        def save_to_disk(self, path: str) -> None:
            output = Path(path)
            output.mkdir(parents=True, exist_ok=False)
            (output / "fixture.json").write_text(json.dumps(sorted(self)), encoding="utf-8")

    datasets.Dataset = FakeDataset  # type: ignore[attr-defined]
    datasets.DatasetDict = FakeDatasetDict  # type: ignore[attr-defined]
    datasets.Image = lambda: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", datasets)


def test_full_data_option_defaults_to_2k_and_uses_four_vision_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _load_training_module(monkeypatch)

    defaults = trainer.parse_args([])
    full = trainer.parse_args(["--dataset-source", "full"])

    assert defaults.dataset_source == "2k"
    assert defaults.unfreeze_vision_layers == 4
    assert full.dataset_source == "full"


def test_official_rsvqa_loader_builds_rows_and_hashes_images(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    trainer = _load_training_module(monkeypatch)
    _write_split(tmp_path, "train", 1, b"train-image")

    rows, hashes = trainer._read_official_rsvqa_rows(tmp_path, "train")

    assert len(rows) == 1
    assert rows[0]["image"] == str(tmp_path / "Images_LR" / "1.tif")
    assert rows[0]["question"] == "How many buildings are visible?"
    assert rows[0]["answer"] == "3"
    assert rows[0]["question_type"] == "count"
    assert rows[0]["img_id"].startswith("sha1:")
    assert hashes == {rows[0]["img_id"]}


def test_full_train_validation_splits_require_disjoint_image_hashes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    trainer = _load_training_module(monkeypatch)
    _install_fake_datasets(monkeypatch)
    _write_split(tmp_path, "train", 1, b"same-image")
    _write_split(tmp_path, "val", 2, b"same-image")

    with pytest.raises(ValueError, match="share 1 image hashes"):
        trainer._load_full_rsvqa_splits(tmp_path)


def test_full_loader_uses_the_authors_train_and_validation_splits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    trainer = _load_training_module(monkeypatch)
    _install_fake_datasets(monkeypatch)
    _write_split(tmp_path, "train", 1, b"train-image")
    _write_split(tmp_path, "val", 2, b"val-image")

    train, val, metadata, description = trainer._load_full_rsvqa_splits(tmp_path)

    assert len(train) == len(val) == 1
    assert metadata["dataset_split"] == "validation"
    assert metadata["val_indices"] == [0]
    assert metadata["official_test_split_used"] is False
    assert set(metadata["train_image_hashes"]).isdisjoint(metadata["val_image_hashes"])
    assert "official RSVQA-LR full release" in description


def test_full_dataset_export_preserves_the_existing_2k_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    trainer = _load_training_module(monkeypatch)
    _install_fake_datasets(monkeypatch)
    destination = tmp_path / "rsvqa_lr"
    destination.mkdir()
    (destination / "old.txt").write_text("2k dataset", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--overwrite-dataset-dir"):
        trainer._save_full_evaluation_dataset(destination, [], [], overwrite=False)

    trainer._save_full_evaluation_dataset(destination, [], [], overwrite=True)

    assert (tmp_path / "rsvqa_lr.2k-backup" / "old.txt").read_text(encoding="utf-8") == "2k dataset"
    assert (destination / "fixture.json").is_file()
