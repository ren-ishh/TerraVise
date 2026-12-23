"""Compare two fixed pipelines on the same deterministic, class-balanced test images."""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
import duckdb
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.tools import landuse, remote

DATASET = "tanganke/resisc45"
REVISION = "5c484982a196dcb501b8e79c6cf4680dc6f2ccdf"


def full_test(path):
    cursor = duckdb.execute("SELECT image.bytes,label FROM read_parquet(?)", [path])
    true = []
    predicted = []
    while rows := cursor.fetchmany(128):
        batch = [Image.open(BytesIO(raw)).convert("RGB") for raw, _ in rows]
        predicted.append(np.argsort(-landuse.scores(batch), axis=1)[:, :3])
        true.extend(label for _, label in rows)
        if len(true) % 640 == 0:
            print(len(true), "tested", file=sys.stderr, flush=True)
    y = np.asarray(true)
    if len(y) != 6300 or len(set(true)) != 45:
        raise ValueError("Expected all 6300 held-out images.")
    ranks = np.concatenate(predicted)
    correct = ranks[:, 0] == y
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "split": "test",
        "total": len(true),
        "model": landuse.MODEL,
        "model_revision": landuse.REVISION,
        "correct": int(correct.sum()),
        "top3": int((ranks == y[:, None]).any(1).sum()),
        "by_class": {
            label: {"correct": int(correct[y == i].sum()), "total": int((y == i).sum())}
            for i, label in enumerate(landuse.LABELS)
        },
    }


def evaluate(path, per_class=20):
    rows = duckdb.execute(
        """
        SELECT image.bytes,label FROM read_parquet(?)
        QUALIFY row_number() OVER (PARTITION BY label ORDER BY md5(image.bytes)) <= ?
        ORDER BY label, md5(image.bytes)
    """,
        [path, per_class],
    ).fetchall()
    y = np.array([row[1] for row in rows])
    if not np.array_equal(np.bincount(y), np.full(45, per_class)):
        raise ValueError("Need the complete test split and a valid sample size.")
    images = [Image.open(BytesIO(row[0])).convert("RGB") for row in rows]
    results = {
        "dataset": DATASET,
        "revision": REVISION,
        "split": "test",
        "per_class": per_class,
        "total": len(rows),
    }
    for model, revision, fn in [
        (landuse.MODEL, landuse.REVISION, landuse.scores),
        (
            remote.MODEL,
            remote.REVISION,
            lambda x: remote.vectors(x) @ remote.vocabulary().T,
        ),
    ]:
        matrix = fn(images)
        top3 = np.argsort(-matrix, axis=1)[:, :3]
        correct = top3[:, 0] == y
        stats = {
            "revision": revision,
            "correct": int(correct.sum()),
            "top3": int((top3 == y[:, None]).any(1).sum()),
        }
        print(model, stats, file=sys.stderr, flush=True)
        stats["class_correct"] = {
            label: int(correct[y == i].sum()) for i, label in enumerate(landuse.LABELS)
        }
        results[model] = stats
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the fine-tuned classifier over the entire test split",
    )
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    test = hf_hub_download(
        DATASET,
        "data/test-00000-of-00001.parquet",
        revision=REVISION,
        repo_type="dataset",
    )
    print(
        json.dumps(
            full_test(test) if args.full else evaluate(test, args.per_class), indent=2
        )
    )
