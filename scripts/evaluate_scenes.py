"""Paired zero-shot retrieval check on balanced validation samples, no training."""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.tools import remote


def baseline(images):
    import torch

    from agent.tools.model_cache import load_clip_model

    processor, model, device = load_clip_model()

    def encode(kind, values):
        rows = []
        for i in range(0, len(values), 16):
            batch = processor(
                **{kind: values[i : i + 16]}, return_tensors="pt", padding=True
            ).to(device)
            method = (
                model.get_image_features
                if kind == "images"
                else model.get_text_features
            )
            output = method(**batch)
            if not isinstance(output, torch.Tensor):
                output = output.pooler_output
            rows.append(torch.nn.functional.normalize(output).cpu().numpy())
        return np.concatenate(rows)

    with torch.inference_mode():
        labels = remote.ensemble(
            encode("text", remote.prompts(remote.LABELS)), len(remote.LABELS)
        )
        return encode("images", [remote.square(im) for im in images]) @ labels.T


def main():
    import duckdb

    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("--per-class", type=int, default=20)
    args = parser.parse_args()
    rows = duckdb.execute(
        """
        SELECT image.bytes,label,image_id FROM read_parquet(?)
        QUALIFY row_number() OVER (PARTITION BY label ORDER BY md5(image_id),image_id) <= ?
        ORDER BY label, image_id
    """,
        [args.parquet, args.per_class],
    ).fetchall()
    images = [Image.open(BytesIO(row[0])).convert("RGB") for row in rows]
    y = np.array([r[1] for r in rows])
    if not np.array_equal(np.bincount(y), np.full(len(remote.LABELS), args.per_class)):
        raise ValueError("Expected the complete timm/resisc45 validation split.")
    results = {
        "dataset": "timm/resisc45",
        "revision": "fe12fc5f1b7606543b0355eda392f1ddc54625c6",
        "split": "validation",
        "per_class": args.per_class,
        "total": len(y),
        "remote_revision": remote.REVISION,
        "templates": remote.TEMPLATES,
    }
    hits = []
    for name, score in [
        ("openai/clip-vit-base-patch32", baseline),
        (remote.MODEL, lambda imgs: remote.vectors(imgs) @ remote.vocabulary().T),
    ]:
        scores = score(images)
        ranks = np.argsort(-scores, axis=1)
        hits.append(ranks[:, 0] == y)
        results[name] = {
            "top_1": int(hits[-1].sum()),
            "top_3": int((ranks[:, :3] == y[:, None]).any(axis=1).sum()),
        }
        print(name, results[name], file=sys.stderr, flush=True)
        top_two = np.take_along_axis(scores, ranks[:, :2], axis=1)
        close = (top_two[:, 0] - top_two[:, 1]) < 0.01
        results[name]["gap_below_0.01"] = {
            "count": int(close.sum()),
            "correct": int(hits[-1][close].sum()),
        }
        results[name]["class_correct"] = {
            label: int(hits[-1][y == i].sum()) for i, label in enumerate(remote.LABELS)
        }
    results["remote_only_correct"] = int((hits[1] & ~hits[0]).sum())
    results["baseline_only_correct"] = int((hits[0] & ~hits[1]).sum())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
