"""Train a compact EuroSAT RGB classifier for offline browser inference.

Data: timm/eurosat-rgb at b4e28552cd5f3932b6abc37eb20d3e84901ad728.
Supply its train/validation/test parquet files named <split>.parquet.
"""

import argparse
import copy
import itertools
import json
from io import BytesIO
from pathlib import Path

import duckdb
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

LABELS = [
    "Annual crops",
    "Forest",
    "Herbaceous vegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "Permanent crops",
    "Residential",
    "River",
    "Sea or lake",
]


def dataset(folder, split):
    rows = duckdb.execute(
        "SELECT image.bytes, label FROM read_parquet(?) ORDER BY image_id",
        [str(folder / (split + ".parquet"))],
    ).fetchall()
    x = np.stack(
        [np.asarray(Image.open(BytesIO(raw)).convert("RGB")) for raw, _ in rows]
    )
    return torch.from_numpy(x).permute(0, 3, 1, 2), torch.tensor(
        [label for _, label in rows]
    )


def normalize(x):
    return (x.float() - 90) / 50


def network():
    layers = []
    channels = [3, 24, 40, 64, 96, 128]
    for i, (a, b) in enumerate(itertools.pairwise(channels)):
        layers.extend(
            [
                nn.Conv2d(a, b, 3, stride=2 if i < 4 else 1, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
            ]
        )
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10)
    ).to(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return torch.cat([model(normalize(batch)) for batch in x.split(128)])


def export(model, output, temp):
    layers = []
    for i in range(0, 15, 3):
        conv = fuse_conv_bn_eval(model[i], model[i + 1])
        layers.append((conv.weight.permute(0, 2, 3, 1), conv.bias, conv.stride[0]))
    layers.append((model[-1].weight, model[-1].bias, 0))
    chunks = []
    sizes = []
    for weight, bias, stride in layers:
        sizes.append([len(bias), stride])
        chunks.extend(
            [v.detach().numpy().astype("<f4").tobytes() for v in (weight, bias)]
        )
    (output / "eurosat.bin").write_bytes(b"".join(chunks))
    (output / "eurosat.json").write_text(
        json.dumps({"labels": LABELS, "layers": sizes, "temperature": temp})
    )


def train(folder, output, epochs):
    torch.manual_seed(42)
    model = network()
    x, y = dataset(folder, "train")
    vx, vy = dataset(folder, "validation")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=epochs, steps_per_epoch=(len(y) + 127) // 128
    )
    loss = nn.CrossEntropyLoss()
    best = -1
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(y)).split(128):
            batch = normalize(x[indices]).contiguous(memory_format=torch.channels_last)
            if torch.rand(()) < 0.5:
                batch = batch.flip(3)
            batch = torch.rot90(batch, int(torch.randint(4, ())), (2, 3))
            batch = batch + torch.randn(len(indices), 1, 1, 1) * 0.07
            opt.zero_grad()
            loss(model(batch), y[indices]).backward()
            opt.step()
            schedule.step()
        logits = predict(model, vx)
        accuracy = float((logits.argmax(1) == vy).float().mean())
        print(epoch + 1, accuracy, flush=True)
        if accuracy > best:
            best = accuracy
            chosen = copy.deepcopy(model)
            torch.save(chosen.state_dict(), output / "best.pt")
    logits = predict(chosen, vx)
    temp = min(
        [i / 20 for i in range(10, 61)], key=lambda t: float(loss(logits / t, vy))
    )
    export(chosen, output, temp)
    tx, ty = dataset(folder, "test")
    scores = (predict(chosen, tx) / temp).softmax(dim=1)
    confusion = torch.bincount(ty * 10 + scores.argmax(1), minlength=100).reshape(
        10, 10
    )
    result = {
        "dataset": "timm/eurosat-rgb",
        "revision": "b4e28552cd5f3932b6abc37eb20d3e84901ad728",
        "train": len(x),
        "validation": len(vy),
        "test": len(ty),
        "seed": 42,
        "epochs": epochs,
        "temperature": temp,
        "validation_accuracy": best,
        "correct": int(confusion.trace()),
        "labels": LABELS,
        "confusion": confusion.tolist(),
    }
    (output / "mobile_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["correct"], "of", len(ty))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    output = Path("artifacts/mobile")
    output.mkdir(parents=True, exist_ok=True)
    train(args.folder, output, args.epochs)
