"""Local satellite embeddings. Only a pinned, tensor-only RemoteCLIP checkpoint is read."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import ImageOps

MODEL = "MVRL/remote-clip-vit-base-patch32"
REVISION = "db58b8873b15267f2b7ffe7e408a95ef5400469f"
TEMPLATES = (
    "a satellite image of {}",
    "an aerial photograph of {}",
    "a remote sensing image of {}",
)
# RESISC45 class index order. Use the same vocabulary in evaluation and in the app.
LABELS = (
    "airplane",
    "airport",
    "baseball diamond",
    "basketball court",
    "beach",
    "bridge",
    "chaparral",
    "church",
    "circular farmland",
    "cloud",
    "commercial area",
    "dense residential area",
    "desert",
    "forest",
    "freeway",
    "golf course",
    "running track",
    "harbor",
    "industrial area",
    "intersection",
    "island",
    "lake",
    "meadow",
    "medium density residential area",
    "mobile home park",
    "mountain",
    "overpass",
    "palace",
    "parking lot",
    "railway",
    "railway station",
    "rectangular farmland",
    "river",
    "roundabout",
    "runway",
    "sea ice",
    "ship",
    "iceberg",
    "sparse residential area",
    "stadium",
    "storage tank",
    "tennis court",
    "terraced fields",
    "thermal power station",
    "wetland",
)


def available():
    from importlib.util import find_spec

    try:
        return all(
            find_spec(name) is not None
            for name in (
                "open_clip",
                "torch",
                "torchvision",
                "huggingface_hub",
                "safetensors",
            )
        )
    except (ImportError, ValueError):
        return False


def cached():
    """No network requests during health checks or automatic model selection."""
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION)
        return isinstance(path, str) and Path(path).is_file() and available()
    except (ImportError, OSError, ValueError):
        return False


@lru_cache(maxsize=1)
def load():
    import open_clip
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(MODEL, "model.safetensors", revision=REVISION)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=None
    )
    state = {k.removeprefix("model."): v for k, v in load_file(path).items()}
    model.load_state_dict(state, strict=True)
    return (
        model.to(device).eval(),
        preprocess,
        open_clip.get_tokenizer("ViT-B-32"),
        device,
    )


def square(image):
    # Include the edges instead of center-cropping long images.
    return ImageOps.pad(image.convert("RGB"), (224, 224), color=(123, 117, 104))


def vectors(images):
    import torch

    model, preprocess, _, device = load()
    features = []
    with torch.inference_mode():
        for i in range(0, len(images), 16):
            batch = torch.stack(
                [preprocess(square(image)) for image in images[i : i + 16]]
            )
            features.append(
                model.encode_image(batch.to(device), normalize=True)
                .float()
                .cpu()
                .numpy()
            )
    return np.concatenate(features)


def prompts(labels):
    return [template.format(label) for label in labels for template in TEMPLATES]


def ensemble(features, count):
    pooled = features.reshape(count, len(TEMPLATES), -1).mean(axis=1)
    return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)


@lru_cache(maxsize=1)
def vocabulary():
    return text_vectors(LABELS)


@lru_cache(maxsize=16)
def text_vectors(labels):
    import torch

    model, _, tokenize, device = load()
    with torch.inference_mode():
        tokens = tokenize(prompts(labels))
        features = torch.cat(
            [model.encode_text(t.to(device), normalize=True) for t in tokens.split(32)]
        )
    return ensemble(features.float().cpu().numpy(), len(labels))
