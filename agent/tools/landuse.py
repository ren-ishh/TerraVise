"""RESISC45 specialist. Keep OpenAI CLIP and RemoteCLIP unchanged for their other tasks."""

from functools import lru_cache

import numpy as np

from agent.tools import remote
from agent.tools.model_cache import load_clip_model

MODEL = "tanganke/clip-vit-base-patch32_resisc45"
REVISION = "24dc3a3a4f1eda0090829d399edcda9963f462a2"
# The classifier's prompts must match the names used to train the encoder.
# See https://github.com/tanganke/fusion_bench/blob/main/fusion_bench/tasks/clip_classification/resisc45.py
TRAIN_NAMES = {
    11: "dense residential",
    16: "ground track field",
    23: "medium residential",
    37: "snowberg",
    38: "sparse residential",
    42: "terrace",
}
LABELS = tuple(TRAIN_NAMES.get(i, name) for i, name in enumerate(remote.LABELS))
TEMPLATES = tuple(
    f"{source} {view} of {article}{{}}."
    for article in ("", "a ", "the ")
    for view in ("imagery", "photo", "view")
    for source in ("satellite", "aerial")
)


@lru_cache(maxsize=1)
def load():
    import torch
    from transformers import CLIPVisionModel

    vision = CLIPVisionModel.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False, use_safetensors=True
    )
    processor, base, device = load_clip_model()
    prompts = [tmpl.format(label) for label in LABELS for tmpl in TEMPLATES]
    text = []
    with torch.inference_mode():
        for i in range(0, len(prompts), 64):
            tokens = processor(
                text=prompts[i : i + 64], padding=True, return_tensors="pt"
            ).to(device)
            f = base.get_text_features(**tokens)
            text.append(torch.nn.functional.normalize(f, dim=-1))
        grouped = torch.cat(text).reshape(len(LABELS), len(TEMPLATES), -1)
        vocabulary = torch.nn.functional.normalize(grouped.mean(dim=1), dim=-1)
    return (
        processor,
        vision.to(device).eval(),
        base.visual_projection,
        vocabulary,
        device,
    )


def scores(images):
    import torch

    processor, encoder, projection, vocab, device = load()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(images), 16):
            pixels = processor(
                images=images[start : start + 16], return_tensors="pt"
            ).pixel_values
            raw = encoder(pixel_values=pixels.to(device)).pooler_output
            features = torch.nn.functional.normalize(projection(raw), dim=-1)
            rows.append((features @ vocab.T).float().cpu().numpy())
    return np.concatenate(rows)


def cached():
    try:
        from huggingface_hub import try_to_load_from_cache

        return all(
            isinstance(try_to_load_from_cache(MODEL, name, revision=REVISION), str)
            for name in ("model.safetensors", "config.json")
        )
    except (ImportError, OSError, ValueError):
        return False
