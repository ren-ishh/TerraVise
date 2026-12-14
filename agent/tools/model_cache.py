"""Lazy, process-wide loading for the pretrained specialist models."""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
BLIP_VQA_RSVQA_DIR = ROOT_DIR / "models" / "blip_vqa_rsvqa"
BLIP_VQA_LORA_DIR = ROOT_DIR / "models" / "blip_vqa_lora"
BLIP_VQA_BASE_ID = "Salesforce/blip-vqa-base"
BLIP_VQA_RSVQA_MODEL_ID = "models/blip_vqa_rsvqa"
_active_vqa_model_id = BLIP_VQA_BASE_ID


def _has_local_vqa_checkpoint(path: Path | None = None) -> bool:
    """Return whether a complete local BLIP-VQA model checkpoint is available."""
    path = path or BLIP_VQA_RSVQA_DIR
    model_files = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    return path.is_dir() and (path / "config.json").is_file() and any(
        (path / name).is_file() for name in model_files
    )


def get_active_blip_vqa_model_id() -> str:
    """Return the checkpoint actually loaded by the process-wide BLIP-VQA cache."""
    return _active_vqa_model_id


@lru_cache(maxsize=1)
def load_blip_models() -> tuple[Any, Any, Any]:
    global _active_vqa_model_id

    import torch
    from transformers import BlipForConditionalGeneration, BlipForQuestionAnswering, BlipProcessor

    processor = BlipProcessor.from_pretrained(BLIP_VQA_BASE_ID)
    if _has_local_vqa_checkpoint():
        try:
            vqa = BlipForQuestionAnswering.from_pretrained(
                str(BLIP_VQA_RSVQA_DIR),
                local_files_only=True,
            )
            _active_vqa_model_id = BLIP_VQA_RSVQA_MODEL_ID
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.warn(
                f"Could not load local RSVQA-LR BLIP-VQA checkpoint at {BLIP_VQA_RSVQA_DIR}; "
                f"falling back to {BLIP_VQA_BASE_ID}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            vqa = BlipForQuestionAnswering.from_pretrained(BLIP_VQA_BASE_ID)
            _active_vqa_model_id = BLIP_VQA_BASE_ID
    else:
        vqa = BlipForQuestionAnswering.from_pretrained(BLIP_VQA_BASE_ID)
        _active_vqa_model_id = BLIP_VQA_BASE_ID

    if (
        _active_vqa_model_id == BLIP_VQA_BASE_ID
        and BLIP_VQA_LORA_DIR.exists()
        and any(BLIP_VQA_LORA_DIR.iterdir())
    ):
        from peft import PeftModel

        vqa = PeftModel.from_pretrained(vqa, str(BLIP_VQA_LORA_DIR))
        _active_vqa_model_id = f"{BLIP_VQA_BASE_ID} + models/blip_vqa_lora"
    caption = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, vqa.to(device).eval(), caption.to(device).eval()


@lru_cache(maxsize=1)
def load_clip_model() -> tuple[Any, Any, str]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    checkpoint = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(checkpoint)
    model = CLIPModel.from_pretrained(checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, model.to(device).eval(), device
