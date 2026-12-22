"""Lazy, process-wide loading for the pretrained specialist models."""

from __future__ import annotations

import json
import re
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
BLIP_VQA_RSVQA_DIR = ROOT_DIR / "models" / "blip_vqa_rsvqa"
BLIP_VQA_LORA_DIR = ROOT_DIR / "models" / "blip_vqa_lora"
BLIP_VQA_BASE_ID = "Salesforce/blip-vqa-base"
BLIP_CAPTION_ID = "Salesforce/blip-image-captioning-base"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
BLIP_VQA_RSVQA_MODEL_ID = "models/blip_vqa_rsvqa"
_active_vqa_model_id = BLIP_VQA_BASE_ID

_SAFE_TARGET_MODULE = re.compile(r"^[A-Za-z0-9_.-]+$")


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


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == value
        and value not in (float("inf"), float("-inf"))
    )


def validate_lora_adapter(path: Path | None = None) -> bool:
    """Return whether a local LoRA adapter is structurally safe to attempt.

    This is intentionally conservative: a safetensors adapter (never a
    pickle ``.bin``), a parseable ``adapter_config.json`` declaring a LoRA
    adapter for the BLIP-VQA base model, and sane rank/alpha/dropout/target
    settings. Anything else is ignored and the base model is used instead.
    """
    path = path or BLIP_VQA_LORA_DIR
    config_path = path / "adapter_config.json"
    weights_path = path / "adapter_model.safetensors"
    if not path.is_dir() or not config_path.is_file() or not weights_path.is_file():
        return False
    if weights_path.stat().st_size <= 0:
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(config, dict):
        return False
    if str(config.get("peft_type", "")).upper() != "LORA":
        return False
    base_model = config.get("base_model_name_or_path")
    if base_model not in (None, "", BLIP_VQA_BASE_ID):
        return False
    rank = config.get("r")
    if not isinstance(rank, int) or isinstance(rank, bool) or not 1 <= rank <= 256:
        return False
    alpha = config.get("lora_alpha")
    if not _is_finite_number(alpha) or not 0 < float(alpha) <= 4096:
        return False
    dropout = config.get("lora_dropout", 0.0)
    if not _is_finite_number(dropout) or not 0.0 <= float(dropout) <= 0.9:
        return False
    target_modules = config.get("target_modules")
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    if (
        not isinstance(target_modules, (list, tuple, set))
        or not target_modules
        or len(target_modules) > 64
        or any(
            not isinstance(module, str)
            or not module
            or len(module) > 128
            or not _SAFE_TARGET_MODULE.match(module)
            or ".." in module
            for module in target_modules
        )
    ):
        return False
    task_type = config.get("task_type")
    if task_type not in (None, "", "CAUSAL_LM", "SEQ_2_SEQ_LM", "FEATURE_EXTRACTION"):
        return False
    return True


def _lora_dir_has_content(path: Path | None = None) -> bool:
    path = path or BLIP_VQA_LORA_DIR
    try:
        return path.is_dir() and any(path.iterdir())
    except OSError:
        return False


def model_capability_flags() -> dict[str, bool]:
    """Cheap filesystem capability flags; never loads or downloads a model."""
    return {
        "blip_vqa_local_checkpoint": _has_local_vqa_checkpoint(),
        "blip_vqa_lora_adapter": validate_lora_adapter(),
        "optical_sar_fusion_checkpoint": (
            ROOT_DIR / "models" / "optical_sar_fusion.pt"
        ).is_file(),
    }


def get_active_blip_vqa_model_id() -> str:
    """Return the checkpoint actually loaded by the process-wide BLIP-VQA cache."""
    return _active_vqa_model_id


@lru_cache(maxsize=1)
def load_blip_models() -> tuple[Any, Any, Any]:
    global _active_vqa_model_id

    import torch
    from transformers import BlipForConditionalGeneration, BlipForQuestionAnswering, BlipProcessor

    processor = BlipProcessor.from_pretrained(
        BLIP_VQA_BASE_ID,
        trust_remote_code=False,
    )
    if _has_local_vqa_checkpoint():
        try:
            vqa = BlipForQuestionAnswering.from_pretrained(
                str(BLIP_VQA_RSVQA_DIR),
                local_files_only=True,
                trust_remote_code=False,
            )
            _active_vqa_model_id = BLIP_VQA_RSVQA_MODEL_ID
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.warn(
                f"Could not load local RSVQA-LR BLIP-VQA checkpoint at {BLIP_VQA_RSVQA_DIR}; "
                f"falling back to {BLIP_VQA_BASE_ID}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            vqa = BlipForQuestionAnswering.from_pretrained(
                BLIP_VQA_BASE_ID,
                trust_remote_code=False,
            )
            _active_vqa_model_id = BLIP_VQA_BASE_ID
    else:
        vqa = BlipForQuestionAnswering.from_pretrained(
            BLIP_VQA_BASE_ID,
            trust_remote_code=False,
        )
        _active_vqa_model_id = BLIP_VQA_BASE_ID

    if _active_vqa_model_id == BLIP_VQA_BASE_ID and _lora_dir_has_content():
        if validate_lora_adapter():
            try:
                from peft import PeftModel

                vqa = PeftModel.from_pretrained(
                    vqa,
                    str(BLIP_VQA_LORA_DIR),
                    local_files_only=True,
                )
                _active_vqa_model_id = f"{BLIP_VQA_BASE_ID} + models/blip_vqa_lora"
            except Exception as exc:
                # Keep the already-loaded base model; a broken adapter must
                # not take VQA down or be reported as the active model.
                warnings.warn(
                    f"Could not load LoRA adapter at {BLIP_VQA_LORA_DIR}; "
                    f"using {BLIP_VQA_BASE_ID} without it: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _active_vqa_model_id = BLIP_VQA_BASE_ID
        else:
            warnings.warn(
                f"Ignoring invalid or incomplete LoRA adapter at {BLIP_VQA_LORA_DIR}; "
                f"using {BLIP_VQA_BASE_ID} without it.",
                RuntimeWarning,
                stacklevel=2,
            )
    caption = BlipForConditionalGeneration.from_pretrained(
        BLIP_CAPTION_ID,
        trust_remote_code=False,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, vqa.to(device).eval(), caption.to(device).eval()


@lru_cache(maxsize=1)
def load_clip_model() -> tuple[Any, Any, str]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(
        CLIP_MODEL_ID,
        trust_remote_code=False,
    )
    model = CLIPModel.from_pretrained(
        CLIP_MODEL_ID,
        trust_remote_code=False,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, model.to(device).eval(), device
