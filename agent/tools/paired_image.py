"""Paired-image bi-temporal change detection and optical–SAR fusion tools."""

from __future__ import annotations

from functools import lru_cache
import json
import math
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from agent.tools.model_cache import load_blip_models, load_clip_model
from preprocessing.image_io import CLIP_IMAGE_SIZE, ImageSource, load_rgb, resize_pair, to_clip_array

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allows server startup before AI deps install
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_MAX_ANALYSIS_DIM = 1024
DEFAULT_CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DEFAULT_FUSION_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "optical_sar_fusion.pt"
DEFAULT_FUSION_METRICS_PATH = (
    Path(__file__).resolve().parents[2] / "evaluation" / "optical_sar_training_metrics.json"
)

BIGEARTHNET_19_CLASSES: tuple[str, ...] = (
    "Agro-forestry areas",
    "Arable land",
    "Beaches, dunes, sands",
    "Broad-leaved forest",
    "Coastal wetlands",
    "Complex cultivation patterns",
    "Coniferous forest",
    "Industrial or commercial units",
    "Inland waters",
    "Inland wetlands",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Marine waters",
    "Mixed forest",
    "Moors, heathland and sclerophyllous vegetation",
    "Natural grassland and sparsely vegetated areas",
    "Pastures",
    "Permanent crops",
    "Transitional woodland, shrub",
    "Urban fabric",
)



# Only CLIP checkpoints whose vision architecture this code is known to
# construct may be named by a fusion checkpoint. A checkpoint must never be
# able to point the loader at an arbitrary local path or remote repository.
ALLOWED_CLIP_MODEL_IDS = frozenset(
    {
        DEFAULT_CLIP_MODEL_ID,
        "openai/clip-vit-base-patch16",
        "openai/clip-vit-large-patch14",
    }
)
_FUSION_CHECKPOINT_KEYS = frozenset(
    {
        "model_state_dict",
        "clip_model_name",
        "clip_vision_config",
        "class_names",
        "hidden_dim",
        "dropout",
        "threshold",
        "metrics",
        "training_config",
    }
)
_CLIP_VISION_CONFIG_KEYS = frozenset(
    {
        "_attn_implementation",
        "_attn_implementation_autoset",
        "_name_or_path",
        "architectures",
        "attention_dropout",
        "dtype",
        "hidden_act",
        "hidden_size",
        "image_size",
        "initializer_factor",
        "initializer_range",
        "intermediate_size",
        "layer_norm_eps",
        "model_type",
        "num_attention_heads",
        "num_channels",
        "num_hidden_layers",
        "patch_size",
        "projection_dim",
        "torch_dtype",
        "transformers_version",
    }
)


# Standard transformers 4.x PretrainedConfig boilerplate keys that appear in
# CLIPVisionConfig.to_dict() output; validated as harmless metadata and stripped
# before constructing CLIPVisionConfig. Keys like auto_map remain rejected.
_IGNORED_CLIP_VISION_CONFIG_KEYS = frozenset(
    {
        "add_cross_attention",
        "bad_words_ids",
        "begin_suppress_tokens",
        "bos_token_id",
        "chunk_size_feed_forward",
        "cross_attention_hidden_size",
        "decoder_start_token_id",
        "diversity_penalty",
        "do_sample",
        "dropout",
        "early_stopping",
        "encoder_no_repeat_ngram_size",
        "eos_token_id",
        "exponential_decay_length_penalty",
        "finetuning_task",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "id2label",
        "is_decoder",
        "is_encoder_decoder",
        "label2id",
        "length_penalty",
        "max_length",
        "min_length",
        "no_repeat_ngram_size",
        "num_beam_groups",
        "num_beams",
        "num_return_sequences",
        "output_attentions",
        "output_hidden_states",
        "output_scores",
        "pad_token_id",
        "prefix",
        "problem_type",
        "pruned_heads",
        "remove_invalid_values",
        "repetition_penalty",
        "return_dict",
        "return_dict_in_generate",
        "sep_token_id",
        "suppress_tokens",
        "task_specific_params",
        "temperature",
        "tf_legacy_loss",
        "tie_encoder_decoder",
        "tie_word_embeddings",
        "tokenizer_class",
        "top_k",
        "top_p",
        "torchscript",
        "typical_p",
        "use_bfloat16",
    }
)


def _checkpoint_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Fusion checkpoint {name} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Fusion checkpoint {name} must be finite.")
    return number


def _validate_json_like(value: Any, name: str, *, depth: int = 0) -> None:
    """Bound optional checkpoint metadata to plain JSON-like values."""
    if depth > 8:
        raise ValueError(f"Fusion checkpoint {name} is nested too deeply.")
    if value is None or isinstance(value, (str, bool)):
        if isinstance(value, str) and len(value) > 4096:
            raise ValueError(f"Fusion checkpoint {name} contains an over-long string.")
        return
    if isinstance(value, (int, float)):
        _checkpoint_number(value, name)
        return
    if isinstance(value, (list, tuple)):
        if len(value) > 10000:
            raise ValueError(f"Fusion checkpoint {name} is too large.")
        for item in value:
            _validate_json_like(item, name, depth=depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 1000:
            raise ValueError(f"Fusion checkpoint {name} is too large.")
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 256:
                raise ValueError(f"Fusion checkpoint {name} has an invalid key.")
            _validate_json_like(item, name, depth=depth + 1)
        return
    raise ValueError(f"Fusion checkpoint {name} contains a non-plain value.")


def _validate_clip_vision_config(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Fusion checkpoint clip_vision_config must be a mapping or null.")
    unknown = set(value) - _CLIP_VISION_CONFIG_KEYS - _IGNORED_CLIP_VISION_CONFIG_KEYS
    if unknown:
        raise ValueError(
            f"Fusion checkpoint clip_vision_config has unsupported keys: {sorted(unknown)}."
        )
    config = {k: v for k, v in value.items() if k not in _IGNORED_CLIP_VISION_CONFIG_KEYS}
    name_or_path = config.pop("_name_or_path", None)
    if name_or_path not in (None, "") and name_or_path not in ALLOWED_CLIP_MODEL_IDS:
        raise ValueError("Fusion checkpoint clip_vision_config names a disallowed model.")
    # Metadata that can steer model construction/loading is not needed to
    # rebuild the vision encoder from its dimensional config.
    attn_implementation = config.pop("_attn_implementation", None)
    if attn_implementation not in (None, "eager", "sdpa", "flash_attention_2"):
        raise ValueError("Fusion checkpoint clip_vision_config has an unsupported attention implementation.")
    for key in ("architectures", "dtype", "torch_dtype", "transformers_version"):
        config.pop(key, None)
    if "attention_dropout" in config:
        attention_dropout = _checkpoint_number(
            config["attention_dropout"], "clip_vision_config.attention_dropout"
        )
        if not 0.0 <= attention_dropout <= 0.9:
            raise ValueError("Fusion checkpoint clip_vision_config attention_dropout is out of range.")
    if config.get("model_type") not in (None, "clip_vision_model"):
        raise ValueError("Fusion checkpoint clip_vision_config is not a CLIP vision config.")
    if config.get("hidden_act") not in (None, "gelu", "quick_gelu", "relu", "silu"):
        raise ValueError("Fusion checkpoint clip_vision_config has an unsupported activation.")

    positive_int_limits = {
        "hidden_size": 4096,
        "image_size": 1024,
        "intermediate_size": 16384,
        "num_attention_heads": 64,
        "num_channels": 16,
        "num_hidden_layers": 64,
        "patch_size": 256,
        "projection_dim": 4096,
    }
    for key, limit in positive_int_limits.items():
        if key in config:
            item = config[key]
            if isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= limit:
                raise ValueError(f"Fusion checkpoint clip_vision_config {key} is out of range.")
    if (
        "hidden_size" in config
        and "num_attention_heads" in config
        and config["hidden_size"] % config["num_attention_heads"] != 0
    ):
        raise ValueError(
            "Fusion checkpoint clip_vision_config hidden_size must divide by num_attention_heads."
        )
    for key in ("initializer_factor", "initializer_range", "layer_norm_eps"):
        if key in config:
            number = _checkpoint_number(config[key], f"clip_vision_config.{key}")
            if not 0.0 < number <= 10.0:
                raise ValueError(f"Fusion checkpoint clip_vision_config {key} is out of range.")
    if "_attn_implementation_autoset" in config and not isinstance(
        config["_attn_implementation_autoset"], bool
    ):
        raise ValueError("Fusion checkpoint clip_vision_config has an invalid flag.")
    return config


def validate_fusion_checkpoint(checkpoint: Any) -> dict[str, Any]:
    """Validate and normalise an Optical-SAR fusion checkpoint mapping.

    Loading uses ``weights_only=True`` first; this schema/allowlist check is
    the second line of defence before any value can steer model construction.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("Fusion checkpoint must be a mapping.")
    unknown = set(checkpoint) - _FUSION_CHECKPOINT_KEYS
    if unknown:
        raise ValueError(f"Fusion checkpoint has unsupported keys: {sorted(unknown)}.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Fusion checkpoint is missing model_state_dict.")

    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Fusion checkpoint model_state_dict must be a non-empty mapping.")
    if len(state_dict) > 10000:
        raise ValueError("Fusion checkpoint model_state_dict is too large.")
    for key, value in state_dict.items():
        if (
            not isinstance(key, str)
            or len(key) > 512
            or ".." in key
            or not key.startswith(("optical_encoder.", "sar_encoder.", "classifier."))
        ):
            raise ValueError(f"Fusion checkpoint has an unsupported state-dict key: {key!r}.")
        # weights_only loading yields real tensors; shape/dtype checks also
        # let offline tests validate the schema without torch installed.
        if not hasattr(value, "shape") or not hasattr(value, "dtype"):
            raise ValueError(f"Fusion checkpoint state-dict value {key!r} is not a tensor.")

    raw_class_names = checkpoint.get("class_names") or BIGEARTHNET_19_CLASSES
    if isinstance(raw_class_names, (str, bytes)) or not isinstance(
        raw_class_names, (list, tuple)
    ):
        raise ValueError("Fusion checkpoint class_names must be a list of strings.")
    class_names = [str(name).strip() for name in raw_class_names]
    if (
        not 1 <= len(class_names) <= 128
        or any(not name or len(name) > 256 for name in class_names)
        or len(set(class_names)) != len(class_names)
    ):
        raise ValueError("Fusion checkpoint class_names are invalid.")

    clip_model_id = str(checkpoint.get("clip_model_name") or DEFAULT_CLIP_MODEL_ID)
    if clip_model_id not in ALLOWED_CLIP_MODEL_IDS:
        raise ValueError(f"Fusion checkpoint names a disallowed CLIP model: {clip_model_id!r}.")

    hidden_dim = checkpoint.get("hidden_dim", 512)
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or not 2 <= hidden_dim <= 4096:
        raise ValueError("Fusion checkpoint hidden_dim is out of range.")
    dropout = _checkpoint_number(checkpoint.get("dropout", 0.2), "dropout")
    if not 0.0 <= dropout <= 0.9:
        raise ValueError("Fusion checkpoint dropout is out of range.")
    threshold = _checkpoint_number(checkpoint.get("threshold", 0.5), "threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Fusion checkpoint threshold is out of range.")

    for key in ("metrics", "training_config"):
        if key in checkpoint and checkpoint[key] is not None:
            if not isinstance(checkpoint[key], dict):
                raise ValueError(f"Fusion checkpoint {key} must be a mapping.")
            _validate_json_like(checkpoint[key], key)

    return {
        "model_state_dict": state_dict,
        "class_names": class_names,
        "clip_model_name": clip_model_id,
        "clip_vision_config": _validate_clip_vision_config(
            checkpoint.get("clip_vision_config")
        ),
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "threshold": threshold,
        "metrics": checkpoint.get("metrics") or {},
        "training_config": checkpoint.get("training_config") or {},
    }


def load_fusion_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load a fusion checkpoint with pickle code execution disabled."""
    if torch is None:
        raise ImportError("PyTorch is required to load the optical-SAR fusion checkpoint.")
    checkpoint = torch.load(
        str(checkpoint_path),
        map_location="cpu",
        weights_only=True,
    )
    return validate_fusion_checkpoint(checkpoint)


def _resolve_pair(
    image1: ImageSource | Image.Image,
    image2_or_filename1: ImageSource | Image.Image,
    data_b: bytes | bytearray | memoryview | None,
    filename_b: str | None,
    *,
    modality_a: str | None = None,
    modality_b: str | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Load either `(data_a, filename_a, data_b, filename_b)` or `(image1, image2)`."""
    if data_b is not None:
        name_a = str(image2_or_filename1)
        name_b = filename_b or "image2"
        img_a = load_rgb(image1, name_a, modality=modality_a)  # type: ignore[arg-type]
        img_b = load_rgb(data_b, name_b, modality=modality_b)
        return img_a, img_b

    img_a = image1.convert("RGB") if isinstance(image1, Image.Image) else load_rgb(image1, modality=modality_a)
    img_b = (
        image2_or_filename1.convert("RGB")
        if isinstance(image2_or_filename1, Image.Image)
        else load_rgb(image2_or_filename1, modality=modality_b)  # type: ignore[arg-type]
    )
    return img_a, img_b


def _target_pair_size(image_b: Image.Image, grid_size: int) -> tuple[int, int]:
    """Choose an aligned target size on image2's grid that avoids huge PNG payloads."""
    width = max(image_b.width, grid_size)
    height = max(image_b.height, grid_size)
    longest = max(width, height)
    if longest > _MAX_ANALYSIS_DIM:
        scale = _MAX_ANALYSIS_DIM / float(longest)
        width = max(grid_size, round(width * scale))
        height = max(grid_size, round(height * scale))
    return width, height


def run_change_detection(
    image1: ImageSource | Image.Image,
    image2_or_filename1: ImageSource | Image.Image,
    data_b: bytes | bytearray | memoryview | None = None,
    filename_b: str | None = None,
    grid_size: int = 8,
    *,
    modality_a: str | None = None,
    modality_b: str | None = None,
) -> dict[str, Any]:
    """Compare grid_size x grid_size CLIP patch embeddings and caption the highest-change region."""
    if torch is None:
        raise ImportError("PyTorch and Transformers are required for change detection.")
    if grid_size < 1:
        raise ValueError(f"grid_size must be at least 1, got {grid_size}.")

    raw_a, raw_b = _resolve_pair(
        image1,
        image2_or_filename1,
        data_b,
        filename_b,
        modality_a=modality_a,
        modality_b=modality_b,
    )
    target_size = _target_pair_size(raw_b, grid_size)
    image_a, image_b = resize_pair(raw_a, raw_b, size=target_size)
    width, height = image_b.size

    cells_a: list[Image.Image] = []
    cells_b: list[Image.Image] = []
    boxes: list[tuple[int, int, int, int]] = []
    cell_w, cell_h = width / grid_size, height / grid_size
    for row in range(grid_size):
        for col in range(grid_size):
            box = (
                round(col * cell_w),
                round(row * cell_h),
                round((col + 1) * cell_w),
                round((row + 1) * cell_h),
            )
            boxes.append(box)
            cells_a.append(image_a.crop(box))
            cells_b.append(image_b.crop(box))

    processor, model, device = load_clip_model()
    with torch.inference_mode():
        inputs_a = processor(images=cells_a, return_tensors="pt").to(device)
        inputs_b = processor(images=cells_b, return_tensors="pt").to(device)
        raw_feats_a = model.get_image_features(**inputs_a)
        raw_feats_b = model.get_image_features(**inputs_b)
        if not isinstance(raw_feats_a, torch.Tensor):
            raw_feats_a = getattr(raw_feats_a, "image_embeds", getattr(raw_feats_a, "pooler_output", raw_feats_a))
        if not isinstance(raw_feats_b, torch.Tensor):
            raw_feats_b = getattr(raw_feats_b, "image_embeds", getattr(raw_feats_b, "pooler_output", raw_feats_b))
        emb_a = F.normalize(raw_feats_a, dim=-1).cpu().numpy()
        emb_b = F.normalize(raw_feats_b, dim=-1).cpu().numpy()

    diff = np.linalg.norm(emb_a - emb_b, axis=-1)
    threshold = float(diff.mean() + diff.std())
    changed = diff > threshold

    overlay = image_b.convert("RGBA")
    tint = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    tint_draw = ImageDraw.Draw(tint)
    if changed.any():
        max_excess = max(float(diff.max()) - threshold, 1e-6)
        for is_changed, score, box in zip(changed, diff, boxes):
            if is_changed:
                rel = float(np.clip((score - threshold) / max_excess, 0.0, 1.0))
                alpha = int(round(85 + 90 * rel))
                tint_draw.rectangle(box, fill=(255, 40, 30, alpha))

        best_index = int(diff.argmax())
        tint_draw.rectangle(boxes[best_index], outline=(255, 40, 30, 230), width=max(2, width // 160))
        evidence_image = Image.alpha_composite(overlay, tint).convert("RGB")

        blip_processor, _, caption_model = load_blip_models()
        caption_device = next(caption_model.parameters()).device
        with torch.inference_mode():
            captions: list[str] = []
            for crop in (cells_a[best_index], cells_b[best_index]):
                encoded = blip_processor(crop, return_tensors="pt").to(caption_device)
                sequence = caption_model.generate(**encoded, max_new_tokens=40, do_sample=False)
                captions.append(blip_processor.decode(sequence[0], skip_special_tokens=True).strip().rstrip("."))

        row, column = divmod(best_index, grid_size)
        answer = (
            f"The largest feature difference is at row {row + 1}, column {column + 1} from the top left. "
            f"Red marks regions above the scene threshold. "
            f"Model captions for that patch changed from “{captions[0]}” to “{captions[1]}”."
        )
        confidence = float(np.clip(diff[changed].mean() / 2.0, 0.0, 1.0))
        confidence_definition = (
            "Mean normalized L2 distance (diff / 2.0, bounded in [0, 1]) of CLIP patch embeddings "
            "across regions exceeding mean + std; reflects visual feature divergence, not semantic change certainty."
        )
    else:
        evidence_image = image_b.convert("RGB")
        answer = "No region exceeded the mean + std CLIP feature-distance threshold between the two images."
        confidence = 0.0
        confidence_definition = (
            "0.0 because no patch exceeded the mean + std CLIP L2 feature-distance threshold."
        )

    return {
        "metrics": {
            "Patch grid": f"{grid_size} × {grid_size}",
            "Above threshold": f"{int(changed.sum())} / {len(boxes)}",
            "Peak distance": round(float(diff.max()), 4),
            "Threshold": round(threshold, 4),
        },
        "answer": answer,
        "evidence_image": evidence_image,
        "confidence": confidence,
        "confidence_definition": confidence_definition,
        "status": "completed",
    }


if nn is not None:

    class OpticalSARFusion(nn.Module):
        """Dual CLIP vision-encoder fusion model (optical + 3-channel SAR) with MLP classifier."""

        def __init__(
            self,
            num_classes: int = len(BIGEARTHNET_19_CLASSES),
            *,
            clip_model_id: str = DEFAULT_CLIP_MODEL_ID,
            hidden_dim: int = 512,
            dropout: float = 0.2,
            optical_encoder: Any | None = None,
            sar_encoder: Any | None = None,
        ) -> None:
            super().__init__()
            if optical_encoder is None or sar_encoder is None:
                from transformers import CLIPVisionModelWithProjection

                if optical_encoder is None:
                    optical_encoder = CLIPVisionModelWithProjection.from_pretrained(clip_model_id)
                if sar_encoder is None:
                    sar_encoder = CLIPVisionModelWithProjection.from_pretrained(clip_model_id)

            self.clip_model_id = clip_model_id
            self.hidden_dim = hidden_dim
            self.dropout_rate = dropout
            self.num_classes = num_classes
            self.optical_encoder = optical_encoder
            self.sar_encoder = sar_encoder

            embed_dim = int(getattr(self.optical_encoder.config, "projection_dim", 512))
            self.classifier = nn.Sequential(
                nn.Linear(embed_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_classes),
            )

        def _encode(self, encoder: Any, pixel_values: torch.Tensor) -> torch.Tensor:
            out = encoder(pixel_values=pixel_values)
            feats = getattr(out, "image_embeds", None)
            if feats is None:
                feats = getattr(out, "pooler_output", out)
            return F.normalize(feats, dim=-1)

        def forward(
            self,
            optical_pixel_values: torch.Tensor,
            sar_pixel_values: torch.Tensor,
        ) -> torch.Tensor:
            opt_emb = self._encode(self.optical_encoder, optical_pixel_values)
            sar_emb = self._encode(self.sar_encoder, sar_pixel_values)
            fused = torch.cat([opt_emb, sar_emb], dim=-1)
            return self.classifier(fused)

else:  # pragma: no cover

    class OpticalSARFusion:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch and Transformers are required for OpticalSARFusion.")


@lru_cache(maxsize=2)
def _load_fusion_bundle(
    checkpoint_str: str,
    mtime_ns: int,
) -> tuple[Any, list[str], float, str]:
    """Load and cache the trained OpticalSARFusion model and metadata."""
    del mtime_ns  # Used strictly to invalidate cache when checkpoint file is updated.
    checkpoint = load_fusion_checkpoint(checkpoint_str)
    class_names = checkpoint["class_names"]
    clip_model_id = checkpoint["clip_model_name"]
    hidden_dim = checkpoint["hidden_dim"]
    dropout = checkpoint["dropout"]
    threshold = checkpoint["threshold"]
    vision_cfg_dict = checkpoint["clip_vision_config"]

    if isinstance(vision_cfg_dict, dict):
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

        config = CLIPVisionConfig(**vision_cfg_dict)
        model = OpticalSARFusion(
            num_classes=len(class_names),
            clip_model_id=clip_model_id,
            hidden_dim=hidden_dim,
            dropout=dropout,
            optical_encoder=CLIPVisionModelWithProjection(config),
            sar_encoder=CLIPVisionModelWithProjection(config),
        )
    else:
        model = OpticalSARFusion(
            num_classes=len(class_names),
            clip_model_id=clip_model_id,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, class_names, threshold, device


def load_per_class_thresholds(
    class_names: Sequence[str],
    *,
    default_threshold: float = 0.5,
    metrics_path: str | Path | None = None,
) -> tuple[dict[str, float], bool]:
    """Load validated per-class thresholds from training metrics JSON.

    Falls back cleanly to ``default_threshold`` for every class if the metrics
    file is absent, unreadable, malformed, or lacks valid threshold entries.
    """
    fallback = float(default_threshold)
    defaults = {str(name): fallback for name in class_names}
    path = Path(metrics_path) if metrics_path is not None else DEFAULT_FUSION_METRICS_PATH
    if not path.is_file():
        return defaults, False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return defaults, False
    if not isinstance(payload, dict):
        return defaults, False
    raw_thresholds = payload.get("per_class_thresholds")
    if not isinstance(raw_thresholds, dict) or not raw_thresholds:
        return defaults, False

    resolved = dict(defaults)
    loaded_any = False
    for name in class_names:
        key = str(name)
        if key not in raw_thresholds:
            continue
        value = raw_thresholds[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number) and 0.0 <= number <= 1.0:
            resolved[key] = number
            loaded_any = True
    return resolved, loaded_any


def _render_probability_chart(
    class_names: Sequence[str],
    probabilities: Sequence[float],
    threshold: float | Sequence[float] | dict[str, float],
) -> Image.Image:
    """Render a horizontal bar chart of predicted BigEarthNet land-cover probabilities."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    items = list(zip(class_names, probabilities))[:8]
    if isinstance(threshold, dict):
        item_thresholds = [float(threshold.get(name, 0.5)) for name, _ in items]
    elif isinstance(threshold, Sequence) and not isinstance(threshold, (str, bytes)):
        item_thresholds = [float(t) for t in threshold[: len(items)]]
    else:
        item_thresholds = [float(threshold)] * len(items)

    labels = [name[:42] + ("..." if len(name) > 42 else "") for name, _ in reversed(items)]
    values = [float(prob) for _, prob in reversed(items)]
    bar_thresholds = list(reversed(item_thresholds))
    uniform_threshold = (
        len(set(round(t, 6) for t in bar_thresholds)) <= 1
        and len(bar_thresholds) > 0
    )

    fig = Figure(figsize=(8.2, max(3.2, 0.45 * len(labels) + 1.2)), dpi=150)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    colors = ["#22c55e" if v >= t else "#38bdf8" for v, t in zip(values, bar_thresholds)]
    bars = ax.barh(labels, values, color=colors, height=0.62, edgecolor="none")
    if uniform_threshold:
        shared_t = bar_thresholds[0]
        ax.axvline(shared_t, color="#f59e0b", linestyle="--", linewidth=1.2, label=f"Threshold ({shared_t:.2f})")
    else:
        for idx, (bar, t_val) in enumerate(zip(bars, bar_thresholds)):
            y_center = bar.get_y() + bar.get_height() / 2.0
            ax.plot(
                [t_val, t_val],
                [y_center - bar.get_height() * 0.45, y_center + bar.get_height() * 0.45],
                color="#f59e0b",
                linewidth=2.0,
                label="Per-class threshold" if idx == 0 else None,
            )
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Predicted Probability (Sigmoid)", color="#e2e8f0", fontsize=9)
    ax.set_title("Optical–SAR Fusion: Top BigEarthNet Land-Cover Probabilities", color="#f8fafc", fontsize=10.5, pad=10)
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#475569")
    ax.grid(axis="x", color="#334155", linestyle=":", linewidth=0.7, alpha=0.8)

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 0.015, 0.99),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1%}",
            va="center",
            ha="left",
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.legend(loc="lower right", frameon=False, labelcolor="#fbbf24", fontsize=8)
    fig.tight_layout()
    buf = BytesIO()
    canvas.print_png(buf)
    buf.seek(0)
    with Image.open(buf) as chart:
        return chart.convert("RGB").copy()


def _resolve_optical_and_sar(
    image1: ImageSource | Image.Image,
    image2_or_filename1: ImageSource | Image.Image,
    data_b: bytes | bytearray | memoryview | Sequence[str] | None,
    filename_b: str | None,
    modalities: Sequence[str] | None,
) -> tuple[Image.Image, Image.Image]:
    """Load optical and SAR images in the right encoder slots regardless of upload order."""
    resolved_modalities = modalities
    actual_data_b = data_b
    if data_b is not None and not isinstance(data_b, (bytes, bytearray, memoryview)):
        if filename_b is None and resolved_modalities is None:
            resolved_modalities = list(data_b)
            actual_data_b = None

    mod_list = [str(m).strip().lower() for m in (resolved_modalities or ("optical", "sar"))[:2]]
    swap_order = len(mod_list) >= 2 and mod_list[0] == "sar" and mod_list[1] == "optical"

    mod_a = "sar" if swap_order else "optical"
    mod_b = "optical" if swap_order else "sar"
    img_a, img_b = _resolve_pair(
        image1,
        image2_or_filename1,
        actual_data_b,  # type: ignore[arg-type]
        filename_b,
        modality_a=mod_a,
        modality_b=mod_b,
    )
    optical_img, sar_img = (img_b, img_a) if swap_order else (img_a, img_b)
    return resize_pair(optical_img, sar_img, size=CLIP_IMAGE_SIZE)


def run_optical_sar_fusion(
    image1: ImageSource | Image.Image,
    image2_or_filename1: ImageSource | Image.Image,
    data_b: bytes | bytearray | memoryview | Sequence[str] | None = None,
    filename_b: str | None = None,
    modalities: Sequence[str] | None = None,
    *,
    checkpoint_path: str | Path | None = None,
    top_k: int = 5,
    metrics_path: str | Path | None = None,
    _model_bundle: tuple[Any, list[str], float, str] | None = None,
) -> dict[str, Any]:
    """Run BigEarthNet optical–SAR land-cover classification or report missing checkpoint honestly."""
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_FUSION_CHECKPOINT
    if _model_bundle is None and not ckpt.is_file():
        return {
            "answer": (
                "Optical–SAR fusion checkpoint is not loaded yet. Train the dual-encoder model with "
                "scripts/train_optical_sar.py and place the checkpoint at models/optical_sar_fusion.pt "
                "to enable land-cover fusion predictions."
            ),
            "evidence_image": None,
            "confidence": 0.0,
            "confidence_definition": (
                "0.0 because models/optical_sar_fusion.pt is missing and no inference was executed."
            ),
            "status": "blocked",
            "blocked_reason": "fusion_checkpoint_missing",
            "model_used": None,
        }

    if torch is None:
        raise ImportError("PyTorch and Transformers are required for optical–SAR fusion inference.")

    optical_img, sar_img = _resolve_optical_and_sar(
        image1,
        image2_or_filename1,
        data_b,
        filename_b,
        modalities,
    )

    if _model_bundle is not None:
        model, class_names, threshold, device = _model_bundle
    else:
        stat = ckpt.stat()
        model, class_names, threshold, device = _load_fusion_bundle(
            str(ckpt.resolve()),
            stat.st_mtime_ns,
        )

    opt_tensor = torch.from_numpy(to_clip_array(optical_img, size=CLIP_IMAGE_SIZE)).unsqueeze(0).to(device)
    sar_tensor = torch.from_numpy(to_clip_array(sar_img, size=CLIP_IMAGE_SIZE)).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(opt_tensor, sar_tensor)
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

    order = np.argsort(-probs)
    sorted_names = [class_names[int(i)] for i in order]
    sorted_probs = [float(np.clip(probs[int(i)], 0.0, 1.0)) for i in order]

    threshold_map, thresholds_loaded = load_per_class_thresholds(
        class_names,
        default_threshold=threshold,
        metrics_path=metrics_path,
    )
    resolved_metrics_path = Path(metrics_path) if metrics_path is not None else DEFAULT_FUSION_METRICS_PATH
    sorted_thresholds = [threshold_map[name] for name in sorted_names]
    varying_thresholds = len({round(t, 6) for t in sorted_thresholds}) > 1

    positive = [
        (name, prob)
        for name, prob, class_threshold in zip(sorted_names, sorted_probs, sorted_thresholds)
        if prob >= class_threshold
    ]
    if positive:
        summary_items = positive[:top_k]
        answer = "Predicted BigEarthNet land-cover classes: " + ", ".join(
            f"{name} ({prob:.1%})" for name, prob in summary_items
        ) + "."
    else:
        summary_items = list(zip(sorted_names[: min(3, len(sorted_names))], sorted_probs[: min(3, len(sorted_probs))]))
        threshold_desc = (
            "its tuned per-class probability threshold"
            if varying_thresholds
            else f"the {threshold:.2f} probability threshold"
        )
        answer = (
            f"No class exceeded {threshold_desc}; highest-scoring classes: "
            + ", ".join(f"{name} ({prob:.1%})" for name, prob in summary_items)
            + "."
        )

    evidence_image = _render_probability_chart(sorted_names, sorted_probs, threshold=sorted_thresholds)
    confidence = float(sorted_probs[0]) if sorted_probs else 0.0
    confidence_definition = (
        "Top predicted BigEarthNet class probability (sigmoid output in [0, 1]) from the dual-encoder "
        "OpticalSARFusion model; multi-label class probabilities do not sum to 1.0."
    )

    return {
        "answer": answer,
        "evidence_image": evidence_image,
        "confidence": confidence,
        "confidence_definition": confidence_definition,
        "status": "completed",
        "model_used": "BigEarthNet optical-SAR fusion checkpoint",
        "predictions": [
            {"label": name, "probability": prob, "threshold": class_threshold}
            for name, prob, class_threshold in zip(sorted_names, sorted_probs, sorted_thresholds)
        ],
        "threshold": threshold,
        "per_class_thresholds": threshold_map,
        "thresholds_source": str(resolved_metrics_path.name) if thresholds_loaded else "default",
    }


# Backwards-compatible aliases expected by backend/main.py
compare_changes = run_change_detection
fuse_optical_sar = run_optical_sar_fusion
