# SatQuery AI (TerraVise)

SatQuery AI is an interactive assistant for satellite imagery. A query router selects a specialist for visual question answering, image captioning, zero-shot grounding, bi-temporal change analysis, or optical–SAR fusion. Every result includes visual evidence, a confidence definition, and an execution trace.

Repository: <https://github.com/ren-ishh/TerraVise>

## Status

- FastAPI backend serves the HTML/CSS/JS frontend in `frontend/` (this is a FastAPI + static-frontend app, not Streamlit).
- Semantic query router with keyword fallback, upload validation for GeoTIFF/PNG/JPEG, and modality checks.
- BLIP VQA/captioning, CLIP patch grounding, and CLIP feature-difference change detection are wired.
- Optical–SAR fusion is implemented but needs the trained `models/optical_sar_fusion.pt` checkpoint. Without it, the API returns an explicit setup message instead of a fabricated prediction.
- Pipeline tests cover health/UI, router classification, validation errors, mocked dispatch, trace/report shape, and optional real-model integration checks.

## Clean-machine setup

Python 3.10 or newer is required. From a clean machine:

```bash
git clone https://github.com/ren-ishh/TerraVise.git
cd TerraVise

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip

# API, image I/O, and test tooling
pip install -r requirements.txt
pip install -r requirements-test.txt

# Optional: model inference/training (large downloads)
pip install -r requirements-ai.txt

uvicorn backend.main:app --reload --port 4000
```

Open <http://localhost:4000>. The lightweight install can validate uploads and route queries (`GET /api/health` reports each capability flag, all `false` without the AI dependencies, and model-backed routes return a clean `503`). Model-backed analysis requires `requirements-ai.txt`; the first request downloads checkpoints from Hugging Face and needs network access. GPU support is optional for inference and most useful for training.

API errors always use one shape, `{"error": "<message>"}`, including framework errors (404/405/missing form fields). Responses carry security headers (`X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options`, `Permissions-Policy`, and a self-only Content-Security-Policy; `/docs` and `/redoc` are CSP-exempt because FastAPI's Swagger/ReDoc pages load CDN assets). Uploads are capped at 2 images (`image1`/`image2`, or the legacy `image_a`/`image_b` aliases — not both), 32 MiB each / 64 MiB total, and a 1000-character question.

## Tests

Fast offline suite (no GPU or large model downloads):

```bash
pytest -v -m "not integration"
```

Real-tool integration checks (may download Hugging Face models and needs `requirements-ai.txt`):

```bash
pytest -v -m integration
```

Tests live in `tests/` (`test_pipeline.py`, `test_manual_compliance.py`, `test_frontend_contract.py`, `test_readiness.py`, `test_rsvqa_training.py`). They generate small in-memory PNG fixtures, so they do not require populated `samples/` folders. The integration tests skip fusion-only checks when the trained checkpoint is present and cover the missing-checkpoint fallback when it is absent.

## Shared specialist contract

Every specialist tool returns a dictionary with these four required keys:

| Key | Meaning |
| --- | --- |
| `answer` | Human-readable result or an explicit setup/blocked message. |
| `evidence_image` | PIL image for the API to overlay/serialize, or `None` when no honest evidence exists. The API returns a `data:image/png;base64,...` URL. |
| `confidence` | Computed float clamped to `[0.0, 1.0]` when a calibrated score exists. Captioning reports mean token-level generation probability, which is not a calibrated semantic-accuracy score. |
| `confidence_definition` | Plain-language explanation of what the score does and does not mean. |

### Per-tool confidence definitions

Confidence is **not** one shared scale: each tool reports a different quantity, always paired with its definition in the response. None of these is a calibrated probability that the answer is correct.

| Tool | Confidence reported | What it does **not** mean |
| --- | --- | --- |
| VQA (BLIP-VQA) | Mean softmax probability across generated answer tokens | Not calibrated answer correctness; short answers (e.g. yes/no) inflate it |
| Captioning (BLIP captioning) | Mean softmax probability across generated caption tokens (token-softmax confidence) | Not semantic caption accuracy |
| Grounding (CLIP, via `/api/ask`) | Peak CLIP cosine similarity across the image grid patches (clamped to [0, 1]); raw cosine `grid_scores` are also returned | Patch relevance only, not object-detection confidence; a box is always returned even for absent objects |
| Change detection (CLIP) | Mean normalized L2 distance (`diff / 2.0`, in `[0, 1]`) of CLIP patch embeddings over regions above the mean+std threshold; `0.0` if no patch exceeds it | Visual feature divergence, not semantic change certainty |
| Optical–SAR fusion | Top predicted BigEarthNet class probability (sigmoid output); `0.0` with an explicit setup message when the checkpoint is missing | Multi-label probabilities do not sum to 1.0; not overall prediction correctness |

The API adds an execution `trace` with `task_detected`, `router_confidence`, `model_used`, `input_images`, `validation_status`, `warnings`, `latency_ms`, and router-score details.

## File ownership

| Owner | Files |
| --- | --- |
| Member 1 — Lead / integration | `backend/main.py`, `frontend/`, `agent/router.py`, `agent/validation.py`, `agent/trace_logger.py`, `agent/tools/model_cache.py`, `tests/`, `samples/`, `README.md`, `docs/`, `requirements*.txt` |
| Member 2 — Single-image specialists | `agent/tools/single_image.py` (VQA, captioning, grounding) |
| Member 3 — Paired imagery and evaluation | `agent/tools/paired_image.py`, `preprocessing/`, `scripts/`, `evaluation/`, `models/` (weights local/Drive only) |

Do not edit another owner's files without coordination. Open small PRs into protected `main`; do not commit datasets, `.env` files, or model weights.

## Model checkpoint placement

All trained weights are stored outside Git. From the `SatQuery_Shared_Artifacts/models/` folder on the shared Drive, place the files at these paths:

```text
models/optical_sar_fusion.pt
models/blip_vqa_rsvqa/config.json
models/blip_vqa_rsvqa/model.safetensors
models/blip_vqa_rsvqa/val_split.json
```

Extract `blip_vqa_rsvqa.zip` directly into `models/blip_vqa_rsvqa/` so the files above are not nested one folder deeper. `model_cache.py` selects this fine-tuned checkpoint for VQA when its config and model weights are present; otherwise it uses `Salesforce/blip-vqa-base`. BLIP-VQA and captioning models, plus CLIP, are cached in memory after first load.

After syncing the Drive folder locally, install the checkpoints with:

```bash
mkdir -p models/blip_vqa_rsvqa
unzip /path/to/SatQuery_Shared_Artifacts/models/blip_vqa_rsvqa.zip -d models/blip_vqa_rsvqa
cp /path/to/SatQuery_Shared_Artifacts/models/optical_sar_fusion.pt models/optical_sar_fusion.pt
test -f models/blip_vqa_rsvqa/model.safetensors
test -f models/blip_vqa_rsvqa/config.json
test -f models/blip_vqa_rsvqa/val_split.json
```

`optical_sar_fusion.pt` is about 705 MB. These artifacts must never be committed. Add `models/blip_vqa_rsvqa/` to `.git/info/exclude` for a local-only safeguard; the fusion checkpoint is already covered by `.gitignore`. The training curve, benchmark metrics, and split manifests are committed under `evaluation/`. If the fusion checkpoint is missing, `/api/ask` returns a clear setup message with `confidence = 0.0` and no prediction.

## Adaptation honesty note

The recorded RSVQA-LR checkpoint (`models/blip_vqa_rsvqa`) is a **fine-tuned** BLIP-VQA model, not a LoRA adapter: `evaluation/rsvqa_training_metrics.json` records 275,139,644 trainable of 361,230,140 parameters with the vision encoder frozen (`unfreeze_vision_layers: 0`). No LoRA adapter is part of the recorded deliverable, so describe it as "fine-tuned BLIP-VQA", not "LoRA-adapted". Likewise the GUI is FastAPI + HTML/CSS/JS, not Streamlit.

## Full RSVQA-LR training

The default training source remains the 2k Hugging Face subset. To train on the authors' full release, download the `Images_LR.zip` archive and the train/validation JSON files from [Zenodo record 6344334](https://zenodo.org/records/6344334) into `datasets/rsvqa_lr_full/`:

```bash
mkdir -p datasets/rsvqa_lr_full
curl -fL 'https://zenodo.org/api/records/6344334/files/Images_LR.zip/content' -o /tmp/Images_LR.zip
unzip -q /tmp/Images_LR.zip -d datasets/rsvqa_lr_full

for name in \
  LR_split_train_images.json LR_split_train_questions.json LR_split_train_answers.json \
  LR_split_val_images.json LR_split_val_questions.json LR_split_val_answers.json; do
  curl -fL "https://zenodo.org/api/records/6344334/files/${name}/content" \
    -o "datasets/rsvqa_lr_full/${name}"
done
```

Then run the full-data training on a Kaggle GPU T4 x2 runtime. The loader checks that the release is complete and that train and validation image hashes are disjoint. It uses both visible GPUs when available and writes a normalized `DatasetDict` to `datasets/rsvqa_lr`, which is the path used by the held-out benchmark command below. If that path already contains the 2k subset, pass `--overwrite-dataset-dir`; the script keeps it as `datasets/rsvqa_lr.2k-backup` before exporting full data.

```bash
python scripts/train_rsvqa.py \
  --dataset-source full \
  --full-dataset-dir datasets/rsvqa_lr_full \
  --dataset-dir datasets/rsvqa_lr \
  --overwrite-dataset-dir \
  --epochs 8 --batch-size 8 --eval-batch-size 16 --grad-accum 2 \
  --lr 3e-5 --vision-lr 1e-5 --unfreeze-vision-layers 4 \
  --require-gpu --gradient-checkpointing

python scripts/evaluate_benchmarks.py \
  --eval-rsvqa --rsvqa-limit 0 \
  --rsvqa-model-path models/blip_vqa_rsvqa \
  --rsvqa-heldout-only --skip-export-samples
```

The current 2k run remains at 73.91% strict held-out exact match and 23.08% numeric accuracy. The full-data target is still pending until a real run exceeds 85% overall and 60% numeric accuracy. Save its actual logs in `evaluation/rsvqa_training_metrics.json`; keep the checkpoint and full dataset out of Git.

## Demo samples

| Folder | Purpose | Status |
| --- | --- | --- |
| `samples/optical/` | Single-image VQA, captioning, grounding | Populated: `optical_01.jpg`–`optical_03.jpg`, but their provenance is **not recorded** in `samples/samples_manifest.json`; each file is ~11–12 MB, so do not add more large images without compressing them first |
| `samples/change_pair/` | Aligned before/after pairs | Populated (S2Looking / xBD demo pairs) |
| `samples/optical_sar_pair/` | Aligned optical/SAR pairs | Populated (BigEarthNet test tiles, including GeoTIFF) |

See `samples/README.md` for naming and provenance guidance. `samples/samples_manifest.json` records the committed demo pairs.

## Benchmark & evaluation

These numbers come only from committed artifacts in `evaluation/`. See `evaluation/README.md` for commands, split manifests, checkpoint hash, and provenance.

### BigEarthNet optical–SAR fusion

Checkpoint: `models/optical_sar_fusion.pt` (local/Drive only) · 17 active classes · threshold `0.50`

| Split | Label accuracy | Exact match | Micro-F1 | Macro-F1 | mAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation before training (500) | 0.6802 | 0.0000 | 0.3171 | 0.1311 | 0.2396 |
| Validation after training, best epoch 6 (500) | 0.8927 | 0.2660 | 0.7422 | 0.4930 | 0.6090 |
| Held-out `test` (500) | 0.8652 | 0.1160 | 0.7142 | 0.4954 | 0.5892 |

### Other benchmarks

| Benchmark | Split / model | Evaluated samples | Result | Status |
| --- | --- | ---: | --- | --- |
| RSVQA-LR | Image-held-out validation, `models/blip_vqa_rsvqa` | 391 | exact match 73.91%, relaxed match 74.94% | Evaluated |
| CDVQA | TEOChatlas evaluation split; CLIP patch feature difference + zero-shot similarity (a CLIP hybrid, not a vision-language model answering freely) | 200 questions over only **5 image pairs** (1,936 images verified present in the local dataset, not all evaluated) | exact match 35.00% | Evaluated, small-sample caveat |
| VRSBench | Validation, **base** `Salesforce/blip-vqa-base` (not the RSVQA-fine-tuned checkpoint); 250 images | 1,016 QA pairs | exact match 41.63%, relaxed match 47.44% | Evaluated (base model) |

RSVQA-LR accuracy is below the guide's separate 85% gate for Member 2's training PR. The report and split manifests for all four benchmarks are in `evaluation/`; do not treat the RSVQA result as meeting that gate. CDVQA's 35.00% rests on 200 questions over only 5 image pairs, so it is a smoke-scale result, not a full-split score; VRSBench was run with the base BLIP-VQA model, so it measures the unfine-tuned baseline, not our adapted checkpoint.

## Repository map

- `backend/main.py` — FastAPI app, `/api/ask`, `/api/health`, static frontend server
- `agent/` — router, validation, trace logger, model cache, specialist tools
- `preprocessing/` — GeoTIFF/SAR/optical loading, normalization, pair resizing
- `scripts/` — fusion training and benchmark evaluation commands
- `evaluation/` — committed metrics, split manifests, training curve, provenance
- `samples/` — small demo pairs and sample-input guidance
- `tests/` — offline pipeline tests plus optional integration checks
- `models/` — local-only checkpoint placement (weights are never committed)
- `frontend/` — HTML/CSS/JS interface connected to the API

## Demo rehearsal

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for the 5-minute rehearsal script: exact prompts, expected outputs for all five routes, failure fallbacks, and judge Q&A.

## Project documents

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — actual system architecture (Mermaid) and data flow
- [docs/FINAL_CHECKLIST.md](docs/FINAL_CHECKLIST.md) — manual Part 23 deliverables mapped to evidence, status, and blockers
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — fixes for the real FastAPI/BLIP/CLIP stack
- [docs/PRESENTATION_OUTLINE.md](docs/PRESENTATION_OUTLINE.md) — 12-slide outline using only verified numbers
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) — 5-minute live demo rehearsal script

## Team workflow

See [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) for ownership, branch/PR rules, milestone gates, and the first-session checklist.

## Known limitations

- Change-detection captions are model-generated and can be inaccurate on aerial imagery; treat them as a visual-change hint, not a semantic change classification.
- Captioning reports mean token-level generation probability; it is not a calibrated semantic-accuracy score.
- Optical–SAR fusion predictions require the trained checkpoint; without it, the app reports the setup requirement.
- CDVQA was evaluated on 200 questions over only 5 image pairs with a CLIP hybrid method; VRSBench used the base (unfine-tuned) BLIP-VQA model. Neither number is a full-split score for the adapted system.
- RSVQA-LR numeric/counting accuracy is weak (23.08% exact match, n=117) even though yes/no accuracy is 95.54% (n=269).
- `samples/optical/optical_01.jpg`–`optical_03.jpg` have no recorded provenance in `samples/samples_manifest.json` and are ~11–12 MB each; verify source/licence before redistributing them.
- GeoTIFF preprocessing produces display/CLIP-ready previews, not radiometrically calibrated surface reflectance.
- Model checkpoints download from Hugging Face on first use and may be large.
