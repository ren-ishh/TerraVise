# TerraVise

TerraVise is a satellite imagery workspace for comparing scenes, measuring pixel values and asking questions. A query router selects a specialist for visual question answering, image captioning, zero-shot grounding, bi-temporal change analysis, or optical–SAR fusion. Every result includes visual evidence, a confidence definition, and an execution trace.

Repository: <https://github.com/ren-ishh/TerraVise>

## Start with an image

Select **Scene matches** for ranked aerial categories. Choose **Focus area** to inspect one part of an optical image. With two aligned optical images, use **Green cover change** to compare gains and losses or ask “Has forest cover changed?” in Auto. [Model setup, limitations and reproducible checks](docs/EVIDENCE.md) explain what the rankings and overlays measure.

The on-device edition uses a compact ten-class EuroSAT classifier and browser measurements. The server edition below runs the larger models and handles open-ended questions.

## Status

- FastAPI serves the workspace with no frontend build step. The base install supports image statistics, visible green excess, pixel difference maps and radar composites.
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

Open <http://localhost:4000>. Start with **Nile Delta** and press the arrow to run the green excess measurement. Model-backed analysis requires `requirements-ai.txt`; the first request downloads checkpoints from Hugging Face and needs network access. GPU support is optional for inference and most useful for training.

## Workspace

- Add, drop or paste one or two PNG, JPEG or GeoTIFF images (up to 25 MiB and 25 megapixels per image). The server receives images for previews and again when running analysis. It processes uploaded files for the request. This app has no authentication layer, so use a trusted network or authenticated reverse proxy.
- Choose **Auto detect** to ask a question. Single-image samples start in Auto with a suggested measurement that you can replace with a question. Use the selector to specify a tool directly. For fixed measurements and captions the text serves as a report title. **Compare** has a before/after slider and image order controls. On phones, bottom navigation provides quick access to Analyze, Library, Compare and History; the header menu opens the other pages. Use registered scenes. Resizing does not correct spatial misalignment.
- **Image library** includes four [NASA GIBS Terra MODIS tiles](frontend/assets/scenes/NASA-GIBS.txt) and six pairs from the sample collection. The orbital wallpaper is illustrative and is never used for inference.
- **History** stores report previews, questions and evidence in browser IndexedDB by default. Turn automatic history off or delete local reports in **Settings**. Export reports before clearing site data. The profile, preferences, activity and bookmarks are local to this browser. There is no account sync.
- **Analytics** summarizes retained reports only. Use CSV for timing data, JSON for a report with evidence, and PNG for the evidence image. Downloaded reports can contain sensitive imagery.

### API

`POST /api/preview` accepts multipart `image` and `modality` and returns dimensions and a PNG preview. `POST /api/ask` accepts `query`, `image1`, optional `image2`, `modality1`, `modality2` and an optional `task`. The task can be `auto` (default), `scene`, `statistics`, `green`, `green_change`, `difference`, `composite`, `vqa`, `captioning`, `grounding`, `change_detection` or `optical_sar`. For one optical image you can also send `region` as a JSON array of normalized edges such as `[0,0,0.5,1]` for the left half. See `/docs` for the interactive API.

Display measurements use a preview up to 1024 pixels on the longest side. The green threshold is 2G − R − B > 30, and the RGB difference threshold is mean absolute channel difference > 30 on an 8-bit scale. These describe displayed color and cannot establish vegetation health or physical land change. The false-color composite places radar intensity in red and optical brightness in green and blue. It is separate from checkpoint-based fusion classification. Measurements report null confidence and explain the method.

## Tests

Fast offline suite (no GPU or large model downloads):

```bash
pytest -v -m "not integration"
```

Real-tool integration checks (may download Hugging Face models and needs `requirements-ai.txt`):

```bash
pytest -v -m integration
```

For a browser smoke test with the server running on port 4000, use a separate shell from the project root. Set `TERRAVISE_URL` for a different local port.

```bash
pip install playwright
python -m playwright install chromium
python scripts/check_workspace.py
python scripts/check_mobile_workspace.py
python scripts/check_chat_history.py
# Requires the RemoteCLIP dependencies and weights
python scripts/check_focus.py
```

Default tests use generated fixtures. The RemoteCLIP integration test uses the bundled optical airport image and skips when the pinned model is unavailable. The integration tests skip fusion-only checks when the trained checkpoint is present and cover the missing-checkpoint fallback when it is absent.

## Shared specialist contract

Every specialist tool returns a dictionary with these four required keys:

| Key | Meaning |
| --- | --- |
| `answer` | Human-readable result or an explicit setup/blocked message. |
| `evidence_image` | PIL image for the API to overlay/serialize, or `None` when no honest evidence exists. The API returns a `data:image/png;base64,...` URL. |
| `confidence` | Computed float clamped to `[0.0, 1.0]` when a calibrated score exists. Captioning and VQA report mean token-level generation probability, not a calibrated semantic-accuracy score. |
| `confidence_definition` | Plain-language explanation of what the score does and does not mean. |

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

The historical 2k run reported 73.91% strict exact match and 23.08% numeric accuracy. The full-release V2 report in PR #23 records 74.01% overall and 25.29% numeric accuracy on 10,005 validation questions; the 85% overall and 60% numeric targets are still unmet. The submitted logs are in `evaluation/rsvqa_training_metrics.json`; earlier 2k results are archived in `evaluation/archive/`. The V2 weights remain an external artifact, and this merge did not independently rerun inference.

## Demo samples

| Folder | Purpose | Status |
| --- | --- | --- |
| `samples/optical/` | Single-image VQA, captioning, grounding | Waiting for final curated images from `SatQuery_Shared_Artifacts/samples/`; `.gitkeep` keeps the folder |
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

### Scene and land-use classification

| Task | Evaluation set | Result |
| --- | --- | --- |
| 45-way scene ranking | 900 RESISC45 validation images, 20 per class | RemoteCLIP 66.00% first choice, 87.11% within three. Baseline CLIP 60.67% and 83.22%. |
| 10-way on-device land use | 5,400 EuroSAT RGB test tiles | 5,153 correct (95.43%) |

These are different tasks with different class sets. Neither measures open-ended visual question answering. The [evidence guide](docs/EVIDENCE.md) includes reproducible commands, class-specific failure cases and score interpretation.

### Other benchmarks

| Benchmark | Split / model | Evaluated samples | Result | Status |
| --- | --- | ---: | --- | --- |
| RSVQA-LR (2k historical) | Image-held-out validation | 391 | exact match 73.91%, relaxed match 74.94% | Archived |
| RSVQA-LR full V2 | Official validation; PR #23 report | 10,005 | exact match 74.01%, relaxed match 74.39% | Reported; not rerun here |
| CDVQA | TEOChatlas evaluation, CLIP patch feature difference and zero-shot similarity | 200 QA pairs; 1,936 images verified | exact match 35.00% | Evaluated |
| VRSBench | Validation, `Salesforce/blip-vqa-base`; 250 images | 1,016 QA pairs | exact match 41.63%, relaxed match 47.44% | Evaluated |

RSVQA-LR accuracy is below the guide's separate 85% gate for Member 2's training PR. The report and split manifests for all four benchmarks are in `evaluation/`; do not treat the RSVQA result as meeting that gate.

## Repository map

- `backend/main.py` — FastAPI app, `/api/ask`, `/api/health`, static frontend server
- `agent/` — router, validation, trace logger, model cache, specialist tools
- `preprocessing/` — GeoTIFF/SAR/optical loading, normalization, pair resizing
- `scripts/` — fusion training and benchmark evaluation commands
- `evaluation/` — committed metrics, split manifests, training curve, provenance
- `samples/` — small demo pairs and sample-input guidance
- `tests/` — offline pipeline tests plus optional integration checks
- `models/` — local-only checkpoint placement (weights are never committed)
- `frontend/` — TerraVise workspace, local Inter font and Lucide icons with licenses in assets/

## Demo rehearsal

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for the 5-minute rehearsal script: exact prompts, expected outputs for all five routes, failure fallbacks, and judge Q&A.

## Team workflow

See [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) for ownership, branch/PR rules, milestone gates, and the first-session checklist.

## Known limitations

- Simple unqualified presence/count and selected scene-level paraphrases share a canonical VQA prompt. The trace includes the original question and the actual model prompt. Questions with different subjects, qualifiers, negation or spatial relations are not merged. A response of the wrong answer type is reported as uncertain, not invented or coerced into a prediction.
- Canonical wording improves repeatability, not factual accuracy. The fine-tuned RSVQA checkpoint is required for the reported satellite-specific benchmark; the general model fallback is labeled in the trace. Free-form, compound, and precise counting questions remain model-limited. Paired-image tools measure visual changes or perform fusion. Auto can match a single supported subject across dates. General pair reasoning requires the optional local Qwen model.

- Change-detection captions are model-generated and can be inaccurate on aerial imagery; treat them as a visual-change hint, not a semantic change classification.
- Captioning reports mean token-level generation probability; it is not a calibrated semantic-accuracy score.
- Optical–SAR fusion predictions require the trained checkpoint; without it, the app reports the setup requirement.
- GeoTIFF preprocessing produces display/CLIP-ready previews, not radiometrically calibrated surface reflectance.
- Model checkpoints download from Hugging Face on first use and may be large.
