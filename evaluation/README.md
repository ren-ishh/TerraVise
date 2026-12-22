# TerraVise Paired-Imagery & Benchmark Evaluation Report

All numbers below come from the committed JSON artifacts in this folder
(`benchmark_metrics.json`, `rsvqa_training_metrics.json`,
`optical_sar_training_metrics.json`, `dataset_split_manifests.json`).
Where a result has a scope caveat, the caveat is part of the result — quote
them together.

## 1. Checkpoint Provenance & Hashes

| Artifact | Path | Size | SHA-256 | Storage Policy |
| :--- | :--- | ---: | :--- | :--- |
| Optical–SAR Fusion Checkpoint | `models/optical_sar_fusion.pt` | 705,588,057 bytes | `50cb61893523a1c0996fa99df0f0705d213bd960cbe97a6ef7a8261675e97a98` | Local + Google Drive (**never committed to Git**) |
| Training Curve Plot | `evaluation/optical_sar_training_curve.png` | 97,330 bytes | — | Committed in `evaluation/` |
| Optical–SAR Training Metrics JSON | `evaluation/optical_sar_training_metrics.json` | 5,184 bytes | — | Committed in `evaluation/` |
| RSVQA Training Metrics JSON | `evaluation/rsvqa_training_metrics.json` | 2,957 bytes | — | Committed in `evaluation/` |
| Split Manifests | `evaluation/dataset_split_manifests.json` | 1,006 bytes | — | Committed in `evaluation/` |
| Benchmark Report JSON | `evaluation/benchmark_metrics.json` | 7,757 bytes | — | Committed in `evaluation/` |
| RSVQA held-out split manifest | `models/blip_vqa_rsvqa/val_split.json` | — | — | Local + Google Drive; keep beside the fine-tuned checkpoint |

---

## 2. Dataset Split Manifests

Per `dataset_split_manifests.json`:

| Benchmark | Local Directory | Splits Available | Notes |
| :--- | :--- | :--- | :--- |
| **BigEarthNet (reBEN Lithuania Summer LMDB)** | `datasets/bigearthnet_subset/` | `train`: 4,206 · `validation`: 2,418 · `test`: 2,151 (17 active classes; 8,775 rows total) | Full LMDB + Parquet present locally |
| **RSVQA-LR** | `datasets/rsvqa_lr/` | `dmarsili/RSVQA-LR-2k`, 2,000 rows; image-grouped train/held-out split (1,609 / 391) | Split metadata is saved beside the fine-tuned checkpoint; keep it with the Drive artifact |
| **CDVQA** | `datasets/cdvqa/` | `CDVQA.json`: 39,686 annotation rows; 1,936 external CDVQA images present locally | Images are present; the saved evaluation covered only 200 questions over 5 pairs (see §4) |
| **VRSBench** | `datasets/vrsbench/` | `vrsbench_250.json`: 250 entries; 250 PNG images present locally | Evaluated with the **base** BLIP-VQA model (see §4) |

---

## 3. Exact Reproducible Training & Evaluation Commands

### Optical–SAR Fusion Training (Kaggle GPU T4 x2)

```bash
python scripts/train_optical_sar.py \
  --data-source lmdb \
  --max-train-samples 100000 \
  --max-val-samples 500 \
  --epochs 10 \
  --batch-size 16 \
  --unfreeze-layers 4 \
  --no-use-pos-weight
```

> **Training-command discrepancy (read before reproducing):** the three
> recorded sources do not agree. The command above (10 epochs, batch 16,
> unfreeze 4, no positive-class weighting) matches the `training_config`
> actually recorded in `optical_sar_training_metrics.json` (4,206 train /
> 500 validation samples used). However, `benchmark_metrics.json` records a
> different `commands.train_kaggle_t4x2` string
> (`--max-train-samples 2500 --max-val-samples 500 --epochs 8 --batch-size 32`,
> no unfreeze/pos-weight flags). Treat `optical_sar_training_metrics.json` as
> authoritative for the run that produced the committed checkpoint and curve;
> the `benchmark_metrics.json` command string appears stale. A future run
> should overwrite both records from a single source.

### Held-Out Benchmark & Demo Sample Evaluation

```bash
# BigEarthNet held-out test split (500 tiles) + demo sample export
python scripts/evaluate_benchmarks.py --bigearthnet-max-test 500

# Fine-tune RSVQA-LR BLIP-VQA (recorded run used CUDA; this is fine-tuning, not LoRA)
python scripts/train_rsvqa.py --dataset-dir datasets/rsvqa_lr --epochs 8 --batch-size 8 --grad-accum 2 --lr 5e-5 --weight-decay 0.01 --unfreeze-vision-layers 0

# Evaluate only the recorded image-held-out split using the checkpoint and val_split.json from shared Drive
python scripts/evaluate_benchmarks.py --bigearthnet-max-test 500 --eval-rsvqa --rsvqa-limit 0 --rsvqa-model-path models/blip_vqa_rsvqa --rsvqa-heldout-only

# Full recorded benchmark command (adds CDVQA limit 200 and VRSBench), per benchmark_metrics.json
python scripts/evaluate_benchmarks.py --bigearthnet-max-test 500 --eval-rsvqa --rsvqa-limit 0 --rsvqa-model-path models/blip_vqa_rsvqa --rsvqa-heldout-only --cdvqa-limit 200 --vrsbench-limit 0
```

---

## 4. Actual Held-Out Benchmark Metrics

### BigEarthNet Optical–SAR Fusion (`models/optical_sar_fusion.pt`)

- **Validation Before Training (Epoch 0, 500 tiles):** `label_accuracy = 0.6802`, `exact_match_accuracy = 0.0000`, `micro_f1 = 0.3171`, `macro_f1 = 0.1311`, `mAP = 0.2396`, `loss = 0.6764`
- **Validation After Training (Best Epoch 6, 500 tiles):** `label_accuracy = 0.8927`, `exact_match_accuracy = 0.2660`, `micro_f1 = 0.7422`, `macro_f1 = 0.4930`, `mAP = 0.6090`, `loss = 0.2516`
- **Held-Out `test` Split (500 tiles, threshold = 0.50):**
  - `label_accuracy`: **0.8652**
  - `exact_match_accuracy`: **0.1160**
  - `micro_f1`: **0.7142**
  - `macro_f1`: **0.4954**
  - `mAP`: **0.5892**
  - `loss`: **0.3325**

Note the gap between label accuracy (0.8652) and exact-match accuracy
(0.1160): the model gets most individual labels right but rarely reproduces
the full multi-label set for a tile. Quote both.

### RSVQA-LR historical 2k run (image-held-out split, n = 391)

This checkpoint is a **fine-tuned** BLIP-VQA model, not a LoRA adapter:
275,139,644 trainable of 361,230,140 parameters, vision encoder frozen
(`unfreeze_vision_layers = 0`), 8 epochs, effective batch 16, lr 5e-5
(`rsvqa_training_metrics.json`).

**Before/after on the same held-out split (n = 391):**

| Model | Exact match | Relaxed match | Loss |
| --- | ---: | ---: | ---: |
| Base `Salesforce/blip-vqa-base` (before) | 0.2967 | 0.3043 | 1.6259 |
| Fine-tuned `models/blip_vqa_rsvqa` (after) | **0.7391** | **0.7494** | 0.9615 |

- `mean_confidence` (after): **0.9271** — mean token-softmax probability, not calibrated correctness; it is much higher than the 0.7391 exact-match accuracy, which is exactly why it must not be quoted as accuracy.
- **Category Breakdown (after):**
  - `yes_no` (n = 269): **0.9554**
  - `rural_urban` (n = 5): **1.0000** (tiny sample — do not generalise)
  - `numeric` counting (n = 117): **0.2308** (the clear weakness)
- Reproduce held-out evaluation using `models/blip_vqa_rsvqa/val_split.json` stored with the shared checkpoint. The split manifest is not committed because it accompanies the external model/data artifact.
- 73.91% is below the manual/guide 85% gate; the subsequent full-release V2 report also falls below this gate. See below.

### RSVQA-LR full-release V2 (PR #23)

The submitted report uses the official full-release validation set of 10,005 questions, with 57,223 training questions. The reported training and validation image-hash lists contain 572 and 100 distinct hashes respectively, with no overlap. These figures are checked against the committed metadata, not independently rerun against the external checkpoint.

| Metric | Reported result |
| --- | ---: |
| Overall exact match | 74.01% |
| Relaxed match | 74.39% |
| Yes/no | 94.55% |
| Rural/urban | 94.00% |
| Numeric | 25.29% |

The full benchmark and training report are the active JSON files. The earlier 2k run's benchmark, split manifest, and training logs are preserved in `archive/`. Do not mix scores from the two different splits or present token confidence as accuracy. Both required accuracy gates remain unmet.

### CDVQA (evaluated — small-sample, CLIP-hybrid caveat)

- Status: **evaluated** (`benchmark_metrics.json`), split `eval`, via TEOChatlas.
- Method: `openai/clip-vit-base-patch32` patch feature difference + zero-shot class similarity — a CLIP hybrid heuristic, **not** a vision-language model generating answers.
- Scope: **200 questions over only 5 unique image pairs**. 1,936 unique images were verified present in the local dataset, but they were not all evaluated. This is a smoke-scale result, not a full-split CDVQA score.
- `exact_match_accuracy`: **0.3500**
  - `yes_no` (n = 115): 0.4522
  - `percentage` (n = 39): 0.0513
  - `land_cover_type` (n = 46): 0.3478

### VRSBench (evaluated — base-model caveat)

- Status: **evaluated** (`benchmark_metrics.json`), validation split, 250 images, 1,016 QA pairs.
- Model: **`Salesforce/blip-vqa-base`** — the base model, **not** the RSVQA-fine-tuned checkpoint. This measures the unfine-tuned baseline on VRSBench.
- `exact_match_accuracy`: **0.4163**
- `relaxed_match_accuracy`: **0.4744**
- `mean_confidence`: **0.6785** (mean token-softmax probability, not calibrated correctness)
- Strongest categories: `object existence` 0.7638 (n = 271), `rural or urban` 0.6923 (n = 13). Weakest: `object category` 0.1767 (n = 232), `scene type` 0.1892 (n = 37), `object quantity` 0.2656 (n = 128). Full breakdown in `benchmark_metrics.json`.

---

## 5. Demo Image Pairs (`samples/`)

- **Single optical (`samples/optical/`):** `optical_01.jpg`, `optical_02.jpg`, `optical_03.jpg` are committed (~11–12 MB each), but their provenance is **not recorded** in `samples/samples_manifest.json`. Do not cite a source dataset or licence for them until that is verified.
- **Bi-Temporal Change Pairs (`samples/change_pair/`):**
  - `pair_01_before.png` / `pair_01_after.png` (S2Looking `1011_11`)
  - `pair_02_before.png` / `pair_02_after.png` (S2Looking `1023_13`)
  - `pair_03_before.png` / `pair_03_after.png` (xBD `guatemala-volcano_00000003`)
- **Optical + SAR Pairs (`samples/optical_sar_pair/`, BigEarthNet `test` split):**
  - `pair_01_optical.png` / `pair_01_sar.png` (`S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_32`)
  - `pair_02_optical.png` / `pair_02_sar.png` (`S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_24`)
  - `pair_03_optical.tif` / `pair_03_sar.tif` (`S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_35` — 3-band `uint16` optical GeoTIFF + 1-band `float32` Sentinel-1 SAR GeoTIFF)
- There is **no saved demo fusion output** for these pairs: `demo_optical_sar_checks` in `benchmark_metrics.json` is an empty list. Any per-pair percentages shown in a demo must come from a live run with the checkpoint loaded, not from this report.
