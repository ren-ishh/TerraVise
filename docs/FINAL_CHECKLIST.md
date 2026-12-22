# Final deliverables checklist — manual Part 23 mapped to evidence

> Benchmark figures below describe the historical 2k run. See [the evaluation report](../evaluation/README.md) for the newer full-release V2 metrics and remaining gaps.

Each item from Part 23 of the SatQuery AI 7-day execution manual, mapped to
what actually exists in this repository. Two manual assumptions were
deliberately changed during the build and are flagged rather than papered
over: the GUI is **FastAPI + HTML/CSS/JS, not Streamlit**, and the recorded
VQA adaptation is **fine-tuning, not LoRA**. Status key: ✅ done ·
⚠️ done with caveat · ❌ not done / blocked.

| # | Manual Part 23 item | Status | Evidence in repo | Caveat / blocker |
| --- | --- | --- | --- | --- |
| 1 | Working Streamlit GUI | ⚠️ Done, different stack | `backend/main.py` (FastAPI, `/api/ask`, `/api/health`) serving `frontend/` HTML/CSS/JS; run instructions in [../README.md](../README.md) | Not Streamlit — say "FastAPI + web frontend" in the presentation. Model-backed routes need `requirements-ai.txt` and first-run Hugging Face downloads. |
| 2 | Agent/router with execution trace | ✅ | `agent/router.py` (MiniLM semantic routing + keyword fallback), `agent/validation.py`, `agent/trace_logger.py`; trace includes task, router confidence/scores/method, model used, warnings, latency | Router can misroute ambiguous queries; trace exposes scores so misroutes are visible, not hidden. |
| 3 | LoRA-adapted VQA model + before/after accuracy numbers | ⚠️ Done as fine-tuning, not LoRA | `evaluation/rsvqa_training_metrics.json`: base 29.67% → fine-tuned **73.91%** exact match on image-held-out split (n=391); checkpoint `models/blip_vqa_rsvqa` (Drive/local only) | No LoRA adapter is the recorded deliverable (275M/361M params trainable, vision encoder frozen). 73.91% is below the 85% gate; numeric counting is 23.08%. Full-release V2 reported later; see evaluation/README.md. |
| 4 | Captioning working | ✅ | `agent/tools/single_image.py` BLIP captioning with mean token-softmax confidence + definition | Confidence is generation likelihood, not semantic accuracy; aerial captions can be wrong. |
| 5 | Zero-shot grounding with visual overlay | ✅ | CLIP grid-patch grounding in `agent/tools/single_image.py`; box overlay + `grid_scores` | Zero-shot patch relevance, not a trained detector; a strongest patch does not establish object presence; flat scores now omit a box. |
| 6 | Change detection with change-map + description | ✅ | CLIP patch feature-difference heatmap + BLIP before/after captions of top-change region in `agent/tools/paired_image.py` | Captions are a visual-change hint, not a semantic change classification; needs aligned pairs. |
| 7 | Optical-SAR fusion model trained on BigEarthNet (core adaptation evidence) | ✅ | `evaluation/optical_sar_training_metrics.json` + training curve; held-out test (500 tiles): label accuracy 0.8652, micro-F1 0.7142, mAP 0.5892, exact match 0.1160; checkpoint hash in [../evaluation/README.md](../evaluation/README.md) | 705 MB checkpoint lives in Drive/local only — demo machine must have it placed at `models/optical_sar_fusion.pt` or fusion shows the blocked state. Exact-match (full label set) is low; quote it alongside label accuracy. Training-command records disagree (see evaluation README §3). |
| 8 | Confidence scores (real, explained, not invented) throughout | ✅ | Every tool returns `confidence` + `confidence_definition`; per-tool definitions table in [../README.md](../README.md#per-tool-confidence-definitions) | Definitions differ per tool and none is calibrated correctness (e.g. RSVQA mean confidence 0.9271 vs 73.91% accuracy). |
| 9 | Test results on RSVQA-LR / VRSBench / CDVQA held-out splits | ⚠️ | `evaluation/benchmark_metrics.json`: RSVQA-LR 73.91% (n=391 held-out); VRSBench 41.63% exact (1,016 QA, 250 images); CDVQA 35.00% (200 questions) | VRSBench used the **base** BLIP-VQA, not the fine-tuned checkpoint. CDVQA is 200 questions over only **5 image pairs** with a CLIP hybrid method — smoke-scale, not a full-split score. |
| 10 | GitHub repository with clean README | ✅ | <https://github.com/ren-ishh/TerraVise>; README with setup, tests, benchmarks, limitations; docs cross-linked | Weights/datasets intentionally excluded; clean-machine model routes need network for Hugging Face downloads. |
| 11 | Architecture diagram | ✅ | [ARCHITECTURE.md](ARCHITECTURE.md) (Mermaid, actual FastAPI/router/tools flow) | — |
| 12 | SIH presentation deck | ❌ Not in repo | [PRESENTATION_OUTLINE.md](PRESENTATION_OUTLINE.md) provides the 12-slide structure with verified numbers | Deck file itself still needs to be built from the outline; do not add unverified numbers when building it. |
| 13 | Demo dataset (own sample images + curated benchmark samples) | ⚠️ | `samples/change_pair/` (S2Looking/xBD), `samples/optical_sar_pair/` (BigEarthNet test tiles incl. GeoTIFF pair), provenance in `samples/samples_manifest.json`; `samples/optical/optical_01.jpg`–`optical_03.jpg` present | Optical samples' provenance is **not recorded** in the manifest and each is ~11–12 MB; verify source/licence before redistributing, and compress before adding more. |
| 14 | Rehearsed demo script + backup demo video | ⚠️ Script done, video/rehearsal open | [DEMO_SCRIPT.md](DEMO_SCRIPT.md): 5-minute script, exact prompts, fallbacks, judge Q&A | Backup demo video not recorded in repo; timed team rehearsal with the real fusion checkpoint still needs to happen (release gate in the demo script). |

## Readiness notes (iteration pass 2)

- Fresh-clone audit: README quickstart (port 4000, `requirements.txt` →
  `requirements-test.txt` → optional `requirements-ai.txt`) matches the
  code; every direct import in `backend/`, `agent/`, `preprocessing/`, and
  `scripts/` is declared (`httpx` for `scripts/download_subsets.py` and
  `starlette` for `backend/main.py` were added — both were previously only
  transitive). `torchvision` is declared but not imported directly.
- All API errors use one shape, `{"error": "<message>"}` (including
  404/405/missing-field framework errors), and responses carry security
  headers plus a self-only CSP (`/docs` and `/redoc` exempt — Swagger/ReDoc
  load CDN assets). Extra/duplicate upload fields are rejected with 422
  instead of silently dropping an image.
- Still blocked, unchanged: fusion needs the Drive checkpoint
  (`models/optical_sar_fusion.pt`); the full-data RSVQA-LR training run has
  not been recorded (current checkpoint is the 2k-subset fine-tune at
  73.91%, below the 85% gate); `samples/optical/` provenance is unrecorded.

## Honesty rules for presenting this checklist

- Say "fine-tuned BLIP-VQA", not "LoRA-adapted"; say "FastAPI + HTML/CSS/JS
  frontend", not "Streamlit".
- Say "zero-shot CLIP grounding", not "trained detector".
- Quote CDVQA and VRSBench only with their caveats (5 pairs/CLIP hybrid;
  base model).
- Quote fusion label accuracy together with exact-match accuracy.
- Never quote a confidence score as accuracy.
