# Presentation outline — 12 slides (verified numbers only)

> Benchmark figures below describe the historical 2k run. See [the evaluation report](../evaluation/README.md) for the newer full-release V2 metrics and remaining gaps.

Follows the manual's Part 22 structure, corrected to what was actually
built: **FastAPI + HTML/CSS/JS** (not Streamlit) and **fine-tuned BLIP-VQA**
(not LoRA). Every number below is taken from committed artifacts in
`evaluation/`; if a number is not in this outline or in
[../evaluation/README.md](../evaluation/README.md), do not put it on a slide.

## Slide 1 — Problem

- Non-experts cannot easily query satellite imagery: the data is abundant,
  but extracting answers needs GIS/remote-sensing expertise and
  task-specific tooling.
- Optical, SAR, and multi-temporal imagery each need different handling.

## Slide 2 — Existing approach

- Isolated single-task tools: separate pipelines for VQA, captioning,
  grounding, change detection, and land-cover classification.
- Each has its own interface, inputs, and output format.

## Slide 3 — Limitation

- No unified, natural-language, multi-modal system: a user must know which
  tool to run, prepare inputs per tool, and interpret incompatible outputs.
- Scores are rarely explained, so users cannot judge trust.

## Slide 4 — Our solution: SatQuery AI

- One web app (FastAPI backend + HTML/CSS/JS frontend): upload image(s), ask
  in natural language.
- An agent routes each query to one of five specialists: VQA, captioning,
  zero-shot grounding, change detection, optical–SAR fusion.
- Every result ships with visual evidence, a defined confidence score, and an
  execution trace.

## Slide 5 — Architecture

- Use the Mermaid diagram in [ARCHITECTURE.md](ARCHITECTURE.md): browser →
  FastAPI `/api/ask` → MiniLM router (+ keyword fallback) → validation →
  preprocessing (rasterio GeoTIFF handling) → specialist tools → trace +
  evidence JSON.
- Shared 4-key tool contract: `answer`, `evidence_image`, `confidence`,
  `confidence_definition`.
- Weights and datasets stay out of Git; evaluation evidence is committed.

## Slide 6 — Agentic workflow

- Router: MiniLM (`all-MiniLM-L6-v2`) cosine similarity over per-tool example
  queries, transparent keyword fallback; scores and method recorded in the
  trace.
- Validation: file types (GeoTIFF/PNG/JPEG), image count per task,
  optical+SAR modality check, honest 422 messages.
- Execution: specialist runs; missing fusion checkpoint returns an explicit
  blocked state with confidence 0.0 — never a fabricated prediction.
- Confidence is defined per tool (token-softmax for VQA/captioning, CLIP cosine
  patch relevance for grounding, feature-distance for change, top sigmoid
  probability for fusion) and is never presented as calibrated accuracy.

## Slide 7 — Remote-sensing adaptation (be precise)

- **VQA:** BLIP-VQA **fine-tuned** on RSVQA-LR (2k subset, image-held-out
  split; vision encoder frozen, 275M/361M parameters trainable). Not LoRA.
- **Fusion:** dual CLIP vision encoders (optical + SAR) + MLP head trained on
  BigEarthNet, 17 land-cover classes.
- **Zero-shot, not trained:** CLIP grounding and CLIP feature-difference
  change detection. Say so explicitly.

## Slide 8 — Demo

- Follow [DEMO_SCRIPT.md](DEMO_SCRIPT.md): VQA → captioning → grounding →
  change detection → optical–SAR fusion → trace/report export.
- Preconditions: fusion checkpoint placed locally; routes warmed up;
  fallbacks rehearsed. Read live fusion percentages off the screen — there
  is no saved per-pair reference output.

## Slide 9 — Results (only these numbers, with caveats)

| Benchmark | Result | Scope caveat to state aloud |
| --- | --- | --- |
| RSVQA-LR exact match | 29.67% (base) → **73.91%** (fine-tuned), relaxed 74.94% | Image-held-out n=391; below the 85% target; numeric counting only 23.08% (n=117) vs yes/no 95.54% (n=269) |
| BigEarthNet fusion (held-out test, 500 tiles) | Label accuracy 0.8652, micro-F1 0.7142, macro-F1 0.4954, mAP 0.5892 | Exact-match (full label set) only 0.1160 — quote both; validation improved 0.6802 → 0.8927 label accuracy after training |
| VRSBench exact match | 41.63% (relaxed 47.44%), 1,016 QA / 250 images | **Base** BLIP-VQA, not the fine-tuned checkpoint |
| CDVQA exact match | 35.00% | 200 questions over only **5 image pairs**, CLIP hybrid method — smoke-scale, not full-split |

- Training curve: `evaluation/optical_sar_training_curve.png`.
- Mean confidence ≠ accuracy (RSVQA: 0.9271 mean token confidence vs 73.91%
  exact match) — a credibility point, not a weakness to hide.

## Slide 10 — Innovation

- Combining zero-shot techniques (grounding, change difference) with adapted
  models (fine-tuned VQA, trained fusion) to cover all five capabilities in
  one agent within the project window.
- Honesty as a feature: defined confidences, blocked states instead of fake
  predictions, caveated benchmarks, committed evidence.

## Slide 11 — Advantages

- Non-expert accessible: natural-language queries, one interface for optical,
  SAR, and paired imagery, GeoTIFF support.
- Transparent: visual evidence + execution trace for every answer.
- Extensible: new specialists plug into the same router and 4-key contract.

## Slide 12 — Future scope and limitations

- Limitations to state plainly: numeric/counting VQA is weak (23.08%);
  grounding is zero-shot patch relevance, not a trained detector; change
  captions can be inaccurate; GeoTIFF handling is preview preprocessing, not
  radiometric calibration; CDVQA/VRSBench evaluations are limited-scope
  (5 pairs; base model); full-data RSVQA-LR training not yet recorded.
- Future: trained grounding detector, improve full-release RSVQA-LR V2 toward the 85%
  gate, larger CDVQA evaluation and fine-tuned-model VRSBench run,
  full-resolution imagery, more sensors, production deployment for
  disaster-response/field teams.

## Claims discipline

- "Fine-tuned BLIP-VQA", not "LoRA-adapted". "FastAPI + web frontend", not
  "Streamlit". "Zero-shot grounding", not "trained detector".
- Every benchmark number travels with its caveat from Slide 9.
- Status of every deliverable: [FINAL_CHECKLIST.md](FINAL_CHECKLIST.md).
