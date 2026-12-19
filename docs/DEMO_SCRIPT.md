# SatQuery AI — 5-minute live demo script

Use this for the timed team rehearsal and the final browser walkthrough. Run it from the repository root after `git pull origin main`.

## Pre-flight checklist

Run these checks before the demo. Do not present the Optical–SAR route as live until the real checkpoint is loaded.

```bash
git checkout main
git pull origin main

# Required for live Optical-SAR fusion (never commit this file)
ls -lh models/optical_sar_fusion.pt

# Dedicated optical inputs (optical_01.jpg-optical_03.jpg; provenance not recorded)
ls samples/optical/

pytest -q -m "not integration"
uvicorn backend.main:app --port 4000
```

Open <http://localhost:4000> and skip the intro overlay (**Skip Intro** button or `Esc`; returning visitors land in the workspace directly). Check the backend status pill (or `curl http://localhost:4000/api/health`): without `requirements-ai.txt` every model capability flag is `false` and model routes return a clean 503, while validation and the blocked-fusion state still work. Do not start the timed run until the health check matches the routes you plan to show.

If `models/optical_sar_fusion.pt` is missing, the fusion route must be shown as an honest setup/blocked state, not as a working prediction. `samples/optical/` is populated (`optical_01.jpg`–`optical_03.jpg`, ~11–12 MB each, provenance not recorded in the manifest). If a smaller/faster input is needed, `samples/optical_sar_pair/pair_01_optical.png` or `samples/change_pair/pair_01_before.png` also work for the single-image routes.

## 0:00–0:20 — Opening

> “SatQuery routes each satellite question to a specialist tool. Every response includes visual evidence, an honest confidence definition, and an execution trace.”

Show the UI and the route selector/result panel. Keep the intro under 20 seconds.

## 0:20–0:50 — VQA

- Upload a single optical image:
  - preferred: `samples/optical/optical_01.jpg`
  - smaller fallback: `samples/optical_sar_pair/pair_01_optical.png` or `samples/change_pair/pair_01_before.png`
- Prompt: **“What is visible in this image?”**
- Verify:
  - Answer text renders.
  - Evidence image renders.
  - Numeric confidence and definition render.
  - Trace shows `task_detected: vqa`.
- Say: “The VQA score is token-level generation confidence, not calibrated answer correctness.”

## 0:50–1:20 — Captioning

- Same single image.
- Prompt: **“Describe this satellite image.”**
- Verify:
  - Caption and evidence image render.
  - Numeric confidence renders: mean token-softmax probability across generated caption tokens.
  - Trace shows `task_detected: captioning`.
- Say: “That score is token-level generation likelihood, not semantic caption accuracy.”

## 1:20–2:00 — Grounding

- Same single image. Prefer a clean optical image with a clear river, forest, or road.
- Prompt: **“Locate the forest area.”** or **“Highlight the river.”**
- Verify:
  - Red box overlay renders on the best-matching patch.
  - Numeric CLIP relevance score and definition render.
  - `grid_scores` appears in the downloaded report.
- Say: “This is patch relevance, not object-detection confidence.”

## 2:00–2:45 — Change detection

- Upload:
  - `samples/change_pair/pair_01_before.png`
  - `samples/change_pair/pair_01_after.png`
- Prompt: **“What changed between these images?”**
- Verify:
  - Red-tinted heatmap renders on the second image.
  - Changed-region caption renders.
  - Numeric confidence and mean+std threshold definition render.
  - Trace shows `task_detected: change_detection`.
- Say: “Aerial captions can be imperfect; treat them as a visual-change hint, not a semantic change class.”
- Judge Q&A: “Is the caption reliable?” → “No, and we document that. The evidence heatmap and feature-distance score are the primary signals.”

## 2:45–3:45 — Optical–SAR fusion

- Upload:
  - `samples/optical_sar_pair/pair_01_optical.png`
  - `samples/optical_sar_pair/pair_01_sar.png`
- Set modalities: **Optical** and **SAR**.
- Prompt: **“Fuse these optical and SAR images.”**
- With the real checkpoint loaded, verify the probability bar chart, the predicted class list, and the trace. There is **no saved pair_01 reference output** to quote (`demo_optical_sar_checks` in `evaluation/benchmark_metrics.json` is empty), so read the live values off the screen and do not present pre-recorded percentages for this pair. The manifest ground-truth labels for pair_01 are listed in `samples/samples_manifest.json` if a judge asks.
- Without the checkpoint, verify the explicit setup/blocked message with `confidence = 0.0`, no chart, and no fabricated prediction.

## 3:45–4:30 — Trace and report export

- Open the execution trace panel.
- Verify these fields render:
  - `task_detected`
  - `router_confidence`
  - `model_used`
  - `input_images`
  - `validation_status`
  - `warnings`
  - `latency_ms`
- Download `satquery_report.json` **before** editing the question or inputs: the UI deliberately clears the stored report when either changes, so a stale report can never be downloaded.
- Confirm the downloaded answer, confidence, confidence definition, evidence image, and trace match the visible result.

## 4:30–5:00 — Limitations and close

> “We keep claims tied to saved evidence in `evaluation/`. All four benchmarks have real saved runs, with caveats: CDVQA is 200 questions over only 5 image pairs with a CLIP hybrid, and VRSBench used the base BLIP-VQA model. Fusion weights live in Drive, not Git. GeoTIFF handling is a preview/CLIP preprocessing path, not radiometric calibration.”

## Likely judge Q&A

### “Will hidden ISRO GeoTIFFs work?”

> “The loader handles `.tif` / `.tiff`, 16-bit and float imagery, NaN masks, complex SLC SAR, one-to-three bands, and mismatched pair resizing. It produces display/CLIP-ready previews, not calibrated surface reflectance.”

### “Why is fusion blocked sometimes?”

> “The 705 MB checkpoint is intentionally not committed. Missing weights return a clear training/setup message, never a fake prediction.”

### “Are the benchmark numbers real?”

> “Yes, they come from committed artifacts in `evaluation/`. CDVQA (35.00%) is 200 questions over only 5 image pairs with a CLIP feature-difference/zero-shot hybrid, and VRSBench (41.63% exact) used the base BLIP-VQA model — we quote both with those caveats rather than as full-split adapted-model scores.”

### “What does the captioning percentage mean?”

> “It is the mean softmax probability of the generated caption tokens — generation likelihood, not semantic caption accuracy. Every tool defines its own confidence; see the per-tool table in the README.”

### “What is the confidence for change detection?”

> “It is the mean normalized CLIP feature distance across regions above the mean+std threshold, bounded to `[0, 1]`. It indicates visual feature divergence, not semantic change certainty.”

## Failure fallbacks

- **Fusion checkpoint missing:** show the blocked/setup response and the `evaluation/README.md` provenance; do not claim live fusion.
- **Optical sample too large/slow:** `samples/optical/*.jpg` are ~11–12 MB each; switch to the documented smaller fallback images for VQA/captioning/grounding.
- **Hugging Face model unavailable:** show the clean dependency/setup error; run the offline test suite instead of improvising.
- **Change caption looks wrong:** acknowledge the documented aerial-caption limitation and point to the heatmap and numeric signal.

## Release gate

Do not tag or present the release as final until all five paths have been exercised once in the browser with the real fusion checkpoint, the report export has been verified, and the team has completed one timed rehearsal.
