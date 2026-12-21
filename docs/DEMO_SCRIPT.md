# TerraVise — 5-minute live demo script

Use this for the timed team rehearsal and the final browser walkthrough. Run it from the repository root after `git pull origin main`.

## Pre-flight checklist

Run these checks before the demo. Do not present the Optical–SAR route as live until the real checkpoint is loaded.

```bash
git checkout main
git pull origin main

# Required for live Optical-SAR fusion (never commit this file)
ls -lh models/optical_sar_fusion.pt

# Optional dedicated optical inputs; temporary fallbacks are listed below
ls samples/optical/

pytest -q -m "not integration"
uvicorn backend.main:app --port 4000
```

Open <http://localhost:4000>.

If `models/optical_sar_fusion.pt` is missing, the fusion route must be shown as an honest setup/blocked state, not as a working prediction. If `samples/optical/` is empty, use `samples/optical_sar_pair/pair_01_optical.png` or `samples/change_pair/pair_01_before.png` for the single-image routes.

## 0:00–0:20 — Opening

> “TerraVise routes each satellite question to a specialist tool. Every response includes visual evidence, an honest confidence definition, and an execution trace.”

Show Analysis and open the Auto detect menu. For an offline run, load Nile Delta from the sample row and submit the suggested measurement. To ask a free-form question on a loaded sample, switch back to Auto detect.

## 0:20–0:50 — VQA

- Upload a single optical image:
  - preferred: `samples/optical/<clean_optical>.png`
  - temporary fallback: `samples/optical_sar_pair/pair_01_optical.png` or `samples/change_pair/pair_01_before.png`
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
  - The model score and token probability definition appear below the image.
  - Trace shows `task_detected: captioning`.
- Explain that the score measures the generated tokens and cannot establish that the caption is accurate.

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
- With the real checkpoint loaded, verify the probability bar chart and trace. The saved pair_01 reference output in `evaluation/benchmark_metrics.json` is:
  - Land principally occupied by agriculture, with significant areas of natural vegetation: **94.0%**
  - Complex cultivation patterns: **80.1%**
  - Pastures: **52.0%**
  - Confidence: **0.9399**
- Without the checkpoint, verify the setup message. Choose Radar composite to visualize the two inputs without a classification claim.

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
- Download `satquery_report.json`.
- Confirm the downloaded answer, confidence, confidence definition, evidence image, and trace match the visible result.

## 4:30–5:00 — Limitations and close

> “We keep claims tied to saved evidence in `evaluation/`. BigEarthNet and RSVQA-LR results are real; VRSBench and CDVQA remain Pending because their image files are not present. Fusion weights live in Drive, not Git. GeoTIFF handling is a preview/CLIP preprocessing path, not radiometric calibration.”

## Likely judge Q&A

### “Will hidden ISRO GeoTIFFs work?”

> “The loader handles `.tif` / `.tiff`, 16-bit and float imagery, NaN masks, complex SLC SAR, one-to-three bands, and mismatched pair resizing. It produces display/CLIP-ready previews, not calibrated surface reflectance.”

### “Why is fusion blocked sometimes?”

> “The 705 MB checkpoint is intentionally not committed. Missing weights return a clear training/setup message, never a fake prediction.”

### “Are the benchmark numbers real?”

> “Yes, they come from committed artifacts in `evaluation/`. VRSBench and CDVQA are explicitly marked Pending until their held-out runs are saved.”

### “Why does captioning not show a percentage?”

> “Captioning reports mean token probability. This is not a percentage of correct answers.”

### “What is the confidence for change detection?”

> “It is the mean normalized CLIP feature distance across regions above the mean+std threshold, bounded to `[0, 1]`. It indicates visual feature divergence, not semantic change certainty.”

## Failure fallbacks

- **Fusion checkpoint missing:** show the blocked/setup response and the `evaluation/README.md` provenance; do not claim live fusion.
- **Optical samples missing:** use the documented temporary fallback images for VQA/captioning/grounding.
- **Hugging Face model unavailable:** show the clean dependency/setup error; run the offline test suite instead of improvising.
- **Change caption looks wrong:** acknowledge the documented aerial-caption limitation and point to the heatmap and numeric signal.

## Release gate

Do not tag or present the release as final until all five paths have been exercised once in the browser with the real fusion checkpoint, the report export has been verified, and the team has completed one timed rehearsal.
