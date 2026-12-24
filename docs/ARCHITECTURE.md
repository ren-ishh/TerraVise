# SatQuery AI (TerraVise) — Architecture

FastAPI serves a static workspace and dispatches measurements and model requests. The [evidence guide](EVIDENCE.md) also describes a separate browser-only distribution with a compact classifier. The recorded RSVQA adaptation uses fine-tuning. See the [evaluation notes](../evaluation/README.md).

## System diagram

```mermaid
flowchart TD
    subgraph Client["Browser"]
        UI["frontend/ HTML + CSS + JS<br/>upload, query, modalities,<br/>result + evidence + trace panels,<br/>JSON report download"]
    end

    subgraph API["FastAPI backend (backend/main.py)"]
        HEALTH["GET /api/health"]
        ASK["POST /api/ask<br/>(query, image1/image2 or image_a/image_b,<br/>modality fields)"]
        STATIC["StaticFiles mount: serves frontend/"]
    end

    subgraph Agent["Agent layer (agent/)"]
        ROUTER["router.py<br/>MiniLM (all-MiniLM-L6-v2) cosine routing<br/>over tool example queries,<br/>keyword fallback"]
        VALID["validation.py<br/>file type (GeoTIFF/PNG/JPEG),<br/>image count per task,<br/>optical+SAR modality check"]
        TRACE["trace_logger.py<br/>task, router confidence/scores/method,<br/>model used, warnings, latency"]
    end

    subgraph Pre["Preprocessing (preprocessing/image_io.py)"]
        IO["rasterio GeoTIFF loading (16-bit, float,<br/>complex SAR, NaN masks), percentile scaling,<br/>pair resizing, CLIP-ready arrays<br/>(display previews, not calibrated reflectance)"]
    end

    subgraph Tools["Specialist tools (agent/tools/) — shared 4-key contract"]
        GEO["Fine-tuned CLIP scene ranking and RemoteCLIP comparison"]
        RGB["Display-space measurements"]
        VLM["Opt-in local Qwen3-VL"]
        VQA["VQA<br/>BLIP-VQA: fine-tuned<br/>models/blip_vqa_rsvqa if present,<br/>else Salesforce/blip-vqa-base"]
        CAP["Captioning<br/>Salesforce/blip-image-captioning-base"]
        GND["Grounding (zero-shot)<br/>CLIP ViT-B/32 grid-patch<br/>cosine-similarity relevance + box overlay"]
        CHG["Change detection<br/>CLIP patch feature difference,<br/>mean+std threshold heatmap,<br/>BLIP caption of top-change region"]
        FUS["Optical–SAR fusion<br/>dual CLIP vision encoders + MLP head,<br/>17 BigEarthNet classes, sigmoid outputs;<br/>explicit blocked state if<br/>models/optical_sar_fusion.pt missing"]
        CACHE["model_cache.py<br/>lazy process-wide model loading"]
    end

    subgraph Evidence["Evidence & artifacts"]
        EVAL["evaluation/ (committed)<br/>benchmark_metrics.json,<br/>training metrics, split manifests,<br/>training curve"]
        SAMPLES["samples/ demo images<br/>+ samples_manifest.json"]
        WEIGHTS["models/ checkpoints<br/>(local/Drive only, never in Git)"]
    end

    UI -->|"multipart upload + query"| ASK
    UI --> STATIC
    ASK -->|text and optional history| CHAT["conversation.py · guide or local Qwen3"]
    CHAT --> TRACE
    ASK --> ROUTER
    ROUTER -->|"task + confidence + scores"| VALID
    VALID -->|"422 with message if invalid"| UI
    VALID --> IO
    IO --> VQA & CAP & GND & CHG & FUS & GEO & RGB & VLM
    CACHE -.-> VQA & CAP & GND & CHG
    WEIGHTS -.-> VQA & FUS
    VQA & CAP & GND & CHG & FUS & GEO & RGB & VLM -->|"answer, evidence_image,<br/>confidence, confidence_definition"| TRACE
    TRACE -->|"JSON: answer, evidence PNG data URL,<br/>confidence + definition, trace"| UI
    SAMPLES -.->|"demo inputs"| UI
    EVAL -.->|"verified numbers for docs/demo"| UI
```

## Request flow

1. The browser posts the query, one or two images, and modality labels to
   `POST /api/ask` (`backend/main.py`).
2. Explicit tools and clear question intents take priority. The router can fall back to MiniLM similarity and then keywords. The backend checks which models are available for general overviews and paired queries. The trace records the selected tool and model.
3. `agent/validation.py` checks file types (`.tif/.tiff/.png/.jpg/.jpeg`),
   image count for the routed task, readability (rasterio for GeoTIFF,
   Pillow otherwise), and that fusion requests carry one Optical and one SAR
   modality. Failures return HTTP 422 with a plain-language message;
   dimension mismatches produce a warning and are auto-resized.
4. For a selected area, `agent/region.py` crops the optical rendering in source coordinates. The specialist tool runs. Every tool returns the shared contract:
   `answer`, `evidence_image`, `confidence`, `confidence_definition`.
   Confidence means something different per tool — see the per-tool table in
   [../README.md](../README.md#per-tool-confidence-definitions).
5. `agent/trace_logger.py` assembles the execution trace; the API serializes
   the evidence image as a PNG data URL and returns answer, confidence,
   definition, and trace as JSON. The frontend renders all of it and can
   download the same payload as a report.

## Specialist tools

| Task | Implementation | Evidence returned |
| --- | --- | --- |
| Chat | Shared guide or Qwen3-0.6B on CPU or in the browser | Text and up to four previous turns |
| Scene matches | CLIP fine-tuned on RESISC45 with 18 prompts per label and a cached RemoteCLIP fallback | Top three labels, score gap and optional 3 × 3 local grid |
| Targeted change | RemoteCLIP comparison for a supported subject | Before and after similarities and a signed 4 × 4 map |
| Local reasoning | Optional Qwen3-VL, using the original question and up to two images | Interpretation and image preview |
| Align & compare | Integer translation through normalized cross-correlation on a bounded display grid | B offset, overlap rectangles, raw and corrected counts, or an inconclusive result |
| Manual review | Local canvas with linked zoom, layers and numbered points | Review coordinates in the original report and a separate annotated PNG |
| Report explanations | Read the source report’s structured metrics in the browser | Text with a link to the related result |
| Measurements | RGB statistics, green cover and changes, pixel difference and radar composite | Metrics and display-space image |
| VQA | BLIP-VQA. `model_cache.py` prefers the fine-tuned `models/blip_vqa_rsvqa` checkpoint when present (and falls back with a warning if it fails to load); otherwise `Salesforce/blip-vqa-base`. | Input image |
| Captioning | `Salesforce/blip-image-captioning-base`, deterministic generation; confidence is mean token-softmax probability. | Input image |
| Grounding | Zero-shot CLIP (`openai/clip-vit-base-patch32`) cosine similarity over an image grid; best patch boxed, peak cosine is the confidence. Not a trained detector — a box is returned even if the object is absent. | Box overlay + `grid_scores` |
| Change detection | CLIP patch-embedding L2 difference between aligned pairs, mean+std threshold, red heatmap on the second image; BLIP captions the highest-change region before/after. Captions are a hint, not a semantic change class. | Heatmap overlay |
| Optical–SAR fusion | Dual CLIP vision encoders (optical + 3-channel SAR) with an MLP classifier over 17 BigEarthNet classes; sigmoid multi-label probabilities. Without `models/optical_sar_fusion.pt` it returns an explicit setup message with confidence `0.0` — never a fabricated prediction. | Probability bar chart |

## Training and evaluation (offline)

- `scripts/train_mobile.py` trains the EuroSAT RGB network for the browser distribution.
- `scripts/evaluate_scenes.py` compares two scene retrieval models on matched validation samples.
- `scripts/train_rsvqa.py` fine-tunes BLIP-VQA on RSVQA-LR. The full-release V2 run supersedes the archived 2k subset.
- `scripts/train_optical_sar.py` — trains the fusion model on BigEarthNet
  (recorded run: 4,206 train / 500 validation; see the training-command
  discrepancy note in [../evaluation/README.md](../evaluation/README.md)).
- `scripts/evaluate_benchmarks.py` — held-out evaluation for BigEarthNet,
  RSVQA-LR, CDVQA, and VRSBench; writes `evaluation/benchmark_metrics.json`.
- `scripts/download_subsets.py` — dataset subset downloads (data stays out of
  Git under `datasets/`).

## Artifact boundaries

- **In Git:** code, frontend, tests, docs, small demo samples, and evaluation
  evidence (metrics JSON, split manifests, training curve).
- **Never in Git:** model weights (`models/*.pt`, `models/blip_vqa_rsvqa/`),
  datasets, `.env` files. Checkpoints travel via the shared Drive folder and
  are placed locally per the README.
- **Downloaded at runtime:** Hugging Face base checkpoints (BLIP, CLIP,
  MiniLM) on first use; needs network access.

## Known architectural limits

- Single-process, in-memory model cache; no queueing, auth, or multi-user
  isolation — a local/demo deployment shape, not production.
- GeoTIFF handling produces display/CLIP-ready previews (percentile scaling),
  not radiometrically calibrated surface reflectance.
- Grounding and change detection are zero-shot CLIP heuristics, not trained
  detectors/classifiers.
- See [FINAL_CHECKLIST.md](FINAL_CHECKLIST.md) for deliverable status and
  [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for operational fixes.
