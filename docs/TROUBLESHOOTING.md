# Troubleshooting — SatQuery AI (TerraVise)

Adapted from Part 20 of the execution manual to the stack actually in this
repo: FastAPI + HTML/CSS/JS frontend (not Streamlit), BLIP/CLIP/MiniLM models
loaded lazily via `agent/tools/model_cache.py`, rasterio GeoTIFF handling,
and checkpoints kept outside Git. See [ARCHITECTURE.md](ARCHITECTURE.md) for
how the pieces fit together.

## Startup and dependencies

| Problem | Likely cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError` on startup (fastapi, uvicorn, rasterio…) | Only part of the requirements installed, or wrong virtualenv active | Activate `.venv`, then `pip install -r requirements.txt` (and `requirements-test.txt` for tests). |
| API returns 503 "AI dependencies are not available on the server" | `requirements-ai.txt` not installed; the lightweight install only validates/routes | `pip install -r requirements-ai.txt` (large: torch, transformers, sentence-transformers). Restart uvicorn afterwards. |
| First model request hangs or fails with a download/`OSError` from `from_pretrained` | No network access, or Hugging Face checkpoint not yet cached | BLIP, CLIP, and MiniLM download on first use. Connect to the network once and retry; check the exact model ID if the error names one (`Salesforce/blip-vqa-base`, `Salesforce/blip-image-captioning-base`, `openai/clip-vit-base-patch32`, `sentence-transformers/all-MiniLM-L6-v2`). |
| Port 4000 already in use | A previous uvicorn is still running | Stop it, or start on another port: `uvicorn backend.main:app --port 4001` and open that port instead. |
| Frontend loads but requests fail | Opening `frontend/index.html` as a file instead of through the API server | Always open <http://localhost:4000> so the page and `/api/ask` share an origin. |

## Models and checkpoints

| Problem | Likely cause | Fix |
| --- | --- | --- |
| Fusion returns "checkpoint is not loaded yet" with confidence 0.0 | `models/optical_sar_fusion.pt` missing — this is the honest blocked state, not a bug | Copy the ~705 MB checkpoint from `SatQuery_Shared_Artifacts/models/` to `models/optical_sar_fusion.pt` (see README). Never commit it. Verify against the SHA-256 in [../evaluation/README.md](../evaluation/README.md). |
| VQA answers look like the base model, or a `RuntimeWarning` mentions falling back | `models/blip_vqa_rsvqa/` missing/incomplete (needs `config.json` + model weights), or nested one folder too deep after unzipping | Place files exactly at `models/blip_vqa_rsvqa/config.json` and `models/blip_vqa_rsvqa/model.safetensors`; check the trace `model_used` field to see which checkpoint actually loaded. |
| CUDA out of memory during training/inference | Batch size too large for the GPU (free-tier T4 etc.) | Reduce `--batch-size` (training scripts accept it; 4–8 is a safe start), enable gradient checkpointing where supported, and restart the process to clear GPU memory between runs. CPU inference works but is slow. |
| Everything is slow on first request, fast after | Lazy model loading + first-run downloads | Expected: models load once per process (`model_cache.py`) and are reused. Warm up each route before a demo. |

## Inputs: uploads, GeoTIFF, pairs

| Problem | Likely cause | Fix |
| --- | --- | --- |
| 422 "Unsupported file type" | Extension outside `.tif/.tiff/.png/.jpg/.jpeg` | Convert the image to PNG/JPEG or upload the original GeoTIFF. |
| 422 "could not be opened as a valid GeoTIFF" | Corrupt/truncated file, or a non-GeoTIFF renamed to `.tif` | Re-export/re-download the file; verify it opens with rasterio (`python -c "import rasterio; print(rasterio.open('file.tif').profile)"`). The loader uses rasterio, not PIL, for TIFF. |
| 422 "GeoTIFF support requires rasterio" | Base requirements not installed in this environment | `pip install -r requirements.txt`. |
| Change detection flags the whole image as changed | Pair not aligned/co-registered, very different seasons/illumination, or mismatched dimensions | Use aligned pairs of the same footprint (demo pairs in `samples/change_pair/`). The pipeline auto-resizes to matching dimensions and thresholds at mean+std of CLIP patch distances; unaligned pairs will still light up everywhere — that is a data problem, not a threshold tweak. |
| Fusion rejects the upload | Modality labels not set to one Optical + one SAR, or only one image uploaded | Set the modality selectors correctly; fusion requires exactly 2 images, one of each modality. |
| Grounding box is obviously wrong | Zero-shot CLIP patch relevance is coarse; query too vague, or the object is absent (a best patch is always returned) | Use a specific query ("highlight the river", not "show stuff"), prefer images where the target is clearly visible, and present the score as patch relevance — never as detection confidence. |
| Upload seems stuck with `samples/optical/*.jpg` | Those samples are ~11–12 MB each | Wait for the upload/inference, or use the smaller demo-pair images for rehearsal. Compress any new samples before committing. |

## Routing and results

| Problem | Likely cause | Fix |
| --- | --- | --- |
| Agent selects the wrong tool | Ambiguous phrasing; MiniLM router scored another task higher, or keyword fallback is active (embedding model unavailable) | Check the trace: `router_scores` and router method show why. Rephrase toward the intended task (see prompts in [DEMO_SCRIPT.md](DEMO_SCRIPT.md)); if the method shows keyword fallback, install `requirements-ai.txt` and ensure the MiniLM download succeeded. Adding diverse examples to `TOOL_EXAMPLES` in `agent/router.py` is the durable fix (coordinate with the router owner). |
| Confidence looks "too high" (e.g. 0.93) for a wrong answer | Token-softmax confidence is generation likelihood, not calibrated correctness — short answers inflate it | This is expected behaviour; quote the `confidence_definition`, not the number alone. Per-tool definitions are in the [README](../README.md#per-tool-confidence-definitions). |
| Change-detection caption describes the scene wrongly | BLIP captioning is weak on aerial imagery | Acknowledge it and point to the heatmap + feature-distance score as the primary signal (documented limitation). |
| Result differs from the benchmark numbers | Benchmarks are offline held-out evaluations; a single demo image is not the benchmark | Quote numbers only from `evaluation/benchmark_metrics.json` with their caveats (CDVQA: 200 questions/5 pairs/CLIP hybrid; VRSBench: base model). There is no saved per-pair demo fusion output to match against. |

## Tests

| Problem | Likely cause | Fix |
| --- | --- | --- |
| Integration tests download models / take very long | `-m integration` runs real-model checks | Use `pytest -v -m "not integration"` for the fast offline suite; run integration only with `requirements-ai.txt` installed and network available. |
| Fusion integration test behaviour differs between machines | Checkpoint present on one machine, absent on another | Expected: tests cover the missing-checkpoint fallback when absent and skip fusion-only checks when present. |
