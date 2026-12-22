# Team workflow: ship a credible SatQuery demo

## Repository and branch rules

- Canonical repository: <https://github.com/ren-ishh/TerraVise>
- Integration branch: protected `main`
- Work happens on short-lived feature branches opened as pull requests into `main`.
- Do not push directly to `main`. Do not merge your own PR without review unless you are the designated lead handling a gate.
- Never commit `.env`, access tokens, datasets, large exports, or model weights (`models/*.pt`, `*.safetensors`, `*.ckpt`, `*.onnx`).

```bash
git checkout main
git pull origin main
git checkout -b feat/<owner>-<topic>

# make focused changes, then:
pytest -v -m "not integration"
git add <changed files>
git commit -m "Short, specific summary"
git push -u origin feat/<owner>-<topic>
```

Open the PR against `main`, link the task/gate it satisfies, and include the exact test command and output. The reviewer pulls the PR head or uses the PR checks, verifies file ownership, and requests changes with exact bullet points.

## Who owns what

| Owner | Files | Responsibility |
| --- | --- | --- |
| Member 1 — Project lead / integration | `backend/main.py`, `frontend/`, `agent/router.py`, `agent/validation.py`, `agent/trace_logger.py`, `agent/tools/model_cache.py`, `tests/`, `samples/`, `README.md`, `docs/`, `requirements*.txt` | Product scope, routing/validation/trace, UI integration, test/docs/package, merge queue, final demo |
| Member 2 — Single-image specialists | `agent/tools/single_image.py` | BLIP VQA/captioning, CLIP grounding, overlays, single-image evidence |
| Member 3 — Paired imagery and evaluation | `agent/tools/paired_image.py`, `preprocessing/`, `scripts/`, `evaluation/`, `models/` (weights local/Drive only) | Change detection, optical–SAR fusion, training/evaluation manifests and metrics |

Coordinate before changing shared interfaces. If a genuine bug in another owner's file blocks a test, make the minimum fix, call it out explicitly in the PR, and ask the owner to review.

## Shared specialist contract

Every tool returns `answer`, `evidence_image`, `confidence`, and `confidence_definition`.

- `answer` must be truthful. Missing data/checkpoints produce an explicit setup or blocked message, never a fabricated prediction.
- `evidence_image` is a PIL image at the tool boundary; the API serializes it as a PNG data URL, or returns `null` when there is no honest evidence.
- `confidence` is a computed float in `[0.0, 1.0]`. Captioning reports mean token-softmax probability across generated caption tokens; like VQA's token confidence, it is a generation-likelihood score, not calibrated semantic accuracy. See the per-tool table in `README.md`.
- `confidence_definition` must state what the score means and does not mean.

The API response adds a trace with `task_detected`, `router_confidence`, `model_used`, `input_images`, `validation_status`, `warnings`, `latency_ms`, and router-score details.

## Milestone gates

| Gate | Exit condition |
| --- | --- |
| Shared setup | All three can clone, install, run the API, and upload a sample image |
| Parallel build | Single-image specialists and paired-image pipeline run on sample data; lead integrates continuously |
| End-to-end demo | VQA, captioning, grounding, change detection, and optical–SAR fusion routes work in the UI; fusion is clearly blocked without its checkpoint |
| Evidence | Held-out commands, split manifests, model IDs, and actual results are saved under `evaluation/`; unavailable capabilities are marked Pending |
| Release | Clean-machine setup works, tests pass, demo paths run, limitations are documented, and the team rehearses once |

## First working session (45–60 minutes)

1. Confirm every member has access to `ren-ishh/TerraVise`; if not, create a fork and open PRs back to `ren-ishh/TerraVise:main`.
2. Everyone runs the README quickstart and reports the first error with the full message.
3. Assign the three ownership areas above and agree on the shared tool contract before coding.
4. Each member opens a small PR; the lead reviews the diff, checks file ownership, and runs `pytest -v -m "not integration"` plus relevant integration checks.
5. Keep the demo pairs and checkpoint source documented in `samples/README.md` and `evaluation/README.md`.

## Artifacts outside Git

- BigEarthNet and benchmark data must be downloaded under their licenses and stored under `datasets/` (ignored by Git).
- Optical–SAR training needs a GPU runtime (Kaggle/Colab is suitable) and a saved checkpoint.
- Copy the fusion checkpoint from `SatQuery_Shared_Artifacts/models/optical_sar_fusion.pt` to `models/optical_sar_fusion.pt`; never commit it.
- Copy demo images from `SatQuery_Shared_Artifacts/samples/` into the matching `samples/` folders.
- Hugging Face checkpoints download on first inference and require network access.
- All four benchmarks have saved runs under `evaluation/`, with caveats: CDVQA is 200 questions over only 5 image pairs using a CLIP hybrid method, and VRSBench used the base `Salesforce/blip-vqa-base`, not the fine-tuned checkpoint. Quote them with those caveats (see `evaluation/README.md`).

## Vibe-coding loop

For each task, give the coding agent one outcome, file ownership, constraints, and acceptance criteria. Ask it to inspect the current repo first, implement only the missing work, summarize the diff, and run the named check. Review the diff yourself and keep changes small enough to revert. Do not paste credentials into prompts or commit model/data artifacts.

Suggested prompt shape:

> Implement [one capability] in [owned files]. Match the shared 4-key tool contract. Validate input shapes and errors, return real evidence and an honest confidence definition, and never invent benchmark results. Do not edit teammate-owned files. Run [specific test command] and report changed files, command output, and anything blocked.
