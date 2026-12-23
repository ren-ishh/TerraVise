# Inspecting an answer

Start with **Scene matches** for a broad view. For a smaller feature, select **Focus area** and draw a box or use a preset. The outline on the attachment shows what a follow-up will analyze. **Full image** clears the selection. Adding another image also clears it. The server crops the decoded source before resizing the view for the chosen tool. On a GeoTIFF this is an RGB display rendering.

## Choosing a method

| Question | Method | What to check |
| --- | --- | --- |
| Which scene types fit this image? | Scene matches ranks 45 aerial labels with RemoteCLIP. Select a square in the local grid to inspect it while the original is attached. | A forced ranking can fit the wrong class. The yellow outline marks the strongest local view agreeing with the leading label. |
| Where is the bridge? | Locate features searches CLIP patches and reports a row and column from the top left. | A close match can be a road or shadow. A highlight alone cannot establish presence. |
| Has forest cover changed? | In Auto, two aligned optical views and one supported subject enable a RemoteCLIP similarity map. | Orange indicates increasing similarity, blue decreasing similarity. A change in cosine similarity has no direct conversion to hectares. |
| How has green cover changed? | A deterministic RGB measurement compares two aligned optical images. | Mint marks new green pixels and pink marks losses. A zero net change can hide a large change in location. |
| Is there a building beside the river? | Auto preserves qualifiers for the visual question model. With a local Qwen checkpoint enabled, it can give a longer explanation. | Inspect the original. Language models can give confident errors on small objects, counts or spatial relationships. |

The phone edition loads a compact EuroSAT classifier and runs measurements in the browser. It supports PNG and JPEG. The FastAPI edition provides the larger models, GeoTIFF support and open-ended questions. Uploaded files go to that server for preview and analysis. Both editions can save reports in the current browser. Disable history or clear local reports in Settings on shared devices.

### Server requests

Pass the optional field `region` as JSON containing four normalized edges in left, top, right, bottom order. Coordinates start at the upper left. The server rounds the starting edges down and the ending edges up, requires at least 8 × 8 pixels and records the exclusive ending edges in `trace.region.source_xyxy`. Regions apply to one optical image. Grid boxes use the dimensions of the returned evidence. The server never infers world coordinates from pixel coordinates.

```bash
curl -fsS http://localhost:4000/api/ask \
  -F 'image1=@samples/optical/optical_01.jpg' \
  -F 'region=[0.1,0.1,0.9,0.9]' -F task=scene -F 'query=Airport overview'
```

The first RemoteCLIP request downloads a pinned safetensors checkpoint. For an offline demo, prepare the cache on the same machine with the model dependencies installed.

```bash
python -c 'from agent.tools import remote; remote.vocabulary()'
```

The service reuses the loaded network and text embeddings. An input smaller than 32 pixels along either edge after thumbnailing, or nearly constant in luminance, skips scene classification. Nine overlapping local crops are computed when both dimensions reach 144 pixels. The whole-scene label can differ from every local winner. That case and a top-two score gap below 0.01 are flagged as inconclusive. The gap is a heuristic, and overlapping tile counts cannot estimate area.

For a simple paired query, the supported subjects are buildings, forest, water, roads, farmland, snow, ships, vehicles and vegetation. The exported JSON includes the before, after and difference scores on a 4 × 4 grid. The overlay suppresses changes below 0.01 and nearly uniform shifts. The input must already be aligned. The generic change tool has a separate CLIP feature comparison and reports when the user's text was unused.

### Optional Qwen3-VL

Place the full **Qwen/Qwen3-VL-4B-Instruct** processor, tokenizer, configuration and safetensors files in `models/qwen3-vl-4b-instruct/`. Use a trusted local snapshot and start the server with `TERRAVISE_QWEN=1`. The code disables remote model code and downloads for this path. A 4B model needs considerable memory, roughly 8 GB for half-precision weights alone or 16 GB for CPU float32, plus runtime buffers and other loaded models.

With the opt-in enabled, this model answers VQA requests and automatic captioning or paired change requests. Explicit measurements and Scene matches keep their own tools. The health endpoint reports configuration. Model loading happens on first use. No Qwen accuracy result is claimed here. The default BLIP path can also add a separately identified RemoteCLIP ranking to general overview questions when its weights are cached.

## Reproducing the measurements

Install `requirements.txt` and `requirements-ai.txt`. This run used CPU PyTorch 2.8.0, torchvision 0.23.0, transformers 4.57.6, open_clip_torch 3.3.0, Pillow 12.3.0 and DuckDB 2.0.1. Training and evaluation files stay outside Git.

Download the validation Parquet shard from [timm/resisc45](https://huggingface.co/datasets/timm/resisc45/tree/fe12fc5f1b7606543b0355eda392f1ddc54625c6/data) to `datasets/resisc.parquet`. For [timm/eurosat-rgb](https://huggingface.co/datasets/timm/eurosat-rgb/tree/b4e28552cd5f3932b6abc37eb20d3e84901ad728/data), save each split as `train.parquet`, `validation.parquet` or `test.parquet` under `datasets/eurosat/`.

```bash
python scripts/evaluate_scenes.py datasets/resisc.parquet --per-class 20
OMP_NUM_THREADS=2 python scripts/train_mobile.py datasets/eurosat --epochs 24
python scripts/check_mobile_model.py datasets/eurosat
python scripts/build_mobile.py dist datasets/eurosat
node scripts/check_device.mjs dist
```

The build expects a new or empty output directory. Use Node 22.12 or later for the checks. The builder only packages the browser source, public samples, attribution files, and the exported classifier. Static hosting must serve ES modules and binary files. No API key or Python server is needed for that edition.

### Scene retrieval

[Paired results](../evaluation/scene_retrieval.json) use the same 45 labels, three text templates and padded square images for OpenAI CLIP ViT-B/32 and RemoteCLIP ViT-B/32. Within each validation class, images are ordered by the MD5 of the image ID and then by ID. The two models see exactly the same samples. The ranking test measures whole-image retrieval. It does not validate localization, change, free-form answers or the nine-crop heuristic. Overlap with model pretraining is unknown.

On the 900-image validation sample (20 per category), RemoteCLIP improved the first choice by 5.33 percentage points. It got 206 examples right that CLIP missed, and missed 158 that CLIP got right. The baseline used the local Hugging Face cache of OpenAI CLIP at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.

| Model | First choice correct | Correct within three |
| --- | --- | --- |
| CLIP | 546/900 (60.67%) | 749/900 (83.22%) |
| RemoteCLIP | 594/900 (66.00%) | 784/900 (87.11%) |

For RemoteCLIP, 130 of the 316 close rankings were correct (41.14%). With a gap of at least 0.01, 464 of 584 were correct (79.45%). Treat this as a diagnostic on this sample only. Performance varied by class. Only one of twenty wetland examples and one of twenty terraced fields were the first choice. The application retains alternatives even for a leading match.

### On-device land use

[EuroSAT results](../evaluation/mobile_eurosat.json) include the full confusion matrix with rows for true labels and columns for predicted labels. The five-layer convolutional network learned from 16,200 training tiles. Epoch selection and temperature scaling used 5,400 separate validation tiles. The final model classified 5,153 of 5,400 test tiles correctly (95.43%). The split comes from the dataset publisher and does not establish transfer to a new geographic region, season or sensor.

The model expects 64 × 64 RGB Sentinel-2 tiles covering about 640 m per side in Europe. It always chooses among ten labels. Softmax values are relative scores. Close scores or a low leading score trigger an uncertainty message. Three held-out examples in the public edition come from EuroSAT by Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth, using Copernicus Sentinel-2 data. See the [license](../preview/eurosat-license.txt). The check compares the ten JavaScript scores against PyTorch on the first ten test images per class after ordering by image ID. Browser-specific image decoding and resampling can introduce extra differences.
