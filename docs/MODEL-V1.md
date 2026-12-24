# reAlity|check model v1

Status: first training run done on flex-core (see "Run 1" below). v1 is
**not deployed**; the live site still serves v0 (`verifier-cnn` 0.1.0,
`cnn_weights.pth` sha256 `1ed2c024…`).

## 1. Why v1

v0 is a 32,722-parameter CNN trained on StyleGAN-era faces (FFHQ vs
StyleGAN). It has never seen diffusion images, face swaps or edits, and it
is uncalibrated. v1 targets what people upload in 2026: diffusion and
autoregressive text-to-image output (SD/SDXL/Flux/GPT-image/Midjourney
type), face swaps, inpainting edits and video frames, besides GAN faces,
and it comes with an evaluation set that reports each generator family
separately.

## 2. Data

Only public research datasets, downloaded from Hugging Face. No scraping;
no photos of private individuals are collected by this pipeline (real
photos come from FFHQ/Flickr, Wikipedia celebrity portraits via IMDB-WIKI,
ImageNet and DOCCI as distributed by the datasets below).

| key | HF repo | content | license (as recorded) |
|---|---|---|---|
| `faces140k` | `TheKernel01/140k-Real-and-Fake-Faces` (mirror of Kaggle `xhlulu/140k-real-and-fake-faces`) | 70k FFHQ real, 70k StyleGAN fake faces; official train/validation/test | HF card "cc". FFHQ: CC BY-NC-SA 4.0 (NVIDIA), images individually CC BY / BY-NC / PD / CC0 (Flickr). StyleGAN fakes: NVIDIA StyleGAN, non-commercial. |
| `deepfakeface` | `OpenRL/DeepFakeFace` | 30k IMDB-WIKI real + 30k each SD-inpainting, InsightFace swap, SD 1.5 text2img (same photos/identities) | HF card "openrail", README "apache-2.0". Real photos: IMDB-WIKI (academic research use only). |
| `openfake` | `ComplexDataLab/OpenFake` (`core` config) | ~2.4M images: real (ImageNet, DOCCI, …) and many modern generators (Flux.2, Z-Image, GPT-image, Midjourney 7, Nano Banana, Recraft, Ideogram, Seedream, Veo/Sora/Wan video frames, …) with official splits | CC BY-NC 4.0. ImageNet reals: ImageNet non-commercial research terms; DOCCI: CC BY 4.0. |

All three are non-commercial at some level. reAlity|check is a free,
non-commercial demo, which these terms allow; **any commercial use needs a
license review first.** The exact HF commit of each source is recorded in
`manifest.summary.json` (`sources.<key>.revision`) and `manifests/<key>.meta.json`.

The v0 training set is not in the repo history (only the `.pth` was ever
committed), but v0 is consistent with being trained on the Kaggle 140k
set, i.e. the `faces140k` source. **v0's numbers on the StyleGAN / FFHQ
slice are therefore probably optimistic** (possible train/eval overlap).

### 2.1 Storage and manifests

`training/src/rc_train/prepare.py` streams parquet shards (row group by
row group, nothing raw kept) and downloads the four DeepFakeFace zips once.
Every image is normalized the same way regardless of source: EXIF
transpose, RGB, aspect ratio capped at 4:3 (center crop), short side
downscaled to 256 px (Lanczos, never upscaled), stored as lossless PNG at
`img/<source>/<sha[:2]>/<sha256>.png`. One JSON line per image in
`manifests/<source>.jsonl`, merged into `manifest.jsonl`:

`path, sha256 (stored file), src_sha256 (original bytes), source, generator, label, origin, group, split, width, height`

`--combine` drops exact duplicates across splits (eval wins), refuses to
write if any leakage group spans two splits, and writes
`manifest.summary.json` (counts, bytes, manifest sha256, source cards).
`manifest.verify()` re-hashes stored files.

Before writing anything, `prepare` estimates the disk use and stops if it
would exceed `max_free_fraction` (0.6) of the free space.

### 2.2 Splits (no identity / source leakage)

- `faces140k`, `openfake`: the datasets' own train / validation / test
  splits map to our train / val / eval. OpenFake's test split holds
  **generators that are absent from its train split** (train: SD 1.x-3.5,
  SDXL variants, Flux.1, DALL-E 3, GPT-image-1, Midjourney 6, Imagen,
  Ideogram 3, ...; test: Flux.2-klein-9b, Z-Image-Turbo, GPT-image-1.5/2,
  Midjourney 7, Nano Banana Pro, Seedream 5, Veo 3, Sora 2, Wan 2.5, ...),
  so the OpenFake eval slice measures generalization to unseen, newer
  generators.
- `deepfakeface`: no official split. Every fake is derived from a real
  IMDB-WIKI photo, so splitting by image would leak identities. The split
  is a salted hash of the IMDB-WIKI **person id**: all photos of a person
  and all their fakes go to one split (80 / 8 / 12).
- Cross-split exact duplicates (same original bytes) are removed.
- Not yet handled: near-duplicates (re-encodes of the same photo) across
  sources, e.g. the same celebrity in IMDB-WIKI and in a web-crawled set.
  A perceptual-hash pass is listed under next steps.

### 2.3 Evaluation set

The `eval` split of the manifest, reported per:

- **generator** (each fake generator vs all eval reals): `stylegan`,
  `sd-inpainting`, `insightface-swap`, `sd1.5-t2i`, and every OpenFake
  model present (flux.2-*, z-image-turbo, gpt-image-*, midjourney-7, …);
- **family** (`origin` of fakes): `gan`, `faceswap`, `inpaint`, `t2i`, `video`;
- **real origin** (share of reals correctly called real): `ffhq`, `wiki`,
  `imagenet`, `docci`, …;
- **source** (AUC/accuracy within each dataset).

Rare generators have small eval counts (tens of images); their numbers are
indicative only. Counts are in every report.

### 2.4 Metrics

`training/src/rc_train/metrics.py`, label 1 = AI:

- ROC AUC (Mann-Whitney with ties),
- accuracy at threshold 0.5, TPR on AI, TNR on real,
- expected calibration error (15 bins on predicted-class confidence),
- temperature scaling fitted on **val** (stored as `temperature` in
  `model.json`, which the API already applies).

### 2.5 Robustness

Each model is also scored on perturbed copies of the eval set
(`transforms.PERTURBATIONS`): JPEG q90 / q75 / q50, down-up resize ×0.5,
center crop 80 %, and resize ×0.5 + JPEG q75 (a typical messenger
pipeline). Training uses the matching augmentations at random strength
(JPEG q50-95 p=0.5, down-up ×0.4-0.9 p=0.3, blur p=0.1, random crop
50-100 % area), which also blunts the format shortcut (many reals are JPEG,
many fakes PNG).

## 3. Model

**MobileNetV3-Large** (torchvision, ImageNet-1k V2 weights, BSD-3) with the
classifier replaced by global-average-pool → dropout 0.2 → linear 960→2
(index 0 = ai, 1 = real, same as v0).

Why this backbone:

- Fits 2 GB VRAM with margin: batch 32 at 224 px in fp16 autocast peaks at
  ~0.8 GB; measured ~85 img/s training on the MX450.
- CPU inference in pure NumPy stays practical (~0.1 s per image on the
  i7-1165G7), so the API keeps its no-torch runtime image and the Vercel
  function size limits (weights 11.9 MB, can ship split).
- Plain GAP + linear head ⇒ exact class activation maps for the heatmap.
- EfficientNet-B0 / ConvNeXt-Nano were the alternatives; B0 costs ~2× the
  FLOPs for a small ImageNet gain, ConvNeXt needs LayerNorm/GELU/7×7
  depthwise kernels in the NumPy port and ~3× the FLOPs. MobileNetV3 is the
  better fit for this hardware and the CPU-only API. Revisit if the
  backbone, not the data, turns out to be the bottleneck.

Training (`configs/v1.yaml`): 1 epoch head-only (backbone frozen, BN in
eval mode), then full fine-tuning; AdamW (wd 0.05, no decay on norms and
biases), lr 3e-4 backbone / 1e-3 head, 200-step warmup + cosine; fp16
autocast + GradScaler; batch 32 × 2 accumulation; label smoothing 0.05;
grad-norm clip 2. Each epoch is 50k samples drawn with replacement so that
each label gets half the mass, each source a configured share of it, and
generators inside a source a share proportional to √count (rare
generators are up-sampled without being repeated to parity). Best
checkpoint by val AUC; temperature fitted on val for that checkpoint.

Operational safeguards in `train.py`: checkpoints every 15 min and at every
epoch end (`last.pt`, resumes automatically, mid-epoch included), a
wall-clock cap (`max_wall_hours`), SIGTERM/SIGINT save-and-exit, and a CPU
temperature guard checked every optimizer step (pause at ≥ 93 °C until
≤ 88 °C; paused time counts toward the wall cap). `run_v1.sh` runs the job
as a systemd user unit at nice 15 with `CPUQuota=150%` and `MemoryMax=7G`.

## 4. Export and API drop-in

`python -m rc_train.export` folds BatchNorm into the convolutions and
writes `model.npz` (parameters + a `__graph__` op list), `model.pt` (raw
state_dict) and `model.json` with `architecture: "npgraph"`. The API gains
`reality_api/graph_backend.py`, a NumPy executor for that op list (conv
dense/depthwise, squeeze-excite, residual, GAP, linear, CAM), selected by
the manifest's `architecture`; v0 (`verifier_cnn`) is untouched and stays
the default. Split weights (`model.npz.part-NNN`) work as for v0.

To try v1 locally: `RC_MODEL_DIR=~/models/reality-check/v1 uv run uvicorn …`
(see `api/README.md`). Note v1's `input_size` is 224, so the API's
minimum-size check rejects images whose short side is under 224 px (v0:
128).

Tests (`training/tests`): manifest round trip / determinism, group split
proportions, leakage and dedupe, storage hashing, transforms (incl. parity
with the API's preprocessing), sampling weights, metrics against brute
force, temperature fit, and the export round trip (NumPy graph vs torch:
probabilities within 1e-4, feature maps within 1e-3, split parts, sha
check, CAM).

## 5. Reproduce

See `training/README.md`.
