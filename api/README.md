# reality-api

Backend for reAlity|check: scores face photos as real or AI-generated.
FastAPI, Python 3.12, managed with [uv](https://docs.astral.sh/uv/).

> Experimental demo. The v0 model is a 33k-parameter CNN trained on
> StyleGAN-era faces. It is not reliable for modern generators, and its
> scores are not calibrated probabilities. See `docs/BUILDOUT.md`.

## Run

```sh
cd api
uv sync                      # dev tools + optional torch (CPU wheels)
uv run uvicorn reality_api.main:app --reload --port 8000
# old CRA frontend expects http://127.0.0.1:5000/predict:
uv run uvicorn reality_api.main:app --port 5000
```

Docker (CPU, NumPy backend, non-root):

```sh
docker build -t reality-check-api api
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL \
  --security-opt no-new-privileges:true -p 127.0.0.1:8087:8000 reality-check-api
docker build --target test api   # ruff + pytest inside the image env
```

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/api/health` | `{status, model: {name, version, sha256}, backend, device, face_detector}` |
| POST | `/api/predict` | multipart field `files` (1..`RC_MAX_FILES`); query `heatmap=true`, `crop=true/false` |
| POST | `/predict` | legacy: multipart field `image`, returns `{"percent_ai": float}` |
| GET | `/api/docs` | OpenAPI UI |

`/api/predict` returns `{model, disclaimer, results: [...]}` with one entry per
file, in upload order. Success entries:
`{filename, ok: true, label: "ai"|"real", p_ai, confidence, verdict:
"very_likely"|"likely"|"uncertain", explanation, face: {found, count, box:
[x,y,w,h], crop_box: [l,t,r,b]}, image: {format, width, height},
heatmap_png_b64, warnings}`. Warnings: `no_face_found`, `multiple_faces`,
`low_resolution`.

A bad file does not fail the batch: it becomes
`{filename, ok: false, status, error: {code, message}}` (`415
unsupported_media_type`, `413 file_too_large`, `413
image_dimensions_too_large`, `422 corrupt_image`). Whole-request problems
return a real HTTP status with `{"error": {code, message}}`: `413
request_too_large`, `422 too_many_files`, `422 invalid_request`. The legacy
endpoint always uses real HTTP statuses.

## Pipeline

1. Read at most `RC_MAX_UPLOAD_MB` per file; whole body capped at
   `max_files x max_upload + 1 MB` (by `Content-Length` and while streaming).
2. Type from magic bytes only (JPEG, PNG, WebP). Header dimensions checked
   before decoding (`RC_MAX_SIDE`, `RC_MAX_PIXELS`), then decode, EXIF
   transpose, RGB. Large images are decoded to a working copy of at most
   2048 px (JPEG via libjpeg scaling) and each kept crop is capped at 512 px,
   so a batch of 40 MP images stays far below the 1 GB container limit. Face
   boxes are reported in original-image coordinates.
3. Face crop (OpenCV Haar cascade, largest face): square box with
   `RC_FACE_MARGIN` (0.6) of the face size on each side, shrunk/shifted to
   stay inside the image. FFHQ-style images come out uncropped, which matches
   how the model was trained. No face: whole image + `no_face_found`.
4. Squash-resize to 128x128, normalize, CNN, softmax with the manifest
   temperature. Index 0 = AI.
5. Heatmap (optional): gradient x activation on conv4 for the predicted
   class margin, 16x16 upsampled, JET overlay, 256 px PNG.

## Model

`models/v0/model.json` describes the model (labels, mean/std, temperature,
sha256 of both weight files). The loader refuses files whose hash does not
match. Backends:

- `numpy` (default, used in Docker): NumPy re-implementation reading
  `cnn_weights.npz`. About 10 ms per image on flex-core's CPU.
- `torch`: the original module on `cnn_weights.pth` (`weights_only=True`).
  Needed for `RC_DEVICE=cuda`. Regenerate the npz after changing the .pth:
  `uv run python -m reality_api.torch_backend export models/v0`.

Tests check that the two backends agree (probabilities, logits, heatmaps).

`architecture: "npgraph"` manifests (model v1 and later, exported by
`training/`, see `docs/MODEL-V1.md`) load through `graph_backend.py`, a
NumPy executor for the exported op list; numpy backend only. Point
`RC_MODEL_DIR` at the export directory to try one. v1 runs at about
0.1 s per image on flex-core and needs a short side of at least 224 px.

## Settings (env)

| Var | Default |
|---|---|
| `RC_MODEL_DIR` | `api/models/v0` |
| `RC_BACKEND` | `numpy` (`torch`) |
| `RC_DEVICE` | `cpu` (`cuda`, `auto`; torch only) |
| `RC_NUM_THREADS` | 2 (torch) |
| `RC_MAX_CONCURRENT_INFERENCE` | 2 |
| `RC_MAX_UPLOAD_MB` | 10 |
| `RC_MAX_FILES` | 10 |
| `RC_MAX_PIXELS` | 40000000 |
| `RC_MAX_SIDE` | 8000 |
| `RC_FACE_CROP` | `auto` (`off`) |
| `RC_FACE_MARGIN` | 0.6 |
| `RC_CORS_ORIGINS` | JSON list; default `https://reality.vas-anbu.dev` plus localhost/127.0.0.1 on ports 5173 and 3000 |
| `RC_LEGACY_ENDPOINT` | `true` |
| `RC_DOCS_ENABLED` | `true` (`false` in deploy/compose.yaml) |

## Checks

```sh
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```
