# reAlity|check build-out notes

Shared notes for the agents building this out. Each agent appends its own
section at the end. Branch: `claude/tuneup-2026-12-feat-buildout`, worktree
`~/Projects/.claude-worktrees/reality-check-feat-buildout` on flex-core.
Never push; small commits.

---

## 1. Plan (planning agent, 2026-12-23)

### 1.1 Current state (main = f80d6a4)

Repo (last real change 2024-12-10, README tweak 2025-03-07):

| Path | What it is |
|---|---|
| `api/app.py` | Flask app, single `POST /predict` (multipart field `image`), returns `{"percent_ai": float}` |
| `api/cnn_weights.pth` | 134 KB PyTorch `state_dict` for `VerifierCNN` |
| `src/App.js` | Whole frontend in one file, inline styles; posts to hard-coded `http://127.0.0.1:5000/predict` |
| `src/App.test.js` | CRA boilerplate test (looks for "learn react", which does not exist, so it fails) |
| `package.json` | CRA (`react-scripts 5.0.1`), React 18, plus unused `@tensorflow/tfjs`, `@tensorflow-models/mobilenet`, `@netlify/functions`, `netlify-cli` |
| `netlify.toml` | Leftover from a reverted attempt (fa3d72e) to run the model as a Netlify function; `functions` dir no longer exists |
| `.idea/` | JetBrains project files committed |
| `README.md` | Windows-only "copy app.py to C:\Users\..." instructions; references a `requirements.txt` that never existed in history |

History: a172e98 added the backend (`final_cnn_model.pth`, softmax inside `forward`),
7f724ee..99cfa61 moved softmax out and swapped in `cnn_weights.pth`, fa3d72e
moved the API into `netlify/functions/` (cannot work: Netlify functions do not
run Python/PyTorch), faf1002 moved it back. Commit cd4672e "Delete .env"
deleted an **empty** file (checked: 0 bytes), so no secret leaked in history.
The UI's "BEGIN HERE" button opens a Google Drive folder (presumably where
users download `app.py` + weights) before it lets you upload.

### 1.2 What the model actually is

Verified by loading the weights (`scripts/eval_fixtures.py`):

- `VerifierCNN`: 4 x [Conv3x3(pad 1) -> ReLU -> MaxPool2], channels
  3->8->16->32->64, then `Linear(64*8*8, 2)`. **32,722 parameters.** No
  BatchNorm, no dropout. State-dict keys match exactly (`conv1..4`, `fc1`),
  loads with `torch.load(..., weights_only=True)`.
- Input: RGB, `Resize((128,128))` (aspect ratio **not** preserved, image is
  squashed), `ToTensor`, `Normalize(mean=(0.5647,0.4770,0.4273),
  std=(0.2724,0.2619,0.2676))` (dataset stats of whatever it was trained on;
  training code and dataset are not in the repo).
- Output: 2 logits; app applies softmax. **Index 0 = AI-generated, index 1 =
  real** (`percent_ai = probs[0][0]`). Consistent with torchvision
  `ImageFolder` alphabetical classes `fake`/`real`; the eval below confirms it
  (index 0 is high on StyleGAN images).
- Speed: ~1.4 ms per image on flex CPU (batch of 1, default torch threads, measured).
  The GPU is irrelevant for this model; CPU-only torch is the right default.
- Grad-CAM target: `conv4` output is 64x16x16 (before the last pool), so
  heatmaps will be coarse (16x16 upsampled), but cheap.

### 1.3 Measured quality on fixtures

Fixtures in `api/tests/fixtures/{real,ai}` (10 + 10, max 256 px, ~320 KB
total, provenance in `SOURCES.md`): real = public-domain U.S. official
portraits from Wikimedia Commons, ai = StyleGAN faces from
thispersondoesnotexist.com. Command:
`python scripts/eval_fixtures.py [dir] [--crop]` (torch, torchvision,
pillow; `opencv-python-headless<5` for `--crop`, OpenCV 5 dropped
`CascadeClassifier` from the main package).

| Variant | Accuracy | Misses |
|---|---|---|
| Original 1024/960 px downloads, whole image | 19/20 (95%) | tpdne_3 (p_ai 0.17) |
| Same, Haar face crop + 30% margin | 18/20 (90%) | tpdne_3 (0.02), tpdne_7 (0.40) |
| Stored 256 px fixtures, whole image | 19/20 (95%) | tpdne_3 (0.16) |
| Stored fixtures, face crop | 18/20 (90%) | tpdne_3 (0.04), tpdne_7 (0.14) |
| Re-encoded JPEG q60, whole image | 19/20 (95%) | tpdne_3 (0.16) |
| Re-encoded JPEG q60, face crop | 18/20 (90%) | tpdne_3 (0.05), tpdne_7 (0.09) |

All 10 real portraits score p_ai <= 0.024 in every variant. Probabilities are
extremely saturated (0.0000 / 1.0000 for most images), i.e. **uncalibrated**.

Honest read: this looks good but proves little.
- n=20 is tiny, and the two classes are trivially separable by style
  (studio-lit official portraits vs. StyleGAN's FFHQ-like framing). A
  shortcut learner would score the same.
- Only StyleGAN faces were tested. Modern fakes (SDXL, Flux, Midjourney,
  GPT-image, face swaps) were not, and a 33k-param CNN trained on a 2024
  student dataset almost certainly does not generalize to them.
- Face cropping *hurt* slightly on AI images, which suggests the model was
  trained on full StyleGAN-style frames (whole head + background), not tight
  crops. So the backend crop must use generous margins and square, FFHQ-like
  framing; keep a "no crop" path and A/B it on a bigger set.

Recommendation: ship the current model as **v0 / demo** with a clear "not
reliable for modern generators" disclaimer, and plan a replacement:
1. Build a proper eval set (>= 500 per class): real from FFHQ/CelebA-HQ
   holdout plus candid photos (phone pictures, varied lighting); fake from
   StyleGAN2/3 plus diffusion faces (SDXL, Flux, Midjourney) and some
   social-media-recompressed copies. Report accuracy, ROC-AUC, per-generator
   recall.
2. Replacement candidate: fine-tune a small pretrained backbone
   (EfficientNet-B0 / ConvNeXt-Tiny, or a frozen CLIP ViT-B/16 + linear head,
   which generalizes across generators much better in the literature) on a
   mixed dataset; export to ONNX for CPU inference.
3. Calibrate with temperature scaling on a held-out split; store the
   temperature next to the weights in a `model.json` manifest
   (`name`, `version`, `input_size`, `mean`, `std`, `labels`, `temperature`,
   `sha256`).
The backend must hide the model behind an interface so this swap is a
config change.

### 1.4 Problems to fix

Security:
- No upload size limit (Flask reads the whole body); no Pillow
  `MAX_IMAGE_PIXELS` handling (decompression bombs); `str(e)` returned to the
  client; `app.run(debug=True)` (Werkzeug debugger = RCE if ever exposed).
- `torch.load` without `weights_only=True` (pickle execution).
- CORS: `flask_cors` configured for localhost:3000 *and* a bare
  `@cross_origin()` that allows `*`; `netlify.toml` sets `ACAO: *` site-wide.
- No rate limiting, no content-type / magic-byte check.

Tooling / code:
- CRA is deprecated (react-scripts 5, webpack 5, Jest 27); large unused deps
  (tfjs, mobilenet, netlify-cli); boilerplate test fails; `logo.svg`,
  `reportWebVitals.js` unused; `.idea/` committed.
- Model is loaded at import with a relative path (`cnn_weights.pth` must be in
  CWD) and `exit(1)` on failure; no requirements/lockfile at all.
- Frontend: hard-coded API URL, `alert()` errors, single image, no a11y
  (buttons fine but result box is `position: fixed` and overlaps on mobile),
  confidence shown as "max(p, 1-p)" with no explanation, Google Drive gate.
- README is Windows-only and wrong.
- No face detection: users must crop manually ("preferably zoomed in").
- No tests, no CI, no Dockerfile.

### 1.5 Target layout

```
api/                      Python backend (uv project)
  pyproject.toml uv.lock
  src/reality_api/
    main.py               FastAPI app factory, routers
    config.py             pydantic-settings (env RC_*)
    model.py              VerifierCNN + loader, Predictor protocol
    preprocess.py         decode/validate, EXIF transpose, face crop
    gradcam.py
    schemas.py
  models/v0/cnn_weights.pth + model.json
  tests/ (pytest) tests/fixtures/{real,ai}
  Dockerfile
web/                      Vite + React + TS frontend
  src/ components/ lib/api.ts lib/history.ts
  tests/ (vitest) e2e/ (Playwright)
deploy/
  compose.yaml Caddyfile.snippet
scripts/eval_fixtures.py  (exists)
docs/BUILDOUT.md
```
Delete `src/`, `public/`, CRA `package.json`/lock, `netlify.toml`, `.idea/`
once `web/` replaces them (git mv weights to `api/models/v0/`).

### 1.6 Backend plan (agent B)

- **FastAPI** + uvicorn, Python 3.12, `uv` (`uv init --package`), deps:
  fastapi, uvicorn[standard], python-multipart, pillow, numpy, torch +
  torchvision from the CPU index (`[tool.uv.sources]` with
  `https://download.pytorch.org/whl/cpu`, explicit index; plain PyPI pulled a
  cu132 build on flex, ~2 GB), pydantic-settings, opencv-python-headless<5
  (or mediapipe / YuNet ONNX). Dev: pytest, httpx, ruff, mypy (strict on
  `reality_api`).
- Endpoints (all under `/api`):
  - `GET /api/health` -> `{status, model: {name, version, sha256}, device}`.
  - `POST /api/predict` multipart `files` (1..N, `RC_MAX_FILES` default 10),
    per-file result list:
    `{filename, label: "ai"|"real", p_ai, confidence, explanation, face:
    {found, box:[x,y,w,h]}, heatmap_png_b64?, warnings:[...]}`.
    `?heatmap=true` enables Grad-CAM. Per-file errors do not fail the batch
    (`{filename, error}`).
  - Keep `POST /predict` legacy alias returning `{percent_ai}` only until the
    new frontend lands, then drop.
- Validation: `RC_MAX_UPLOAD_MB` (default 10 per file) enforced while
  streaming; allowed types by magic bytes via Pillow (`JPEG, PNG, WEBP`),
  `Image.MAX_IMAGE_PIXELS = 40e6`, max side 8000, `ImageOps.exif_transpose`,
  convert to RGB. 413/415/422 with generic messages; log details server-side.
- Face crop: detect largest face; square box centered on face with ~60-80%
  margin (FFHQ-like framing; see 1.3, tight 30% crops hurt), clamp/pad to
  image; if no face, run on the whole image and add warning `no_face_found`.
  Make crop mode configurable (`RC_FACE_CROP=auto|off`) and test both on
  fixtures.
- Inference: `torch.set_num_threads(2)`, `torch.inference_mode()`, device
  `cuda` if `RC_DEVICE=auto` and available else CPU (CPU is the default and
  what the container ships; GPU optional, MX450 has 2 GB). Load model once in
  lifespan, `weights_only=True`, verify sha256 from `model.json`.
- Confidence + explanation: apply temperature from `model.json` (default 1.0
  until calibrated); bucket: >=0.9 "very likely", 0.7-0.9 "likely", 0.3-0.7
  "uncertain - the model cannot tell", plus a fixed disclaimer string that the
  model was trained on StyleGAN-era faces.
- Grad-CAM on `conv4` for the predicted class, jet/viridis overlay on the
  cropped face, PNG base64, 256 px.
- Tests (pytest): health; predict on every fixture (assert schema, assert
  the current 19/20 behavior as a regression snapshot, not as truth);
  oversize -> 413; non-image -> 415; truncated JPEG; decompression bomb
  (huge PNG header); batch with one bad file; no-face image (solid color);
  heatmap shape. `uv run pytest -q` must pass in the container too.
- Dockerfile: `python:3.12-slim`, uv multi-stage, non-root user, `--no-dev`,
  CPU torch only, `HEALTHCHECK` curl `/api/health`, `uvicorn
  reality_api.main:app --host 0.0.0.0 --port 8000 --workers 1`. Target image
  < 1 GB.

### 1.7 Frontend plan (agent C)

- `web/` with Vite + React 19 + TypeScript (strict), node from mise (lts =
  26 on flex). No UI framework needed; CSS modules or plain CSS with custom
  properties. Keep the `reAlity|check` wordmark.
- API base `/api` (same origin; Vite dev proxy to `localhost:8000`).
- Features: drag-and-drop zone + file picker (multiple, `accept=image/*`),
  client-side checks (type, size <= 10 MB, count <= 10), thumbnails, upload
  with progress state; result cards: image (or face crop with box), label,
  confidence bar (`role="meter"` with aria values), explanation text,
  heatmap toggle (opacity slider), warnings (no face found). History of last
  ~50 results in `localStorage` (thumbnail downscaled to ~96 px data URL,
  label, p_ai, timestamp), clear-history button. Prominent disclaimer.
- Dark theme by default, respects `prefers-color-scheme` and
  `prefers-reduced-motion`; mobile-first single column, cards grid on wide
  screens; keyboard-operable drop zone, visible focus, WCAG AA contrast,
  `aria-live` for results/errors (no `alert()`).
- Tests: vitest + @testing-library/react for the api client, history store,
  and result card; Playwright smoke (chromium only) that uploads one real and
  one AI fixture against a mocked `/api/predict` (route interception) and one
  run against the real backend in compose.
- Remove the Google Drive gate.

### 1.8 Deployment plan (agent D)

- `~/services/reality-check/` (compose project, like the others):
  - `api` service built from the repo (`build: context: <worktree>/api` or a
    tagged local image `reality-check-api:<git sha>`), no published ports on
    the host other than `127.0.0.1:8087:8000` (pick a free port; check
    `ss -ltn`), `restart: unless-stopped`, `mem_limit: 1g`, `cpus: 2`,
    `read_only: true` + tmpfs `/tmp`, `cap_drop: [ALL]`,
    `security_opt: [no-new-privileges:true]`, healthcheck.
  - Frontend: static `web/dist` copied to `~/services/reality-check/site/`
    and served directly by the host Caddy (caddy.service, systemd, not a
    container).
- Caddy (`/etc/caddy/Caddyfile`, follow the existing `dev.vas-anbu.dev`
  block: `import cf`, `encode`, same security headers):
  ```
  reality.vas-anbu.dev {
      import cf
      encode zstd gzip
      request_body { max_size 110MB }   # 10 files x 10 MB + overhead
      handle /api/* { reverse_proxy 127.0.0.1:8087 }
      handle { root * /home/vas/services/reality-check/site
               try_files {path} /index.html
               file_server }
      header { <same block as dev.vas-anbu.dev> 
               Content-Security-Policy "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'" }
  }
  ```
  `caddy validate` before `systemctl reload caddy`. Check which user caddy.service runs as and
  make sure it can read the site dir (or put the site under `/srv/reality-check`).
- DNS: Cloudflare A record `reality.vas-anbu.dev -> 100.117.137.88`
  (Tailscale IP, DNS-only/grey cloud, not proxied), created via the API with
  the token read inside the command from `~/services/caddy/cf_token`
  (never echo it). Retry with backoff. Result: reachable only on the tailnet
  (and LAN via 192.168.0.250 if a split-DNS/hosts entry is wanted); ufw
  already limits 80/443 to LAN + tailscale0. No port forwards, no tunnels.
- `/etc/flex-priority.conf`: add `ctr reality-check-api 600 50` (T4-ish: a
  toy service, shed before core services, after ollama), then
  `sudo systemctl restart flex-priority`.
- Gatus: add an HTTP monitor for `https://reality.vas-anbu.dev/api/health`.
- Backups: nothing stateful (history is client-side); no change.
- Update `~/services/README.md` with the new entry.

### 1.9 Suggested order and acceptance

1. Backend (1.6) + tests green -> commit per step (scaffold, model module,
   preprocessing, endpoints, gradcam, Dockerfile).
2. Frontend (1.7) -> vitest + Playwright (mocked) green.
3. Remove CRA/netlify/.idea, rewrite README (Linux/macOS/Windows via uv and
   npm, docker compose quickstart).
4. Deploy (1.8), then Playwright smoke against `https://reality.vas-anbu.dev`
   from flex over Tailscale.
5. Model replacement (1.3) is a separate, larger task; do not block 1-4 on it.

Run heavy work (`docker build`, `npm ci`, pip installs, training) under
`nice -n 10`. A scratch eval venv exists at `~/tmp/rc-eval/.venv`
(torch 2.16 cu132 build, torchvision, pillow, opencv 4) and can be deleted.
