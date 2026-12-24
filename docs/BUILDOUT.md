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

---

## 2. Backend (backend agent, 2026-12-23)

Done: section 1.6, with the deviations below. Details and API reference are in
`api/README.md`. Commits fbe6d39..3a213ce on this branch.

### 2.1 What exists

- `api/` uv package `reality-api` (Python 3.12, `uv.lock`), `src/reality_api/`:
  `config.py` (env `RC_*`), `model.py` (manifest, loader, NumPy backend),
  `torch_backend.py` (original PyTorch module, optional), `preprocess.py`
  (sniffing, limits, EXIF, face crop), `gradcam.py`, `schemas.py`,
  `errors.py`, `main.py` (`create_app()`, `app`).
- Weights moved to `api/models/v0/` (`cnn_weights.pth` unchanged,
  sha256 `1ed2c0...6337f`), plus `cnn_weights.npz` (exported from the .pth)
  and `model.json` (labels, mean/std, temperature 1.0, both hashes). The loader
  rejects a hash mismatch; torch loads use `weights_only=True`.
- Endpoints: `GET /api/health`, `POST /api/predict` (field `files`, max 10,
  `?heatmap=true`, `?crop=true|false`), legacy `POST /predict` (field `image`,
  `{percent_ai}`), `GET /api/docs`. Old `api/app.py` removed: the legacy
  route plus CORS for localhost:3000 covers it (run uvicorn on port 5000 for
  the old CRA frontend).
- **Contract for the frontend:** a well-formed `/api/predict` request is
  always 200, and per-file failures are entries with `ok: false`, `status`,
  `error: {code, message}`. Only whole-request problems use 4xx
  (`413 request_too_large`, `422 too_many_files`, `422 invalid_request`).
  Every error body is `{"error": {"code", "message"}}`. No `str(e)` leaks.
- CORS: `https://reality.vas-anbu.dev`, `http://localhost:5173`,
  `http://127.0.0.1:5173`, `http://localhost:3000`, `http://127.0.0.1:3000`;
  GET/POST, no credentials. Override with `RC_CORS_ORIGINS` (JSON list).
- `api/Dockerfile`: multi-stage uv build on `python:3.12-slim-bookworm`, user
  10001, no torch, `HEALTHCHECK` on `/api/health` (Python urllib, since the image has no curl), single uvicorn
  worker on :8000. `--target test` runs ruff + pytest in the image env.

### 2.2 Deviations from the plan

- **No PyTorch at runtime.** CPU torch alone made the image 1.9 GB (torch
  lib 860 MB), far over the 1 GB target. `VerifierCNN` is re-implemented in
  NumPy (`NumpyPredictor`). Tests assert it matches PyTorch: probabilities to
  1e-5, logits to 1e-4, heatmaps to 1e-3, npz == pth exactly. Image now 597 MB
  on disk / 150 MB compressed, 63 MiB RAM after a request. Cost: about 10 ms
  per image instead of 1.4 ms (flex CPU, 2 BLAS threads), 75 ms for a batch
  of 10, 8 ms per heatmap, 22 ms face detection. `RC_BACKEND=torch` brings
  back the original module, and with it `RC_DEVICE=cuda`. GPU passthrough
  was not set up: it is not worth it for this model.
- **Heatmap is not plain Grad-CAM.** Grad-CAM (channel-averaged gradients)
  was all zero for 9/10 AI fixtures with this model. It now uses gradient x activation
  (HiResCAM-style) on `logit[c] - logit[other]`. With a max-pool + linear head
  this gives each conv4 position's exact share of the margin. The gradient is
  computed analytically (fc1 row routed through max-pool), and the torch
  backend computes the same map with autograd as a cross-check. The map is
  16x16, so it is coarse.
- **Face crop margin 0.6, square, shrunk/shifted to fit, never padded.** On
  the fixtures, every StyleGAN face box already fills about 70% of the frame,
  so the crop is the whole image (the framing the model expects). The real
  portraits do get cropped. Result: with crop 19/20, without crop 19/20, only
  tpdne_3 missed in both. The tighter, unclamped 30% crop in section 1.3
  scored 18/20. Margins 0.3-1.0 all gave 19/20 on these 20 images, so this
  says nothing about other images.
- Rate limiting is not in the app. Do it in Caddy if needed. The app caps
  concurrent inference at 2 (`RC_MAX_CONCURRENT_INFERENCE`).

### 2.3 Checks run (flex-core)

- `uv run ruff check .`, `ruff format --check`, `mypy` (strict, src + tests):
  clean.
- `uv run pytest`: 54 passed, 2 skipped (parametrized hash cases
  that do not apply). They cover: health; fixture regression snapshot in both crop modes
  (misses == {tpdne_3}, real p_ai <= 0.05); legacy contract; no-face warning;
  face box geometry; heatmap is a 256x256 PNG; PNG/WebP/JPEG; EXIF rotation;
  415 for text/GIF/SVG/empty and for a name that lies; truncated JPEG 422;
  decompression-bomb headers (30000^2, 7000^2, 9000x16) 413; per-file 413;
  body 413 by Content-Length and by chunked streaming; mixed batch; too many
  files; missing field; structured 404; CORS allow/deny; torch/NumPy parity;
  sha mismatch; npz export round trip.
- `docker build --target test`: ruff clean, pytest passed, with the torch-only
  tests skipped.
- Runtime container run with `--read-only --tmpfs /tmp --cap-drop ALL
  --security-opt no-new-privileges:true --memory 1g --cpus 2`, bound to
  127.0.0.1 only. Checked: runs as uid 10001, health is `healthy`, a
  predict batch (AI + real + README.md) gave correct labels and heatmaps,
  and the README came back as a 415 entry. CORS header present for the deployed
  origin and absent for `https://evil.example`. Test container removed after.
  Local images `reality-check-api:dev` / `:test` are still present.

### 2.4 Notes for the next agents

- Frontend: send `files` (repeatable), read `results[i].ok`. `heatmap_png_b64`
  is about 110-125 KB of base64 per image, so request it only when the
  toggle is on, or per image.
  `face.crop_box` is in original-image pixels (after EXIF rotation).
  `explanation` + top-level `disclaimer` are display-ready strings.
- Deploy: build `docker build -t reality-check-api:<sha> api`. For compose, the
  container already sets `RC_MODEL_DIR`, `RC_BACKEND=numpy` and BLAS threads (2).
  It works under `read_only: true` + tmpfs `/tmp` + `cap_drop: [ALL]`.
  Caddy `request_body max_size` should be >= 101 MB to match the app's own cap
  (10 x 10 MB + 1 MB); the app enforces its limit anyway.
- `scripts/eval_fixtures.py` still needs torchvision, which is not in the api
  env. Use the scratch venv, or run the pytest snapshot instead.

---

## 3. Frontend (frontend agent, 2026-12-23)

Done: section 1.7, plus the CRA removal from 1.9 step 3. Commits 9bc4c93..(this
docs commit). Details in `web/README.md`.

### 3.1 What exists

- Removed: `src/`, `public/`, root `package.json`/`package-lock.json`
  (react-scripts, tfjs, mobilenet, netlify-cli, @netlify/functions,
  web-vitals), `netlify.toml`, `.idea/`. Root `.gitignore` replaced.
- `web/`: Vite 8, React 19, TypeScript 7 (strict, `noUncheckedIndexedAccess`),
  npm with Node LTS from mise. Runtime deps are only react, react-dom and the
  bundled Bricolage Grotesque font. The page makes no third-party requests, so
  a strict `default-src 'self'` CSP works; it needs `img-src 'self' data: blob:`.
- API base: `VITE_API_BASE` at build time, default `/api`. `vite` and
  `vite preview` bind 127.0.0.1 and proxy `/api` to `RC_API_PROXY`
  (default `http://127.0.0.1:8000`).
- Features: drop zone, keyboard-operable file picker and paste; client checks
  (JPEG/PNG/WebP, 10 MB, 10 files, with a reason for each rejected file);
  upload progress (XHR); "Clear results" cancels requests in flight. Each photo
  gets a card with the scored region drawn as crop marks, a headline, the score
  (shown as `<1%`/`>99%` when saturated), a `role="meter"` scale with the
  0.3/0.7 verdict zones, the server explanation and warnings. Heatmaps are
  fetched per photo on demand (`?heatmap=true`, same crop setting) and have a
  strength slider. Failed photos can be retried. A "Find the face first" switch
  sends `crop=true|false`. Health status retries with backoff. History keeps
  the last 50 results in localStorage (96 px face thumbnails, validated on
  load, degrades on quota errors, clear with confirm). The server disclaimer is
  in the footer and a short one sits at the top. aria-live summaries replace
  `alert()`. Dark by default, light via `prefers-color-scheme`;
  `prefers-reduced-motion` turns off the needle, scan and wordmark motion.
- Design: the "|" of the wordmark is reused as the meter needle (mint = real,
  magenta = AI, hatched middle = can't tell); history is a contact sheet.

### 3.2 Checks run (flex-core)

- `npx tsc --noEmit`: clean. `npm run build`: 239 KB JS (75 KB gzip), 11 KB CSS.
- `npx vitest run`: 40 passed. Covers the API client (abort, network and
  structured errors), validation, history (corrupt data, quota), formatting,
  Meter, ResultCard, and App flows: batch with a failed file, history and
  clear, rejection before upload, crop=false, on-demand heatmap that is cached,
  retry.
- Playwright 1.66 with chromium headless shell (downloaded into
  `~/.cache/ms-playwright`): `--project mocked` 2 passed. With `E2E_LIVE=1`
  against `uv run uvicorn reality_api.main:app --port 8000` on flex, the live
  test passed: bill_clinton labeled real, tpdne_1 labeled AI, a 256 px heatmap
  loaded and the slider changed its opacity. Backend and preview servers were
  stopped afterward.
- `npm audit`: 0 vulnerabilities.
- Screenshots (desktop dark at 1360 px, mobile light at 390 px) against the
  live backend were reviewed by eye; they are not committed.

### 3.3 Notes for the next agents

- Deploy: `cd web && npm ci && npm run build`, then copy `web/dist/` to the
  site dir. The SPA fallback (`try_files {path} /index.html`) is harmless but
  not needed (single page). Hashed files under `/assets/` can be cached as
  immutable; `index.html` should not be.
- To smoke-test the deployed site, run the live project with `baseURL` pointed
  at it, or run `vite preview` with `RC_API_PROXY=https://reality.vas-anbu.dev`.
- `npm run test:e2e:live` uses POSIX env syntax (fine on flex).
- Root `README.md` is still the old Windows/CRA text; it needs the rewrite
  from 1.9 step 3.

---

## 4. Deployment (deploy agent, 2026-12-23)

Live at https://reality.vas-anbu.dev (LAN + tailnet only). Commits on this
branch: 2b0373d (deploy/), c253567 + 1206c44 (README). Nothing pushed.

### 4.1 What runs where (flex-core)

- **API**: compose project `~/services/reality-check` (`compose.yaml` + `.env`
  with `RC_IMAGE_TAG`; repo copy in `deploy/compose.yaml`). Container
  `reality-check-api`, image `reality-check-api:<short sha>` (now `1206c44`),
  `127.0.0.1:8087:8000` only, `restart: unless-stopped`, `mem_limit`/`memswap_limit`
  1g, `cpus: 2`, `pids_limit: 128`, read-only root + tmpfs `/tmp` (64m),
  `cap_drop: [ALL]`, `no-new-privileges`, healthcheck on `/api/health`,
  `oom_score_adj: 600`, label `flex.tier=T4`.
- **Priority**: `/etc/flex-priority.conf` gained `ctr reality-check-api 600 50`
  (T4, with a comment line above it; backup at
  `~/.config/backup-2026-12-23/flex-priority.conf.pre-reality`).
  Gotcha: an inline `# comment` after the weight breaks the parser
  (`read kind name adj w` puts the comment into `w`), so comments must be on
  their own line. After a container recreate, cpu.weight returns to 100 until
  the next enforce pass (at most about 2 min); oom_score_adj comes from compose
  right away.
- **Frontend**: `web/dist` copied to `/srv/reality-check/site` (root-owned,
  world-readable; `/home/vas` is 750, so caddy could not read it there).
- **Caddy**: block `reality.vas-anbu.dev` appended to `/etc/caddy/Caddyfile`
  (copy in `deploy/Caddyfile.snippet`): `import cf`, zstd/gzip,
  `request_body max_size 110MB`, `/api/*` to 127.0.0.1:8087, static files with
  SPA fallback, `/assets/*` immutable cache, `index.html` no-cache, same
  security headers as dev plus CSP (`default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; ...; frame-ancestors 'none'`)
  and `X-Frame-Options DENY`. Backup:
  `~/.config/backup-2026-12-23/caddy/Caddyfile.pre-reality`. Validated with
  the cf.env loaded, then `systemctl reload caddy`.
  Side effect: the FastAPI `/api/docs` page cannot load its Swagger CDN assets
  under this CSP on the deployed site; README says to use it locally.
- **DNS**: Cloudflare A `reality.vas-anbu.dev -> 100.117.137.88`, not proxied,
  TTL 300, created via API (token read from `~/services/caddy/cf_token` inside
  the command). Let's Encrypt (YE2) cert issued via DNS-01 within seconds,
  valid to 2027-03-23.
- **Gatus**: endpoint "reAlity|check" (group flex, every 5m, ntfy after 3
  failures; status 200, `[BODY].status == ok`, cert > 7 days). Backup:
  `~/.config/backup-2026-12-23/gatus-config/config.yaml.pre-reality`.
- `~/services/README.md`: added a `reality-check/` line.
- **Laptop** (vas-ideapad3): `C:\Users\vasan\Remote\dev-hosts-switch.ps1` now
  manages `$names = dev.vas-anbu.dev, reality.vas-anbu.dev` with the same tag
  `# flex-dev-switch` and logic (backup `dev-hosts-switch.ps1.bak-2026-12-23`).
- **Redeploy**: `deploy/deploy.sh` from a checkout on flex (needs mise shims
  on PATH for npm, and sudo): builds the image tagged with HEAD, builds web,
  rsyncs to `/srv`, writes `.env`, `docker compose up -d`, waits for health.

### 4.2 Checks run

- `caddy validate` (with cf.env) printed "Valid configuration"; caddy active
  after reload; `https://dev.vas-anbu.dev/` still 200 (from flex and laptop).
- Container healthy; `docker inspect`: OomScoreAdj 600, 1 GiB, 2 CPUs,
  read-only root; port listens on 127.0.0.1:8087 only. After flex-priority
  restart: oom_score_adj 600, cpu.weight 50 (also 50 again after the
  redeploy's enforce pass).
- ufw: 80/443 allowed only from 192.168.0.0/24 and on tailscale0.
- Gatus logged `endpoint=reAlity|check ... success=true`.
- Laptop: ran the scheduled task "flex dev.vas-anbu.dev switch" (result 0);
  hosts has both names on 192.168.0.250 with the tag, and both resolve to it
  (Tailscale is off on the laptop at home).
- Laptop curl over https: `/` 200 (cert verified), `/api/health` ok, POST
  `/api/predict` with bill_clinton.jpg + tpdne_1.jpg -> real (p_ai 4e-06) and
  ai (0.999998), repeated after the redeploy with the same labels.
  Response headers include CSP, HSTS, `Cache-Control: no-cache` on `/`.
- Headless Chromium (Playwright on flex) against the live site at 390 px and
  1280 px: uploaded the two fixtures, both result cards rendered with correct
  verdicts, no horizontal overflow, no console errors (so no CSP violations).
  Screenshots reviewed. Minor cosmetic: at the meter ends the needle overlaps
  the "real"/"AI" captions.
- `deploy/deploy.sh` run end to end: deployed `reality-check-api:1206c44`,
  healthy.

### 4.3 Leftovers / notes

- Old image tag `318dbd2` removed. `reality-check-api:dev` and `:test` from
  the backend agent are still on flex (about 1.8 GB together); delete when
  no longer needed.
- No backups needed (no server-side state).
- The deployed commit lives only on this local branch; if the worktree is
  removed, rebuild from the repo once the branch is merged.

## 5. Review and final status (review agent, 2026-12-23)

Independent review of `main..claude/tuneup-2026-12-feat-buildout` and of the
live deployment. Nothing was pushed.

### 5.1 Problems found and fixed

| Commit | Problem | Fix and test |
| --- | --- | --- |
| `0c17eb5` | **Memory DoS.** One request of ten 8000x5000 JPEGs (0.8 MB each, inside every limit) OOM-killed the 1 GB container. Each was decoded at full size (about 120 MB RGB) and all ten were held until inference. | Decode at a working size of at most 2048 px (JPEG via libjpeg draft scaling), keep at most 512 px per image, scale face boxes back to original coordinates. `api/tests/test_large_images.py` (6 tests: working size, rotated originals, kept-image cap, boxes in original coordinates, 10 x 40 MP batch). Measured in a container with the production limits: 3 concurrent 10 x 40 MP JPEG batches peak at 238 MiB, PNG batches at 450 MiB, no OOM. |
| `4e59816` | **Valid batch rejected.** Ten files near the 10 MB limit (97 MB) got 400 "There was an error parsing the body": Starlette spools uploads to `/tmp`, a 64 MB tmpfs, while the body limit is about 101 MB. The compose file also defaulted to a removed image tag, and `deploy.sh` never updated an existing compose file. | tmpfs 128 MB; `RC_IMAGE_TAG` now required; `deploy.sh` installs a changed `compose.yaml` and keeps `compose.yaml.bak`. `api/tests/test_deploy_config.py` checks tmpfs size against `Settings().max_body_bytes` and the tag. |
| `e4a2526` | The `caddy validate` hint (`env $(sudo cat cf.env)`) puts the Cloudflare token in the process list. Dockerfile comment still said CPU torch. | Hint now sources the file inside `sudo sh -c`; ran it: "Valid configuration". Comment fixed. |
| `6447446` | UX: at scores near 0 or 1 the meter needle covered the "real"/"AI" captions; "can't tell" was not centered on the middle zone. | Captions in 30/40/30 columns below the needle. New Playwright test (390 and 1280 px) failed before, passes after. |
| `ca0c32c` | Docs: README curl example sent `crop=true` as a form field (ignored); it is a query parameter. | Fixed; README and api/README describe the working-size decode and the RAM-backed temp spool. |

### 5.2 Reviewed and found OK

- Uploads: type from magic bytes only; header dimension check before decode;
  per-file and whole-body caps (header and streaming); filenames are only
  echoed in JSON (React escapes them); nothing is written outside tmpfs, no
  path is built from user input (no traversal surface).
- CORS: only `https://reality.vas-anbu.dev` and localhost dev origins, no
  credentials; `https://evil.example` gets no `Access-Control-Allow-Origin`.
- Headers on the site: CSP (`default-src 'self'`, no third-party origins),
  HSTS, nosniff, `frame-ancestors 'none'` + `X-Frame-Options DENY`,
  Referrer-Policy, Permissions-Policy.
- Container: uid 10001, read-only root, cap_drop ALL, no-new-privileges,
  1 GiB, 2 CPUs, 128 pids, OomScoreAdj 600, cpu.weight 50 (flex-priority T4
  reapplied to the new container).
- Exposure: API listens on `127.0.0.1:8087` only. Caddy listens on `*:80/443`
  but ufw default-denies incoming and allows 80/443 only from
  `192.168.0.0/24` and `tailscale0`. DNS points to the Tailscale IP. The
  legacy `/predict` route is not proxied by Caddy (405 from the site).
- Not fixed, accepted for a LAN demo: no rate limiting (CPU is capped at 2
  cores and T4 priority); `/api/docs` blocked by CSP on the deployed site.

### 5.3 Checks run after the fixes

- api: `ruff check`, `ruff format --check`, `mypy` (strict) clean;
  `pytest`: 62 passed, 2 skipped. `docker build --target test` passed.
- web: `tsc --noEmit` clean; vitest 40 passed; Playwright 4 passed (3 mocked
  including the new meter test, 1 live against the deployed container via the
  preview proxy).
- Redeployed with `deploy/deploy.sh`: `reality-check-api:ca0c32c`, healthy,
  tmpfs 128m, compose updated (old copy in `compose.yaml.bak`).
- On the live site from flex: 10 x 40 MP JPEG batch 200 in 1.3 s, 97 MB batch
  200, container not OOM-killed, 0 restarts. From the laptop: `/` 200 with a
  verified cert, `/api/health` ok.

### 5.4 Final status

**What works:** upload (drop, picker, paste) of up to 10 JPEG/PNG/WebP photos
of up to 10 MB each, optional face crop, verdict with score and meter,
on-demand heatmap, local history, health line, disclaimer. FastAPI backend
with the original weights (NumPy port), deployed on flex-core.

**URL:** https://reality.vas-anbu.dev (LAN and tailnet only).

**Try it:** open the URL and drop a face photo, or
`curl -F files=@face.jpg "https://reality.vas-anbu.dev/api/predict?crop=true"`.
Test photos are in `api/tests/fixtures/{real,ai}/`.

**Model accuracy (measured on the live API today):** 19/20 on the bundled
fixtures with crop and 19/20 without. All 10 real portraits correct (highest
p_ai 0.00095 with crop, 0.00009 without); 9/10 StyleGAN faces correct,
`tpdne_3` missed (p_ai 0.158). This set is small and easy (studio portraits vs
StyleGAN), scores are uncalibrated, and diffusion-model fakes were never
tested, so treat the model as a demo only.

**Owner decisions:**
1. Merge `claude/tuneup-2026-12-feat-buildout` into `main` (the deployed
   commit `ca0c32c` exists only on this local branch).
2. Keep the v0 model as a demo with the disclaimer, or fund a real test set
   (diffusion fakes, candid real photos) and a replacement model (section 1.3).
3. Approve the backend's departures from plan: NumPy inference in the image
   (10 ms vs 1.4 ms per image, much smaller image) and gradient x activation
   heatmaps.
4. Whether `/api/docs` should work on the site (self-host Swagger assets).
5. Cleanup on flex: images `reality-check-api:dev`, `:test`, `:1206c44`;
   `~/tmp/rc-eval/.venv` (about 2 GB); `~/tmp/rc-review` (review test images);
   `~/services/reality-check/compose.yaml.bak`; older Playwright browsers in
   `~/.cache/ms-playwright`.
6. Optional: a Caddy rate limit if the site is ever opened beyond the LAN.
