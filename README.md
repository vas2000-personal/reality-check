# reAlity|check

Upload a face photo and get a second opinion on whether it is a real photo or
AI-generated. Live at **https://reality.vas-anbu.dev** (reachable from the home
LAN and the tailnet only).

> **Limits.** This is an experimental demo. The model is a small CNN
> (about 33k parameters) trained on StyleGAN-era faces. It is not reliable for
> modern generators (diffusion models, face swaps) or heavily edited photos,
> and its scores are not calibrated probabilities. Do not use it to make
> decisions about people.
>
> Details, measured numbers and known failure modes: [docs/MODEL-CARD.md](docs/MODEL-CARD.md).

## Using it

1. Open https://reality.vas-anbu.dev.
2. Drop face photos on the page, click **Choose photos**, or paste an image.
   JPEG, PNG or WebP, up to 10 MB each and 10 at a time.
3. Keep **Find the face first** on for photos where the face is small; the
   model then scores a square around the largest face it finds.
4. Each photo gets a verdict (**Real photo**, **AI-generated** or
   **Can't tell**), an AI score and a meter. **Show heatmap** shows which areas
   drove the score.

Photos are scored in memory and not stored on the server (uploads over 1 MB
pass through a RAM-backed temp directory and are deleted after the request). The "Recent checks"
list lives only in your browser (localStorage) and can be cleared from the page.

From the command line:

```sh
curl -F files=@face.jpg "https://reality.vas-anbu.dev/api/predict?crop=true"   # crop is a query parameter
curl https://reality.vas-anbu.dev/api/health
```

The full API (batch uploads, heatmaps, error codes) is in
[api/README.md](api/README.md). When running locally, interactive docs are at
`http://127.0.0.1:8000/api/docs` (on the deployed site the page CSP blocks the
Swagger UI CDN assets).

## Layout

| Path | What |
| --- | --- |
| `api/` | FastAPI backend (Python 3.12, uv). NumPy inference by default, optional PyTorch. Weights in `api/models/v0/`. |
| `web/` | Vite + React + TypeScript frontend. |
| `deploy/` | Docker Compose file, Caddy block and deploy script used on flex-core. |
| `scripts/` | Evaluation helpers (`eval_fixtures.py`). |
| `tools/` | `robustness_eval.py`: score shifts under JPEG, resize, crop (reports in `docs/eval/`). |
| `docs/MODEL-CARD.md` | Model card: intended use, data provenance, metrics, failure modes. |
| `docs/BUILDOUT.md` | Design notes, measured accuracy and decisions. |

## Running it locally

Works on Linux, macOS and Windows. You need [uv](https://docs.astral.sh/uv/)
and Node.js 22 or newer.

Backend (http://127.0.0.1:8000):

```sh
cd api
uv sync                                   # dev tools + CPU-only PyTorch (optional backend)
uv run uvicorn reality_api.main:app --reload --port 8000
```

Frontend (http://127.0.0.1:5173, forwards `/api` to the backend), in a second shell:

```sh
cd web
npm ci
npm run dev
```

Or run only the backend in Docker (no PyTorch in the image, runs as non-root):

```sh
docker build -t reality-check-api api
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL \
  --security-opt no-new-privileges:true -p 127.0.0.1:8000:8000 reality-check-api
```

and point the frontend at it with `npm run dev` as above.

### Tests

```sh
cd api && uv run ruff check . && uv run mypy && uv run pytest
cd web && npm run typecheck && npm test && npm run test:e2e   # e2e uses mocked API answers
```

`npm run test:e2e:live` runs the browser test against a real backend on
127.0.0.1:8000.

## Deployment (flex-core)

- API: compose project `~/services/reality-check` (copy in
  `deploy/compose.yaml`), container `reality-check-api`, bound to
  `127.0.0.1:8087`, 1 GB / 2 CPU limits, read-only root, healthcheck,
  `restart: unless-stopped`. Priority tier T4 in `/etc/flex-priority.conf`.
- Frontend: static build in `/srv/reality-check/site`, served by the host Caddy
  together with a `/api/*` proxy (`deploy/Caddyfile.snippet`). TLS via
  Cloudflare DNS-01.
- DNS: `reality.vas-anbu.dev` A record to the Tailscale IP (not proxied); at
  home without Tailscale the laptop's hosts switch maps it to the LAN IP.
- Monitoring: Gatus endpoint "reAlity|check" on `/api/health`.
- Redeploy from a checkout on flex: `deploy/deploy.sh` (builds the image tagged
  with the commit, builds the frontend, copies it to `/srv`, restarts the
  container, waits for health). Needs `docker`, `npm` (mise) and sudo.

## Deployment (Vercel, public)

The public copy runs on Vercel at https://reality-check-vas13.vercel.app, with
the static web build and the FastAPI app as a Python function in one project.
The browser shrinks large photos so each request stays under Vercel's 4.5 MB
body limit. See `docs/VERCEL.md` for the setup and how to redeploy.
