# Hosting on Vercel

The public site runs as one Vercel project, `reality-check`, with no home server involved:

- `web/` is built with `npm run vercel-build` (plain `vite build`) and served as static files.
- `api/index.py` runs the FastAPI app as a Python function. `/api/*` and the legacy `/predict` route to it.
- `vercel.json` holds the builds, routes and security headers (the CSP mirrors the Caddyfile).
- `.vercelignore` keeps tests, docs, deploy files, `.pth` weights and the PyTorch backend out of the upload.

Production URL: https://reality-check-vas13.vercel.app

## Runtime choices

- NumPy backend only. No PyTorch.
- `opencv-python-headless` is kept for the Haar face detector. With it, the function bundle is about 258 MB, under Vercel's 500 MB limit. Vercel prints "exceeds the standard size; optimizing dependencies" and still deploys.
- `api/requirements.txt` pins the runtime packages to the versions in `api/uv.lock`. A test checks that the two stay in step.
- The predictor loads on first use, because the function may not run the ASGI lifespan.
- Web and API share one origin, so the browser needs no CORS entry for the Vercel URL.

## Request size

Vercel rejects function request bodies over 4.5 MB. The web client handles this in `web/src/lib/upload.ts`, only in the Vercel build (`npm run vercel-build` sets `VITE_SHRINK_UPLOADS=1`). Other builds, such as the flex-core/Caddy one, send photos as picked, so the web UI and the API score the same bytes.

- Photos longer than 2048 px on a side, or larger than 2.5 MB, are re-encoded as JPEG in the browser. It tries 2048 px at quality 0.9, then 0.8, then 1536 px and 1024 px. Photos are prepared one at a time, so only one is decoded in memory at once.
- Re-encoding changes the pixels the model sees, so scores can differ slightly from the original file. Transparent areas are filled with white, while the API drops the alpha channel without compositing.
- Photos are grouped into requests of at most 4 MiB each.
- If a photo is still too large, it fails with a clear message. The other photos are still checked.
- Face boxes come back scaled to the original photo.

Clients that post straight to the API (curl, scripts) must keep bodies under 4.5 MB themselves.

## Weights

`api/models/v0/cnn_weights.npz` can ship whole or split as `cnn_weights.npz.part-000`, `-001`, and so on. The loader joins the parts and checks the sha256 from `model.json` on the joined bytes. The current deployment uses the split form, because it was uploaded through the Vercel API file by file.

## Deploying again

With the Vercel CLI logged in, from the repo root:

```sh
vercel link --project reality-check
vercel deploy --prod
```

The CLI uploads the whole `cnn_weights.npz`, so no split is needed.

Deployment protection is set to previews only. The production URL is public, and preview URLs need a Vercel login.
