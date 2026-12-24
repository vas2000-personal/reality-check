# reAlity|check web

Vite + React 19 + TypeScript frontend for the reAlity|check API in `../api`.

## Run it

Node 22 or newer (on flex: `mise` provides Node LTS).

```sh
npm ci
npm run dev          # http://127.0.0.1:5173, proxies /api to 127.0.0.1:8000
```

Start the backend in another shell (`cd ../api && uv run uvicorn reality_api.main:app --port 8000`).

## Configuration

| Variable | Used by | Default | Meaning |
|---|---|---|---|
| `VITE_API_BASE` | build | `/api` | API base URL baked into the bundle. Keep the default when the site and API share an origin (Caddy serves `/api/*` from the backend). |
| `RC_API_PROXY` | dev/preview server | `http://127.0.0.1:8000` | Where `vite` and `vite preview` proxy `/api`. |

A cross-origin `VITE_API_BASE` also needs that origin in the backend's `RC_CORS_ORIGINS`.

## Scripts

| Command | What it does |
|---|---|
| `npm run build` | Type-check, then build static files into `dist/` |
| `npm run preview` | Serve `dist/` on 127.0.0.1:4173 with the `/api` proxy |
| `npm run typecheck` | `tsc --noEmit` |
| `npm test` | vitest unit and component tests (jsdom) |
| `npm run test:e2e` | Playwright smoke test with `/api` mocked in the browser |
| `npm run test:e2e:live` | Playwright smoke test against a real backend on `RC_API_PROXY` |

Playwright needs Chromium once: `npx playwright install chromium-headless-shell`.

## Layout

```
src/
  App.tsx                 page state: uploads, results, heatmaps, history
  components/             Wordmark, DropZone, ResultCard, Meter, HistoryPanel, ServerStatus
  lib/api.ts              typed API client (XHR for upload progress)
  lib/validate.ts         client-side limits (mirrors the server)
  lib/history.ts          last 50 results in localStorage
  lib/thumb.ts            96 px thumbnails for the history
  lib/format.ts           score, headline and warning text
tests/                    vitest
e2e/                      Playwright (mocked and live projects)
```

## Notes

- Photos are scored by the backend. The browser keeps only small thumbnails and scores in
  `localStorage` (key `reality-check:history:v1`); "Clear history" deletes them.
- Heatmaps are requested per photo, only when asked for (each is about 120 KB).
- The font (Bricolage Grotesque) is bundled, so the page makes no third-party requests and
  works under `default-src 'self'`.
