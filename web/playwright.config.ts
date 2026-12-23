import { defineConfig, devices } from '@playwright/test';

// Two projects:
//  - "mocked": /api is intercepted in the browser; no backend needed.
//  - "live": talks to a real backend through the preview server's proxy
//    (RC_API_PROXY, default http://127.0.0.1:8000). Run with E2E_LIVE=1.
const live = process.env.E2E_LIVE === '1';
const port = 4173;

export default defineConfig({
  testDir: './e2e',
  timeout: 30_000,
  retries: process.env.CI ? 1 : 0,
  reporter: [['list']],
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'mocked', testMatch: /mocked\.spec\.ts/, use: { ...devices['Desktop Chrome'] } },
    ...(live ? [{ name: 'live', testMatch: /live\.spec\.ts/, use: { ...devices['Desktop Chrome'] } }] : []),
  ],
  webServer: {
    command: `npm run build && npm run preview -- --port ${port}`,
    url: `http://127.0.0.1:${port}`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
