import { expect, test } from '@playwright/test';
import { AI_PHOTO, REAL_PHOTO } from './paths';

// Runs against the real backend (no interception). Start it first, e.g.
//   cd api && uv run uvicorn reality_api.main:app --port 8000
// then: E2E_LIVE=1 npx playwright test --project live

test('real backend scores a real and an AI fixture and draws a heatmap', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByTestId('server-status')).toContainText('ready', { timeout: 15_000 });

  await page.getByTestId('file-input').setInputFiles([REAL_PHOTO, AI_PHOTO]);
  const cards = page.getByTestId('result');
  await expect(cards).toHaveCount(2);
  const aiCard = page.locator('[data-testid="result"][data-label="ai"]');
  const realCard = page.locator('[data-testid="result"][data-label="real"]');
  await expect(aiCard).toHaveCount(1, { timeout: 20_000 });
  await expect(realCard).toHaveCount(1);
  await expect(aiCard.getByRole('meter')).toHaveAttribute('aria-valuenow', /^(7\d|8\d|9\d|100)$/);
  await expect(realCard.getByRole('meter')).toHaveAttribute('aria-valuenow', /^([0-9]|[12]\d)$/);
  await expect(aiCard.getByRole('heading')).toContainText('AI-generated');
  await expect(realCard.getByRole('heading')).toContainText('real photo', { ignoreCase: true });

  await aiCard.getByRole('button', { name: 'Show heatmap' }).click();
  const heat = aiCard.getByRole('img', { name: /Heatmap of the regions/ });
  await expect(heat).toBeVisible({ timeout: 20_000 });
  const size = await heat.evaluate((img) => (img as HTMLImageElement).naturalWidth);
  expect(size).toBe(256);
  await aiCard.getByRole('slider', { name: 'Heatmap strength' }).fill('30');
  await expect(heat).toHaveCSS('opacity', '0.3');
});
