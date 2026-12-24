import { expect, test } from '@playwright/test';
import { AI_PHOTO, REAL_PHOTO } from './paths';

const MODEL = { name: 'verifier-cnn', version: 'v0', sha256: 'abc' };

function result(filename: string, label: 'ai' | 'real') {
  const p = label === 'ai' ? 0.98 : 0.01;
  return {
    filename,
    ok: true,
    label,
    p_ai: p,
    confidence: Math.max(p, 1 - p),
    verdict: 'very_likely',
    explanation: label === 'ai' ? 'Very likely AI-generated.' : 'Very likely a real photo.',
    face: { found: true, count: 1, box: [60, 50, 120, 140], crop_box: [20, 10, 236, 226] },
    image: { format: 'JPEG', width: 256, height: 256 },
    heatmap_png_b64: null,
    warnings: [],
  };
}

test.beforeEach(async ({ page }) => {
  await page.route('**/api/health', (route) =>
    route.fulfill({
      json: { status: 'ok', model: MODEL, backend: 'numpy', device: 'cpu', face_detector: 'haar' },
    }),
  );
  await page.route('**/api/predict**', async (route) => {
    const body = route.request().postDataBuffer()?.toString('latin1') ?? '';
    const names = [...body.matchAll(/filename="([^"]+)"/g)].map((m) => m[1] ?? '');
    await route.fulfill({
      json: {
        model: MODEL,
        disclaimer: 'Mocked disclaimer.',
        results: names.map((n) => result(n, n.startsWith('tpdne') ? 'ai' : 'real')),
      },
    });
  });
});

test('upload a real and an AI photo (mocked API)', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1, name: 'reAlity|check' })).toBeVisible();
  await expect(page.getByTestId('server-status')).toHaveText('Model v0 ready');

  await page.getByTestId('file-input').setInputFiles([REAL_PHOTO, AI_PHOTO]);
  await expect(page.getByRole('article', { name: 'Real photo' })).toBeVisible();
  await expect(page.getByRole('article', { name: 'AI-generated' })).toBeVisible();
  await expect(page.getByText('Mocked disclaimer.')).toBeVisible();
  await expect(page.getByRole('region', { name: 'Recent checks' }).getByRole('listitem')).toHaveCount(2);

  // History survives a reload.
  await page.reload();
  await expect(page.getByRole('region', { name: 'Recent checks' }).getByRole('listitem')).toHaveCount(2);
});

test('the file picker is reachable by keyboard', async ({ page }) => {
  await page.goto('/');
  const button = page.getByRole('button', { name: 'Choose photos' });
  for (let i = 0; i < 5 && !(await button.evaluate((el) => el === document.activeElement)); i++) {
    await page.keyboard.press('Tab');
  }
  await expect(button).toBeFocused();
  const chooser = page.waitForEvent('filechooser');
  await page.keyboard.press('Enter');
  expect((await chooser).isMultiple()).toBe(true);
});

test('meter needle does not cover the scale captions', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  for (const width of [390, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/');
    await page.getByTestId('file-input').setInputFiles([REAL_PHOTO, AI_PHOTO]);
    for (const name of ['Real photo', 'AI-generated']) {
      const card = page.getByRole('article', { name });
      await expect(card).toBeVisible();
      const needle = await card.locator('.meter-needle').boundingBox();
      const track = await card.locator('.meter-track').boundingBox();
      const captions = card.locator('.meter-scale span');
      expect(needle && track).toBeTruthy();
      for (let i = 0; i < 3; i++) {
        const cap = await captions.nth(i).boundingBox();
        expect(cap).toBeTruthy();
        expect(needle!.y + needle!.height).toBeLessThanOrEqual(cap!.y);
      }
      // "can't tell" sits under the middle (0.3 to 0.7) zone.
      const mid = await captions.nth(1).boundingBox();
      const center = mid!.x + mid!.width / 2;
      expect(Math.abs(center - (track!.x + track!.width / 2))).toBeLessThan(track!.width * 0.05);
    }
  }
});
