import { expect, test } from '@playwright/test';

const VIEWPORTS = [
  { name: 'mobile-360', width: 360, height: 780 },
  { name: 'mobile-390', width: 390, height: 844 },
  { name: 'tablet-768', width: 768, height: 1024 },
  { name: 'laptop-1024', width: 1024, height: 768 },
  { name: 'desktop-1440', width: 1440, height: 900 },
] as const;

/** The static host cannot run the BFF; stub only the public /api/* envelope. */
async function stubBff(page: import('@playwright/test').Page) {
  await page.route('**/api/status', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        mode: 'UNAVAILABLE',
        fastapi_configured: false,
        fastapi_reachable: false,
        model_loaded: false,
        model_artifact_available: false,
        decision_threshold: 0.3,
        threshold_source: 'canonical_report',
        project_version: '0.1.0',
        message: 'Static-host smoke test: backend not configured.',
      }),
    })
  );
  await page.route('**/api/health', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        status: 'degraded',
        api_status: 'proxy_unconfigured',
        model_loaded: false,
        model_artifact_available: false,
        project_version: '0.1.0',
      }),
    })
  );
}

for (const viewport of VIEWPORTS) {
  test(`static dashboard renders without overflow at ${viewport.name}`, async ({ page }) => {
    const consoleErrors: string[] = [];
    page.on('console', (message) => {
      if (message.type() === 'error') consoleErrors.push(message.text());
    });

    await page.setViewportSize({ width: viewport.width, height: viewport.height });
    await stubBff(page);
    await page.goto('/', { waitUntil: 'networkidle' });

    await expect(page.getByRole('heading', { name: 'Credit Risk Scoring' })).toBeVisible();
    await expect(page.getByRole('status')).toBeVisible();

    const hasOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1
    );
    expect(hasOverflow, `horizontal overflow at ${viewport.name}`).toBe(false);
    expect(consoleErrors, `console errors at ${viewport.name}: ${consoleErrors.join(' | ')}`).toEqual([]);
  });
}

test('UNAVAILABLE mode blocks live prediction without DEMO fallback', async ({ page }) => {
  await stubBff(page);
  await page.goto('/', { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Credit Assessment' }).first().click();

  const submit = page.getByRole('button', { name: /Predict Credit Risk/i });
  await expect(submit).toBeDisabled();
  await expect(page.getByText(/LIVE Prediction Submission Blocked/i)).toBeVisible();
});
