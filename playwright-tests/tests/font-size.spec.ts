/**
 * Panel font-size slider (accessibility). Users who find the panel text too small
 * can scale everything from My Preferences. The panel is em-relative and :host has
 * no explicit font-size, so the slider sets the host font-size and the whole panel
 * scales. This verifies the live preview actually changes the host font size.
 */

import { test, expect } from '@playwright/test';
import { bootPanel } from '../helpers/panel';

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await bootPanel(page);
});

test('font-size slider scales the panel live', async ({ page }) => {
  await page.locator('#wd-settings-btn').click();
  await expect(page.locator('.wd-modal [data-gtab="prefs"]')).toBeVisible({ timeout: 8_000 });

  const slider = page.locator('#wd-pref-fontscale');
  await expect(slider).toBeVisible({ timeout: 8_000 });

  // Host starts at the inherited size (no explicit font-size).
  const before = await page.evaluate(
    () => document.querySelector('ha-washdata-panel')!.style.fontSize,
  );
  expect(before === '' || before === '100%').toBeTruthy();

  // Drag the slider up and fire input (live preview path).
  await slider.evaluate((el: HTMLInputElement) => {
    el.value = '1.4';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });

  const after = await page.evaluate(
    () => document.querySelector('ha-washdata-panel')!.style.fontSize,
  );
  // 1.4 -> 140% on the host; everything downstream is em so it all scales.
  expect(after).toBe('140%');

  // The readout reflects the new value.
  await expect(page.locator('#wd-pref-fontscale-val')).toHaveText('140%');
});

// #582: small labels (.7em-.78em) were 9.5-11 px at 100 % on HA's 14 px base. They now
// have a 12 px floor that follows the slider (--wd-fs), so 85 % still shrinks them.
test('#582: small labels are at least 12 px at 100 %, and the floor follows the slider', async ({ page }) => {
  // HA hands the panel 14 px; the fixture body is the browser's 16 px.
  await page.evaluate(() => { document.body.style.fontSize = '14px'; });
  const lbl = page.locator('.wd-stat-lbl').first();
  await expect(lbl).toBeVisible({ timeout: 8_000 });
  const size = () => lbl.evaluate((el) => parseFloat(getComputedStyle(el).fontSize));
  expect(await size()).toBeGreaterThanOrEqual(12);

  await page.locator('#wd-settings-btn').click();
  const slider = page.locator('#wd-pref-fontscale');
  await expect(slider).toBeVisible({ timeout: 8_000 });
  await slider.evaluate((el: HTMLInputElement) => {
    el.value = '0.85';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
  const at85 = await size();
  expect(at85).toBeLessThan(12);
  expect(at85).toBeCloseTo(12 * 0.85, 1);
});
