/**
 * Issue #572: a background colour for the iOS Live Activity.
 *
 * A colour field next to "Notification Colour", the same text box plus swatch
 * (see issue-454-notification-colour.spec.ts), saved as its own option.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, assertWsCalled } from '../helpers/panel';

const KEY = 'notify_live_activity_background';

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await bootPanel(page, {}, {}, { settingsLevel: 'advanced' });
  await clickTab(page, 'settings');
  const sec = page.locator('button[data-sec="notifications"]').first();
  await expect(sec).toBeVisible({ timeout: 8_000 });
  await sec.click();
});

test('the field renders as a colour field after Notification Colour', async ({ page }) => {
  const field = page.locator('.wd-colorfield').filter({ has: page.locator(`[data-opt="${KEY}"]`) }).first();
  await expect(field).toBeVisible({ timeout: 8_000 });
  await expect(field.locator('.wd-color-sw')).toHaveValue('#101820');
  await expect(field.locator(`input[data-opt="${KEY}"]`)).toHaveValue('');
  const order = await page.locator('[data-ftype="color"]').evaluateAll(
    (els) => els.map((el) => el.getAttribute('data-opt')),
  );
  expect(order.indexOf(KEY)).toBe(order.indexOf('notify_icon_color') + 1);
});

test('a picked colour saves as its own option', async ({ page }) => {
  const field = page.locator('.wd-colorfield').filter({ has: page.locator(`[data-opt="${KEY}"]`) }).first();
  await field.locator('.wd-color-sw').evaluate((el: HTMLInputElement) => {
    el.value = '#1c1c1e';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await expect(field.locator(`input[data-opt="${KEY}"]`)).toHaveValue('#1C1C1E');

  await page.locator('#wd-settings-save').first().click();
  const calls = await assertWsCalled(page, 'ha_washdata/set_options');
  const options = calls[calls.length - 1].options as Record<string, unknown>;
  expect(options[KEY]).toBe('#1C1C1E');
  expect(options.notify_icon_color).toBeUndefined();
});
