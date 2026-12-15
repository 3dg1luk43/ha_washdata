/**
 * #555: Notifications > Services holds the "Live Progress Replaces Start/Finish
 * Cards" switch, right after the Live Progress list it acts on, at the Basic
 * level. Off by default; saving it sends notify_live_replaces_cards.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, assertWsCalled } from '../helpers/panel';
import { options } from '../helpers/ws-handlers';

async function openNotifications(page: any) {
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_options': { options } });
  await clickTab(page, 'settings');
  const btn = page.locator('button[data-sec="notifications"]').first();
  await expect(btn).toBeVisible({ timeout: 8_000 });
  await btn.click();
}

test('the switch follows Live Progress Services and starts off', async ({ page }) => {
  await openNotifications(page);
  const box = page.locator('input[data-opt="notify_live_replaces_cards"]').first();
  await expect(box).toHaveCount(1, { timeout: 8_000 });
  await expect(box).not.toBeChecked();
  const fields = await page
    .locator('.wd-subhead:text-is("Services") + .wd-form-grid [data-opt]')
    .evaluateAll((els: Element[]) => els.map((e) => e.getAttribute('data-opt')));
  const live = fields.indexOf('notify_live_services');
  expect(live).toBeGreaterThanOrEqual(0);
  expect(fields[live + 1]).toBe('notify_live_replaces_cards');
  await expect(
    page.locator('label.wd-switch-lbl:has(input[data-opt="notify_live_replaces_cards"])').first(),
  ).toContainText('Live Progress Replaces Start/Finish Cards');
});

test('saving the switch sends notify_live_replaces_cards', async ({ page }) => {
  await openNotifications(page);
  const box = page.locator('input[data-opt="notify_live_replaces_cards"]').first();
  await expect(box).toHaveCount(1, { timeout: 8_000 });
  await page.locator('label.wd-switch-lbl:has(input[data-opt="notify_live_replaces_cards"])').first().click();
  await expect(box).toBeChecked();
  await page.locator('#wd-settings-save').first().click();
  const calls = await assertWsCalled(page, 'ha_washdata/set_options');
  const sent = calls[calls.length - 1].options as Record<string, unknown>;
  expect(sent).toHaveProperty('notify_live_replaces_cards', true);
});
