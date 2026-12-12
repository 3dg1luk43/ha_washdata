/**
 * #563: the manual recording notification's settings sit under Notifications in
 * their own Manual Recording group (switch, warning period, message).
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, assertWsCalled } from '../helpers/panel';
import { options } from '../helpers/ws-handlers';

async function openNotifications(page: any) {
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_options': { options } }, {}, { settingsLevel: 'advanced' });
  await clickTab(page, 'settings');
  const btn = page.locator('button[data-sec="notifications"]').first();
  await expect(btn).toBeVisible({ timeout: 8_000 });
  await btn.click();
}

test('Notifications holds the Manual Recording group, in order', async ({ page }) => {
  await openNotifications(page);
  await expect(page.locator('input[data-opt="notify_recording_enabled"]')).toHaveCount(1, { timeout: 8_000 });
  const fields = await page
    .locator('.wd-subhead:text-is("Manual Recording") + .wd-form-grid [data-opt]')
    .evaluateAll((els: Element[]) => els.map((e) => e.getAttribute('data-opt')));
  expect(fields).toEqual([
    'notify_recording_enabled',
    'notify_recording_warn_hours',
    'notify_recording_message',
  ]);
  await expect(page.locator('input[data-opt="notify_recording_warn_hours"]').first()).toHaveAttribute('min', '0');
  await expect(page.locator('textarea[data-opt="notify_recording_message"]')).toHaveCount(1);
});

test('saving the switch sends notify_recording_enabled', async ({ page }) => {
  await openNotifications(page);
  const box = page.locator('input[data-opt="notify_recording_enabled"]').first();
  await expect(box).toHaveCount(1, { timeout: 8_000 });
  await page.locator('label.wd-switch-lbl:has(input[data-opt="notify_recording_enabled"])').first().click();
  await expect(box).toBeChecked();
  await page.locator('#wd-settings-save').first().click();
  const calls = await assertWsCalled(page, 'ha_washdata/set_options');
  const sent = calls[calls.length - 1].options as Record<string, unknown>;
  expect(sent).toHaveProperty('notify_recording_enabled', true);
});
