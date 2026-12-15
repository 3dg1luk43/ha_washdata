/**
 * Item 752: the unload reminder's settings sit under Notifications (its on switch,
 * delay, repeat and message); the confirmation hardware stays under Triggers & Door.
 * "Confirm Unload Manually" folded into the switch and is gone.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, assertWsCalled } from '../helpers/panel';
import { options } from '../helpers/ws-handlers';

async function openSection(page: any, sec: string, opts: Record<string, unknown> = options) {
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_options': { options: opts } }, {}, { settingsLevel: 'advanced' });
  await clickTab(page, 'settings');
  const btn = page.locator(`button[data-sec="${sec}"]`).first();
  await expect(btn).toBeVisible({ timeout: 8_000 });
  await btn.click();
}

function groupFields(page: any, label: string) {
  return page
    .locator(`.wd-subhead:text-is("${label}") + .wd-form-grid [data-opt]`)
    .evaluateAll((els: Element[]) => els.map((e) => e.getAttribute('data-opt')));
}

test('Notifications holds the Unload Reminder group, in order', async ({ page }) => {
  await openSection(page, 'notifications');
  await expect(page.locator('input[data-opt="notify_unload_enabled"]')).toHaveCount(1, { timeout: 8_000 });
  expect(await groupFields(page, 'Unload Reminder')).toEqual([
    'notify_unload_enabled',
    'notify_unload_delay_minutes',
    'notify_unload_repeat',
    'notify_unload_max_reminders',
    'notify_unload_message',
  ]);
  await expect(page.locator('input[data-opt="notify_unload_delay_minutes"]').first()).toHaveAttribute('min', '1');
  await expect(page.locator('textarea[data-opt="notify_unload_message"]')).toHaveCount(1);
  await expect(page.locator('[data-opt="unload_track_without_door"]')).toHaveCount(0);
});

test('Triggers & Door keeps only the confirmation entity', async ({ page }) => {
  await openSection(page, 'triggers');
  await expect(page.locator('.wd-field[data-field="unload_confirm_entity"]')).toBeVisible({ timeout: 8_000 });
  expect(await groupFields(page, 'Unload Confirmation')).toEqual(['unload_confirm_entity']);
  await expect(page.locator('.wd-subhead:text-is("Unload Reminder")')).toHaveCount(0);
  await expect(page.locator('[data-opt="unload_track_without_door"]')).toHaveCount(0);
  await expect(page.locator('[data-opt="notify_unload_delay_minutes"]')).toHaveCount(0);
  // The pump setting is not offered on a washer.
  await expect(page.locator('[data-opt="pump_stuck_duration"]')).toHaveCount(0);
});

test('a pump shows its stuck duration in its own group', async ({ page }) => {
  await openSection(page, 'triggers', { ...options, device_type: 'pump' });
  await expect(page.locator('[data-opt="pump_stuck_duration"]').first()).toBeVisible({ timeout: 8_000 });
  expect(await groupFields(page, 'Pump')).toEqual(['pump_stuck_duration']);
});

test('saving the switch sends notify_unload_enabled', async ({ page }) => {
  await openSection(page, 'notifications');
  const box = page.locator('input[data-opt="notify_unload_enabled"]').first();
  await expect(box).toHaveCount(1, { timeout: 8_000 });
  await page.locator('label.wd-switch-lbl:has(input[data-opt="notify_unload_enabled"])').first().click();
  await expect(box).toBeChecked();
  await page.locator('#wd-settings-save').first().click();
  const calls = await assertWsCalled(page, 'ha_washdata/set_options');
  const sent = calls[calls.length - 1].options as Record<string, unknown>;
  expect(sent).toHaveProperty('notify_unload_enabled', true);
  expect(sent).not.toHaveProperty('unload_track_without_door');
});
