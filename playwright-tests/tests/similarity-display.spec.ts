/**
 * The raw match score is shown as a similarity (0-1), not a "confidence" percentage
 * (0.6.3, assessment of #549/#550: on real installs it predicts a right program
 * barely better than chance mid-cycle). The Playground's verdict is the cycle-end
 * label verdict the live integration runs, not a 0.7 / 0.4 cut on that score.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, setHandler } from '../helpers/panel';
import cyclesData from '../fixtures/mock-data/cycles.json';

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await bootPanel(page);
});

test('cycles table: the score column is Similarity, shown 0-1 with two decimals', async ({ page }) => {
  const cycles = (cyclesData as any).cycles.map((c: any, i: number) =>
    i === 0 ? { ...c, match_confidence: 0.834 } : c);
  await setHandler(page, 'ha_washdata/get_device_cycles', { ...(cyclesData as any), cycles });
  await clickTab(page, 'history');
  const table = page.locator('table').filter({ has: page.locator('tr[data-cid]') }).first();
  await expect(table.locator('thead')).toContainText('Similarity', { timeout: 8_000 });
  await expect(table.locator('thead')).not.toContainText('Confidence');
  const row = page.locator('tr[data-cid="cyc-001"]');
  await expect(row).toContainText('0.83');
  await expect(row).not.toContainText('83%');
});

test('playground analysis: the verdict is the label verdict, the score a similarity', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  const side = page.locator('.wd-pg-sim-side');
  // Default mock outcome: would_label true for "Cotton 40°C", confidence 0.82.
  await expect(side).toContainText('Would be labelled "Cotton 40°C" at cycle end', { timeout: 8_000 });
  await expect(side).toContainText('Similarity');
  await expect(side).toContainText('0.82');
  await expect(side).not.toContainText('Strong match');
  await expect(side).not.toContainText('82%');
});

test('playground analysis: a close call says why it would ask for review', async ({ page }) => {
  await setHandler(page, 'ha_washdata/run_playground_cycle_detail', {
    cycle_id: 'cyc-001', label: 'Cotton 40°C', duration_s: 1740,
    series: [], events: [], alerts: [], config_summary: { device_type: 'washing_machine', off_delay: 180 },
    outcome: {
      detected: true, detected_count: 1, termination_reason: 'smart', status: 'completed',
      final_duration_s: 1740, matched_profile: 'Cotton 40°C', confidence: 0.91,
      would_label: false, label_profile: null, label_reason: 'margin',
    },
  });
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  const side = page.locator('.wd-pg-sim-side');
  // A high raw score with a close runner-up: until 0.6.3 this read "Strong match".
  // Live asks only while the program's review budget lasts, so this promises none.
  await expect(side).toContainText('Not labelled: Too close to the runner-up. Asks for review unless', { timeout: 8_000 });
  await expect(side).toContainText('May ask for review');
  await expect(side).not.toContainText('Would ask for review');
  await expect(side).not.toContainText('Strong match');
});

test('playground analysis: a weak fit says it would not be labelled and not asked', async ({ page }) => {
  // Live asks for review only when the label gate refuses a close call (margin or
  // ambiguous); below the Learning Similarity or with no fit it asks nothing.
  await setHandler(page, 'ha_washdata/run_playground_cycle_detail', {
    cycle_id: 'cyc-001', label: 'Cotton 40°C', duration_s: 1740,
    series: [], events: [], alerts: [], config_summary: { device_type: 'washing_machine', off_delay: 180 },
    outcome: {
      detected: true, detected_count: 1, termination_reason: 'smart', status: 'completed',
      final_duration_s: 1740, matched_profile: 'Cotton 40°C', confidence: 0.41,
      would_label: false, label_profile: null, label_reason: 'below_floor',
    },
  });
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  const side = page.locator('.wd-pg-sim-side');
  await expect(side).toContainText('Not labelled and not asked: Below the Learning Similarity', { timeout: 8_000 });
  await expect(side).not.toContainText('Would ask for review');
});

test('playground analysis: a run that never finished shows no review verdict', async ({ page }) => {
  await setHandler(page, 'ha_washdata/run_playground_cycle_detail', {
    cycle_id: 'cyc-001', label: 'Cotton 40°C', duration_s: 1740,
    series: [], events: [], alerts: [], config_summary: { device_type: 'washing_machine', off_delay: 180 },
    outcome: { detected: false, detected_count: 0, matched_profile: null, confidence: null,
      would_label: false, label_profile: null, label_reason: 'no_cycle' },
  });
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  const side = page.locator('.wd-pg-sim-side');
  await expect(side).toBeVisible({ timeout: 8_000 });
  await expect(side).not.toContainText('Would ask for review');
});

test('settings history: a change from Apply all says so; a hand edit does not', async ({ page }) => {
  await setHandler(page, 'ha_washdata/get_settings_changelog', {
    changelog: [
      { key: 'off_delay', old: 180, new: 373, timestamp: '2026-11-29T10:00:00+00:00', source: 'apply_suggestions' },
      { key: 'min_power', old: 2, new: 3, timestamp: '2026-11-28T10:00:00+00:00', source: 'user' },
    ],
    sources: {},
  });
  await clickTab(page, 'settings');
  await page.locator('[data-action="toggle-settings-history"]').click();
  const rows = page.locator('table.wd-table tbody tr');
  await expect(rows.first()).toContainText('applied from suggestions', { timeout: 8_000 });
  await expect(rows.nth(1)).not.toContainText('applied from suggestions');
});
