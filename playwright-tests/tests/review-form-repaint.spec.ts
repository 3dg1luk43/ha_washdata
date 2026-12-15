/**
 * The cycle dialog's Review form keeps what was typed across a repaint.
 *
 * Quality, Recorded reference, Tags, Notes and Profile live only in the form until
 * Save Review. A repaint the user did not cause (a toast, a cycle event, another
 * device's update) rebuilt the form from the saved review and wiped them. The form
 * is now snapshotted before every repaint, for the cycle it belongs to, and the
 * draft stays in the dialog: closing without saving leaves the saved review as it
 * was.
 */

import { test, expect, Page } from '@playwright/test';
import { bootPanel, clickTab } from '../helpers/panel';

async function boot(page: Page) {
  await page.goto('/');
  await bootPanel(page);
  await page.evaluate(() => {
    const w = window as any;
    w.__ws_handlers['ha_washdata/set_ml_review'] = () => ({ success: true });
    w.__ws_handlers['ha_washdata/get_profile_envelope'] = () => ({ envelope: null });
    w.__ws_handlers['ha_washdata/get_cycle_power_data'] = (msg: any) => ({
      cycle_id: msg.cycle_id,
      samples: Array.from({ length: 30 }, (_, i) => [i * 60, i < 2 || i > 27 ? 3 : 900]),
      sample_count: 30, decimated: false, full_duration_s: 1740,
      profile_name: null,
      status: 'completed', artifacts: [], restart_gaps: [], is_reference: false,
    });
  });
}

async function openReview(page: Page, cid: string) {
  await clickTab(page, 'history');
  await page.locator(`tr[data-cid="${cid}"]`).click();
  await expect(page.locator('#wd-cyc-canvas')).toBeVisible({ timeout: 5_000 });
  await page.locator('button[data-maction="cyc-review"]').click();
  await expect(page.locator('#wd-cyc-rev-notes')).toBeVisible();
}

async function fill(page: Page) {
  await page.locator('#wd-cyc-rev-quality').selectOption('bad');
  await page.locator('#wd-cyc-rev-golden').check();
  await page.locator('.wd-cyc-rev-tag[value="noise"]').check();
  await page.locator('#wd-cyc-rev-label').selectOption('Eco 60°C');
  await page.locator('#wd-cyc-rev-notes').fill('door left open');
}

const repaint = (page: Page) =>
  page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._render());

test('a background repaint keeps the unsaved Review form', async ({ page }) => {
  await boot(page);
  await openReview(page, 'cyc-003');
  await fill(page);
  await page.locator('#wd-cyc-rev-notes').blur();
  await repaint(page);
  await expect(page.locator('#wd-cyc-rev-quality')).toHaveValue('bad');
  await expect(page.locator('#wd-cyc-rev-golden')).toBeChecked();
  await expect(page.locator('.wd-cyc-rev-tag[value="noise"]')).toBeChecked();
  await expect(page.locator('#wd-cyc-rev-label')).toHaveValue('Eco 60°C');
  await expect(page.locator('#wd-cyc-rev-notes')).toHaveValue('door left open');
});

test('closing without saving leaves the saved review as it was', async ({ page }) => {
  await boot(page);
  await openReview(page, 'cyc-003');
  await fill(page);
  await repaint(page);
  await page.locator('button[data-maction="cancel"]').first().click();
  await expect(page.locator('#wd-cyc-rev-notes')).toHaveCount(0);
  await openReview(page, 'cyc-003');
  await expect(page.locator('#wd-cyc-rev-quality')).toHaveValue('');
  await expect(page.locator('#wd-cyc-rev-golden')).not.toBeChecked();
  await expect(page.locator('.wd-cyc-rev-tag[value="noise"]')).not.toBeChecked();
  await expect(page.locator('#wd-cyc-rev-notes')).toHaveValue('');
});

test("another cycle's dialog does not take over the form", async ({ page }) => {
  await boot(page);
  await openReview(page, 'cyc-003');
  await fill(page);
  // A dialog for another cycle replaces this one while its form is still mounted.
  await page.evaluate(() => {
    const el = document.querySelector('ha-washdata-panel') as any;
    const m = el._modal;
    el._modal = { ...m, cycleId: 'cyc-001', ml: null, reviewLabel: undefined };
    el._render();
  });
  await expect(page.locator('#wd-cyc-rev-notes')).toHaveValue('');
  await expect(page.locator('#wd-cyc-rev-quality')).toHaveValue('');
});
