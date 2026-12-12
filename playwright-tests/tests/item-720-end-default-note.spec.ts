import { test, expect } from '@playwright/test';
import { bootPanel, clickTab } from '../helpers/panel';

// Register item 720: end settings are no longer suggested, so one changed from its
// default shows the default under the field. Stop and Start get no note.
test('a changed Off Delay shows its default, an unchanged one does not', async ({ page }) => {
  await page.goto('/');
  await bootPanel(page, {
    'ha_washdata/get_options': {
      options: { off_delay: 373, min_off_gap: 480, stop_threshold_w: 1.0 },
      defaults: { off_delay: 180, min_off_gap: 480 },
    },
  });
  await clickTab(page, 'settings');
  await expect(page.locator('input[data-opt="off_delay"]').first()).toHaveValue('373', { timeout: 8_000 });
  await expect(page.locator('[data-cnote="off_delay"]').first()).toContainText('Default: 180 s');
  await expect(page.locator('[data-cnote="min_off_gap"]:visible')).toHaveCount(0);
  await expect(page.locator('[data-cnote="stop_threshold_w"]:visible')).toHaveCount(0);
});
