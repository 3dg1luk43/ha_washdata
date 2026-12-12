import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, setHandler } from '../helpers/panel';

// #542: one quiet line under the lifetime total on the Maintenance tab says how
// often the appliance runs; the period is chosen there and remembered per browser.
const win = (per_week: number | null, per_month: number | null, gap: number | null, days: number | null) =>
  ({ window_days: days, count: 10, span_days: 90, per_week, per_month, median_gap_days: gap });

const LOG = {
  log: [], due: [], event_types: ['descale', 'other'], reminders: {}, cycles_since: {},
  custom_tasks: [], status: [], programs_available: [], programs: {},
  lifetime_cycle_count: 212,
  usage: { '30': win(4.4, 19.1, 1.5, 30), '90': win(4.1, 17.7, 1.7, 90), '365': win(3.9, 17.0, 1.8, 365), all: win(null, null, 2.0, null) },
  limits: { tasks_max: 20, name_max: 60, cycles_max: 100000, days_max: 3650 },
};

async function openMaintenance(page: any) {
  await clickTab(page, 'history');
  const sub = page.locator('[data-hsub="maintenance"]').first();
  await expect(sub).toBeVisible({ timeout: 8_000 });
  await sub.click();
}

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_maintenance_log': LOG });
});

test('the usage line shows the last 90 days by default', async ({ page }) => {
  await openMaintenance(page);
  const line = page.locator('.wd-usage-line');
  await expect(line).toContainText('About 4.1 cycles a week (17.7 a month), typically every 1.7 days', { timeout: 8_000 });
  await expect(page.locator('#wd-usage-range')).toHaveValue('90');
});

test('the period choice changes the line and is remembered', async ({ page }) => {
  await openMaintenance(page);
  await page.locator('#wd-usage-range').selectOption('30');
  await expect(page.locator('.wd-usage-line')).toContainText('About 4.4 cycles a week (19.1 a month)');
  expect(await page.evaluate(() => localStorage.getItem('wd-usage-range'))).toBe('30');
});

test('too little history says so instead of a rate', async ({ page }) => {
  await openMaintenance(page);
  await page.locator('#wd-usage-range').selectOption('all');
  await expect(page.locator('.wd-usage-line')).toContainText('Not enough history yet');
});

test('an empty period says so', async ({ page }) => {
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_maintenance_log': { ...LOG, usage: { ...LOG.usage, '30': { ...win(0, 0, null, 30), count: 0 } } } });
  await openMaintenance(page);
  await page.locator('#wd-usage-range').selectOption('30');
  await expect(page.locator('.wd-usage-line')).toContainText('No cycles in this period.');
});

test('changing the period keeps unsaved maintenance edits', async ({ page }) => {
  // PR #558 review: the change re-rendered the whole tab and dropped the notes.
  await openMaintenance(page);
  await page.locator('#wd-maint-notes').fill('cleaned the filter');
  await page.locator('[data-maint-rem="descale"]').fill('40');
  await page.locator('#wd-usage-range').selectOption('30');
  await expect(page.locator('.wd-usage-line')).toContainText('About 4.4 cycles a week');
  await page.locator('#wd-usage-range').selectOption('365');
  await expect(page.locator('.wd-usage-line')).toContainText('About 3.9 cycles a week');
  await expect(page.locator('#wd-maint-notes')).toHaveValue('cleaned the filter');
  await expect(page.locator('[data-maint-rem="descale"]')).toHaveValue('40');
});

test('the period choice holds when the browser refuses storage', async ({ page }) => {
  // PR #558 review: a refused setItem re-read storage and snapped back to 90 days.
  await page.addInitScript(() => {
    Storage.prototype.getItem = () => { throw new Error('denied'); };
    Storage.prototype.setItem = () => { throw new Error('denied'); };
  });
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_maintenance_log': LOG });
  await openMaintenance(page);
  await page.locator('#wd-usage-range').selectOption('30');
  await expect(page.locator('#wd-usage-range')).toHaveValue('30');
  await expect(page.locator('.wd-usage-line')).toContainText('About 4.4 cycles a week (19.1 a month)');
});

test('coming back to Maintenance through the Cycles tab shows current usage', async ({ page }) => {
  // PR #558 review round 12: the main Cycles tab reused the first snapshot, so a
  // device that had since passed seven days of history still said "not enough".
  const early = win(null, null, null, 90);
  await setHandler(page, 'ha_washdata/get_maintenance_log', { ...LOG, usage: { '30': early, '90': early, '365': early, all: early } });
  await openMaintenance(page);
  await expect(page.locator('.wd-usage-line')).toContainText('Not enough history yet', { timeout: 8_000 });
  await setHandler(page, 'ha_washdata/get_maintenance_log', LOG);
  await clickTab(page, 'status');
  await clickTab(page, 'history');
  await expect(page.locator('.wd-usage-line')).toContainText('About 4.1 cycles a week', { timeout: 8_000 });
});

test('a maintenance reply for the previous device does not replace the current one', async ({ page }) => {
  // PR #558 review round 14: with the cache gone, a slow reply for device A landing
  // after a switch to B overwrote B's maintenance data (success and failure alike).
  await openMaintenance(page);
  await expect(page.locator('.wd-usage-line')).toBeVisible({ timeout: 8_000 });
  const shown = await page.evaluate(async () => {
    const el = document.querySelector('ha-washdata-panel') as any;
    const w = window as any;
    const eid = el._devices[el._selIdx].entry_id;
    const results: unknown[] = [];
    for (const fail of [false, true]) {
      let release: (v: unknown) => void = () => {};
      let reject: (e: unknown) => void = () => {};
      w.__ws_handlers['ha_washdata/get_maintenance_log'] = () =>
        new Promise((res, rej) => { release = res; reject = rej; });
      const pending = el._fetchMaintenance(eid);
      const sel = el._selIdx;
      el._selIdx = 99;                       // the user picked another device
      el._maintenance = { marker: 'device B' };
      if (fail) reject(new Error('late failure for A')); else release({ marker: 'device A' });
      await pending;
      results.push(el._maintenance);
      el._selIdx = sel;
    }
    return results;
  });
  expect(shown).toEqual([{ marker: 'device B' }, { marker: 'device B' }]);
});

test('a pace of one cycle a week is singular', async ({ page }) => {
  // PR #558 review round 17: the line had no plural forms.
  // Booted with this log and the loaded-translation path (the helper serves an
  // empty dict by default, so the English fallback would be read instead).
  const msg = {
    usage_rate: 'About {per_week} cycles a week ({per_month} a month)',
    usage_rate_one: 'About {per_week} cycle a week ({per_month} a month)',
    usage_rate_other: 'About {per_week} cycles a week ({per_month} a month)',
  };
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_maintenance_log': { ...LOG, usage: { ...LOG.usage, '90': win(1, 4.3, 7, 90) } } },
    undefined, { translations: { en: { msg } } });
  await openMaintenance(page);
  await expect(page.locator('.wd-usage-line')).toContainText('About 1 cycle a week (4.3 a month)', { timeout: 8_000 });
});
