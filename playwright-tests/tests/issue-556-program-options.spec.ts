/**
 * #556: a cycle's program options, Extra rinse first.
 *
 * Washers, washer-dryers and dishwashers can add an extra rinse to a program. The
 * cycle Review form offers a "Program options" row (separate from the review tags,
 * which say what went wrong); Save Review stores the ticks through
 * ha_washdata/set_cycle_program_options. A flagged cycle shows an "Extra rinse"
 * chip in the History list and in the cycle detail. A device type that offers no
 * options (a dryer) gets no row. The vocabulary and the device types come from
 * get_constants (const.CYCLE_PROGRAM_OPTIONS).
 */

import { test, expect, Page } from '@playwright/test';
import { bootPanel, clickTab } from '../helpers/panel';
import cycles from '../fixtures/mock-data/cycles.json';
import deviceIdle from '../fixtures/mock-data/device-idle.json';
import optionsData from '../fixtures/mock-data/options.json';

const POWER = {
  samples: Array.from({ length: 30 }, (_, i) => [i * 60, i < 2 || i > 27 ? 3 : 900]),
  sample_count: 30, decimated: false, full_duration_s: 1740,
  status: 'completed', artifacts: [], restart_gaps: [], is_reference: false,
  labelable: true, editable: true, trimmable: true,
};

// cyc-002 is on record with Extra rinse; the others have no options.
const FLAGGED = 'cyc-002';
const CYCLES = {
  ...cycles,
  cycles: cycles.cycles.map(c => (c.id === FLAGGED ? { ...c, program_options: ['extra_rinse'] } : c)),
};

function dryer() {
  const dev = deviceIdle.devices[0] as any;
  return {
    'ha_washdata/get_options': { options: { ...optionsData, device_type: 'dryer' }, defaults: {} },
    'ha_washdata/get_devices': { devices: [{ ...dev, options: { ...dev.options, device_type: 'dryer' } }] },
  };
}

async function boot(page: Page, overrides: Record<string, unknown> = {}) {
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/get_device_cycles': CYCLES, ...overrides });
  await page.evaluate(({ flagged, power }) => {
    const w = window as any;
    w.__ws_handlers['ha_washdata/set_ml_review'] = () => ({ success: true });
    w.__ws_handlers['ha_washdata/set_cycle_program_options'] = (msg: any) => ({ success: true, options: msg.options });
    w.__ws_handlers['ha_washdata/get_profile_envelope'] = () => ({ envelope: null });
    w.__ws_handlers['ha_washdata/get_cycle_power_data'] = (msg: any) => ({
      ...power, cycle_id: msg.cycle_id, profile_name: 'Cotton 40°C',
      program_options: msg.cycle_id === flagged ? ['extra_rinse'] : [],
    });
  }, { flagged: FLAGGED, power: POWER });
}

async function openCycle(page: Page, cid: string) {
  await clickTab(page, 'history');
  await page.locator(`tr[data-cid="${cid}"]`).click();
  await expect(page.locator('#wd-cyc-canvas')).toBeVisible({ timeout: 5_000 });
}

async function openReview(page: Page, cid: string) {
  await openCycle(page, cid);
  await page.locator('button[data-maction="cyc-review"]').click();
  await expect(page.locator('#wd-cyc-rev-label')).toBeVisible();
}

const optionCalls = (page: Page) =>
  page.evaluate(() => (window as any).__get_calls('ha_washdata/set_cycle_program_options')) as Promise<any[]>;

async function save(page: Page) {
  await page.locator('button[data-maction="cyc-review-save"]').click();
  await expect(page.locator('button[data-maction="cyc-review-save"]')).toBeEnabled({ timeout: 5_000 });
}

test('the History list shows the chip on a flagged cycle only', async ({ page }) => {
  await boot(page);
  await clickTab(page, 'history');
  await expect(page.locator(`tr[data-cid="${FLAGGED}"] .wd-prog-opt`)).toHaveText('Extra rinse');
  await expect(page.locator('tr[data-cid="cyc-001"] .wd-prog-opt')).toHaveCount(0);
});

test('ticking Extra rinse and saving sends the options and shows the chip', async ({ page }) => {
  await boot(page);
  await openReview(page, 'cyc-001');
  const box = page.locator('.wd-cyc-prog-opt[value="extra_rinse"]');
  await expect(box).not.toBeChecked();
  // The review tags stay their own list.
  await expect(page.locator('.wd-cyc-rev-tag[value="extra_rinse"]')).toHaveCount(0);
  await expect(page.locator('.wd-modal [data-cyc-prog-opts]')).toHaveCount(0);

  await box.check();
  await save(page);
  const calls = await optionCalls(page);
  expect(calls.map(c => [c.cycle_id, c.options])).toEqual([['cyc-001', ['extra_rinse']]]);
  await expect(page.locator('.wd-modal [data-cyc-prog-opts] .wd-prog-opt')).toHaveText('Extra rinse');
  await expect(box).toBeChecked();

  // Saving again with nothing changed writes nothing more.
  await save(page);
  expect((await optionCalls(page)).length).toBe(1);
});

test('unticking clears the options; an untouched review sends none', async ({ page }) => {
  await boot(page);
  await openCycle(page, FLAGGED);
  await expect(page.locator('.wd-modal [data-cyc-prog-opts] .wd-prog-opt')).toHaveText('Extra rinse');
  await page.locator('button[data-maction="cyc-review"]').click();
  const box = page.locator('.wd-cyc-prog-opt[value="extra_rinse"]');
  await expect(box).toBeChecked();
  await page.locator('#wd-cyc-rev-quality').selectOption('good');
  await save(page);
  expect(await optionCalls(page)).toEqual([]);

  await box.uncheck();
  await save(page);
  expect((await optionCalls(page)).map(c => c.options)).toEqual([[]]);
  await expect(page.locator('.wd-modal [data-cyc-prog-opts]')).toHaveCount(0);
});

test('an unsaved tick survives a re-render of the Review form', async ({ page }) => {
  await boot(page);
  await openReview(page, 'cyc-003');
  await page.locator('.wd-cyc-prog-opt[value="extra_rinse"]').check();
  await page.locator('.wd-cyc-overlay').first().check();  // snapshots the form and re-renders
  await expect(page.locator('.wd-cyc-prog-opt[value="extra_rinse"]')).toBeChecked();
  await save(page);
  expect((await optionCalls(page)).map(c => c.options)).toEqual([['extra_rinse']]);
});

// The recorder-history read held until released, so it answers while Review is open.
async function holdContextRead(page: Page) {
  await page.evaluate(() => {
    const w = window as any;
    w.__ctx_release = [];
    w.__ws_handlers['ha_washdata/get_cycle_context'] = () => new Promise(res => {
      w.__ctx_release.push(() => res({ available: false, reason: 'no_history' }));
    });
  });
}

async function answerContextRead(page: Page) {
  await page.evaluate(() => (window as any).__ctx_release.splice(0).forEach((f: () => void) => f()));
  // The reply repaints the dialog in the same step that clears `loading`.
  await page.waitForFunction(() => {
    const m = (document.querySelector('ha-washdata-panel') as any)._modal;
    return !!(m && m.ctx && m.ctx.loading === false);
  });
}

for (const [cid, tick, sent] of [['cyc-003', true, ['extra_rinse']], [FLAGGED, false, []]] as const) {
  test(`a${tick ? ' tick' : 'n untick'} survives a background repaint of Review (PR #558 review)`, async ({ page }) => {
    // Round 39: the recorder-history read answering while Review was open repainted
    // the form from the record (that path takes no snapshot), which undid the
    // change, and Save then sent nothing.
    await boot(page);
    await holdContextRead(page);
    await openReview(page, cid);
    await page.locator('.wd-cyc-prog-opt[value="extra_rinse"]').setChecked(tick);
    await answerContextRead(page);
    const checked = await page.locator('.wd-cyc-prog-opt[value="extra_rinse"]')
      .evaluate(el => (el as HTMLInputElement).checked);
    expect(checked).toBe(tick);
    await save(page);
    expect((await optionCalls(page)).map(c => c.options)).toEqual([sent]);
  });
}

test('a dryer offers no Program options row', async ({ page }) => {
  await boot(page, dryer());
  await openReview(page, 'cyc-001');
  await expect(page.locator('[data-cyc-prog-opt-row]')).toHaveCount(0);
  await expect(page.locator('.wd-cyc-prog-opt')).toHaveCount(0);
  await save(page);
  expect(await optionCalls(page)).toEqual([]);
});
