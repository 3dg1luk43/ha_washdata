/**
 * Playground tab tests — unified workbench.
 *
 * The interactive graph + shared detection/matching settings are ALWAYS present;
 * "Test on history" and "Optimize" live in a bottom "Across your cycles" drawer
 * (sub-tabs, not full-page modes) and drive the same graph in place. Every view
 * runs the real backend WS commands — there is no client-side detection copy.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, assertWsCalled, assertWsNotCalled, setHandler } from '../helpers/panel';
import { DEFAULT_HANDLERS } from '../helpers/ws-handlers';

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  // The playground WS commands (and get_cycle_power_data) have sensible defaults
  // in helpers/ws-handlers.ts, so no per-test overrides are needed.
  await bootPanel(page, {});
});

// ─── Basic rendering ─────────────────────────────────────────────────────────

test('playground tab renders without errors', async ({ page }) => {
  await clickTab(page, 'playground');
  const body = page.locator('.wd-body, .wd-tab-pane').first();
  await expect(body).toBeVisible({ timeout: 8_000 });
});

test('playground tab fetches cycles and profiles', async ({ page }) => {
  await clickTab(page, 'playground');
  await assertWsCalled(page, 'ha_washdata/get_device_cycles');
  await assertWsCalled(page, 'ha_washdata/get_profiles');
});

// ─── Persistent workbench: graph + Run/Cancel + settings ─────────────────────

test('workbench: cycle/profile selectors, Run control, canvas and strip present', async ({ page }) => {
  await clickTab(page, 'playground');
  await expect(page.locator('#wd-pg-cyc-sel')).toBeVisible({ timeout: 8_000 });
  await expect(page.locator('#wd-pg-prof-sel')).toBeVisible();
  await expect(page.locator('button[data-action="pg-run"]')).toBeVisible();
  await expect(page.locator('canvas#wd-pg-canvas')).toBeVisible();
  await expect(page.locator('#wd-pg-strip')).toBeVisible();
  // The removed JS-replay controls must be gone.
  await expect(page.locator('button[data-action="pg-play"]')).toHaveCount(0);
  await expect(page.locator('#wd-pg-dur')).toHaveCount(0);
});

test('workbench: Run calls the faithful backend sim', async ({ page }) => {
  await clickTab(page, 'playground');
  const firstCycleOpt = page.locator('#wd-pg-cyc-sel option[value]:not([value=""])').first();
  await expect(firstCycleOpt).toBeAttached({ timeout: 8_000 });
  await page.locator('button[data-action="pg-run"]').click();
  await assertWsCalled(page, 'ha_washdata/start_playground_cycle_detail');
});

test('workbench: model time-left readout and phase field are present', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  // The strip carries the model-estimated remaining time + live phase (not a
  // static countdown).
  await expect(page.locator('#wd-pg-rem')).toBeAttached({ timeout: 8_000 });
  await expect(page.locator('#wd-pg-phase')).toBeAttached();
});

test('workbench: the phase bar paints the replay\'s live phase runs', async ({ page }) => {
  // It read `phases` off the profile rows, which get_profiles never sends, so it
  // could not draw. It now draws runs of series[].phase (Wash, then Spin).
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  await expect(page.locator('.wd-pg-alerts-card')).toBeVisible({ timeout: 8_000 });
  const canvas = page.locator('canvas#wd-pg-canvas');
  await expect.poll(() => canvas.evaluate((c: HTMLCanvasElement) => {
    const ctx = c.getContext('2d');
    if (!ctx) return 0;
    const band = Math.max(4, Math.round(c.height * 0.03));
    const d = ctx.getImageData(0, c.height - band, c.width, band).data;
    let tinted = 0;
    for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 0 && d[i] - d[i + 1] > 40) tinted++;
    return tinted;
  }), { timeout: 8_000 }).toBeGreaterThan(20);
});

test('workbench: the outcome says whether the cycle would be auto-labelled', async ({ page }) => {
  // The replay now runs the manager's own cycle-end label verdict (audit F7).
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  const card = page.locator('.wd-pg-alerts-card');
  await expect(card).toContainText('Auto-label', { timeout: 8_000 });
  await expect(card).toContainText('Cotton 40°C');
});

test('drawer/history: a row says why it would ask for review', async ({ page }) => {
  await clickTab(page, 'playground');
  const runBtn = page.locator('button[data-action="pg-run-history"]');
  await expect(runBtn).toBeVisible({ timeout: 8_000 });
  await runBtn.click();
  const glyph = page.locator('.wd-pg-label-glyph').first();
  await expect(glyph).toBeAttached({ timeout: 8_000 });
  await expect(glyph).toHaveAttribute('title', /Too close to the runner-up/);
});

test('workbench: outcome + alerts card appears after a sim run', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run"]').click();
  await expect(page.locator('.wd-pg-alerts-card')).toBeVisible({ timeout: 8_000 });
});

test('workbench: detection + matching param inputs and reset present', async ({ page }) => {
  await clickTab(page, 'playground');
  await expect(page.locator('.wd-pg-param-inp[data-pgkey]').first()).toBeVisible({ timeout: 8_000 });
  // The matching group exposes only user-configurable matching options.
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="profile_match_min_duration_ratio"]')).toBeAttached();
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="profile_match_max_duration_ratio"]')).toBeAttached();
  await expect(page.locator('button[data-action="pg-reset-params"]')).toBeVisible();
});

test('workbench: editing a param reveals Save-to-settings and it persists', async ({ page }) => {
  await clickTab(page, 'playground');
  const inp = page.locator('.wd-pg-param-inp[data-pgkey="off_delay"]');
  await expect(inp).toBeVisible({ timeout: 8_000 });
  await inp.fill('222');
  const saveBtn = page.locator('button[data-action="pg-apply-settings"]');
  await expect(saveBtn).toBeVisible({ timeout: 8_000 });
  page.once('dialog', d => d.accept());   // confirm()
  await saveBtn.click();
  await assertWsCalled(page, 'ha_washdata/set_options');
});

test('workbench: a value outside the setting\'s range says what it runs as (#487)', async ({ page }) => {
  await clickTab(page, 'playground');
  const inp = page.locator('.wd-pg-param-inp[data-pgkey="smart_termination_duration_ratio"]');
  await expect(inp).toBeVisible({ timeout: 8_000 });
  await inp.fill('2.0');
  await expect(page.locator('.wd-pg-held')).toHaveText('runs as 1');
  await page.locator('.wd-pg-param-inp[data-pgkey="smart_termination_duration_ratio"]').fill('0.95');
  await expect(page.locator('.wd-pg-held')).toHaveCount(0);
});

test('workbench: the sim and a publish use the value a row says it runs as (#487)', async ({ page }) => {
  await clickTab(page, 'playground');
  const key = 'profile_match_min_duration_ratio';
  const inp = page.locator(`.wd-pg-param-inp[data-pgkey="${key}"]`);
  await expect(inp).toBeVisible({ timeout: 8_000 });
  await inp.fill('5');
  await expect(page.locator('.wd-pg-held')).toHaveText('runs as 1');

  await page.locator('button[data-action="pg-run"]').click();
  const sims = await assertWsCalled(page, 'ha_washdata/start_playground_cycle_detail');
  expect(sims[sims.length - 1].settings_override[key]).toBe(1);

  page.once('dialog', d => d.accept());   // confirm()
  await page.locator(`.wd-pg-pub[data-pgkey="${key}"]`).click();
  const saves = await assertWsCalled(page, 'ha_washdata/set_options');
  expect(saves[saves.length - 1].options[key]).toBe(1);
});

// ─── Settings control panel: live source, presets, per-setting publish ───────

test('control panel: loads the integration\'s live settings on tab entry', async ({ page }) => {
  await clickTab(page, 'playground');
  await expect(page.locator('.wd-pg-ctrl')).toBeVisible({ timeout: 8_000 });
  await assertWsCalled(page, 'ha_washdata/get_playground_settings');
  // Fields pre-fill from the LIVE effective values, not from a schema default.
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="off_delay"]')).toHaveValue('120');
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="min_off_gap"]')).toHaveValue('180');
  await expect(page.locator('.wd-pg-ctrl')).toContainText('Matches live settings');
});

// #581: Min Power 3 W derived a Stop Threshold of 3 x 0.6 = 1.7999999999999998,
// written into the field verbatim; a dragged line showed 1.8 as "2".
test('#581: derived thresholds show at their step precision, and a drag snaps to it', async ({ page }) => {
  const base = DEFAULT_HANDLERS['ha_washdata/get_playground_settings'] as Record<string, any>;
  await setHandler(page, 'ha_washdata/get_playground_settings', {
    ...base,
    effective: { ...base.effective, min_power: 3, stop_threshold_w: 1.7999999999999998, start_threshold_w: 13.530000000000001 },
  });
  await clickTab(page, 'playground');
  const stop = page.locator('.wd-pg-param-inp[data-pgkey="stop_threshold_w"]');
  await expect(stop).toHaveValue('1.8', { timeout: 8_000 });
  await expect(stop).toHaveAttribute('placeholder', '1.8');
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="start_threshold_w"]')).toHaveValue('13.53');
  // A dragged value is stored at the step (stop 0.1 W, start 1 W) and shown as stored.
  const stored = await page.evaluate(() => {
    const el = document.querySelector('ha-washdata-panel') as any;
    el._pgThreshStop = el._pgStepRound('stop_threshold_w', 1.8347);
    el._pgUpdateParamInput('stop_threshold_w', el._pgThreshStop);
    return { stop: el._pgThreshStop, start: el._pgStepRound('start_threshold_w', 13.47) };
  });
  expect(stored).toEqual({ stop: 1.8, start: 13 });
  await expect(stop).toHaveValue('1.8');
});

test('control panel: editing a value marks it changed and reveals its publish button', async ({ page }) => {
  await clickTab(page, 'playground');
  const inp = page.locator('.wd-pg-param-inp[data-pgkey="off_delay"]');
  await expect(inp).toBeVisible({ timeout: 8_000 });
  await inp.fill('222');
  await expect(page.locator('.wd-pg-ctrl')).toContainText('1 changed');
  const pub = page.locator('.wd-pg-pub[data-pgkey="off_delay"]');
  await expect(pub).toBeVisible();
  page.once('dialog', d => d.accept());   // confirm()
  await pub.click();
  await assertWsCalled(page, 'ha_washdata/set_options');
  // Published value becomes the new baseline, so the field is back "at live".
  await expect(page.locator('.wd-pg-ctrl')).toContainText('Matches live settings');
});

test('removed Playground controls stay gone', async ({ page }) => {
  // 0.5.8: matcher knobs, the idle stress toggle and the DTW scorer. (Presets came back.)
  await clickTab(page, 'playground');
  await expect(page.locator('.wd-pg-ctrl')).toBeVisible({ timeout: 8_000 });
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="corr_weight"]')).toHaveCount(0);
  await expect(page.locator('#wd-pg-stress-toggle')).toHaveCount(0);
  await assertWsNotCalled(page, 'ha_washdata/get_dtw_debug');
});

test('control panel: Load live settings discards sandbox edits', async ({ page }) => {
  await clickTab(page, 'playground');
  const inp = page.locator('.wd-pg-param-inp[data-pgkey="off_delay"]');
  await expect(inp).toBeVisible({ timeout: 8_000 });
  await inp.fill('999');
  await expect(page.locator('.wd-pg-ctrl')).toContainText('1 changed');
  page.once('dialog', d => d.accept());   // discard confirmation
  await page.locator('button[data-action="pg-load-live"]').click();
  await expect(inp).toHaveValue('120');
  await expect(page.locator('.wd-pg-ctrl')).toContainText('Matches live settings');
});

test('control panel: save a preset, then load it back', async ({ page }) => {
  await clickTab(page, 'playground');
  const inp = page.locator('.wd-pg-param-inp[data-pgkey="off_delay"]');
  await expect(inp).toBeVisible({ timeout: 8_000 });
  await inp.fill('222');
  const save = page.locator('button[data-action="pg-preset-save"]');
  await expect(save).toBeDisabled();             // no name typed yet
  await page.locator('#wd-pg-preset-name').fill('My preset');
  await expect(save).toBeEnabled();
  await save.click();
  const [call] = await assertWsCalled(page, 'ha_washdata/save_playground_preset');
  // A preset is the whole control panel, not just the edited field.
  expect(call.name).toBe('My preset');
  expect((call.values as Record<string, unknown>).off_delay).toBe(222);
  expect((call.values as Record<string, unknown>).min_off_gap).toBe(180);
  await expect(page.locator('.wd-toast')).toContainText('Preset "My preset" saved');
  // The saved preset is selected; loading it overwrites the sandbox values.
  await expect(page.locator('#wd-pg-preset-sel')).toHaveValue('My preset');
  await inp.fill('120');
  await page.locator('button[data-action="pg-preset-load"]').click();
  await expect(inp).toHaveValue('222');
  await expect(page.locator('.wd-pg-ctrl')).toContainText('1 changed');
});

test('control panel: load a stored preset stages only what differs from live', async ({ page }) => {
  await clickTab(page, 'playground');
  const load = page.locator('button[data-action="pg-preset-load"]');
  await expect(load).toBeDisabled({ timeout: 8_000 });   // nothing selected yet
  await page.locator('#wd-pg-preset-sel').selectOption('Quiet nights');
  await load.click();
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="off_delay"]')).toHaveValue('300');
  await expect(page.locator('.wd-pg-param-inp[data-pgkey="min_off_gap"]')).toHaveValue('240');
  await expect(page.locator('.wd-pg-ctrl')).toContainText('2 changed');
  // Loading is sandbox-only: nothing is written to the device.
  await assertWsNotCalled(page, 'ha_washdata/set_options');
});

test('control panel: delete a preset', async ({ page }) => {
  await clickTab(page, 'playground');
  await expect(page.locator('#wd-pg-preset-sel')).toBeVisible({ timeout: 8_000 });
  await page.locator('#wd-pg-preset-sel').selectOption('Quiet nights');
  page.once('dialog', d => d.accept());   // confirm()
  await page.locator('button[data-action="pg-preset-delete"]').click();
  const [call] = await assertWsCalled(page, 'ha_washdata/delete_playground_preset');
  expect(call.name).toBe('Quiet nights');
  await expect(page.locator('#wd-pg-preset-sel option')).toHaveCount(1);   // just the placeholder
});

test('control panel: a preset name renders as text, never as markup', async ({ page }) => {
  const name = '<img src=x onerror="window.__pg_pwned=1">';
  const base = DEFAULT_HANDLERS['ha_washdata/get_playground_settings'] as Record<string, unknown>;
  await setHandler(page, 'ha_washdata/get_playground_settings', {
    ...base, presets: [{ name, values: { off_delay: 300 }, created_at: null, updated_at: null }],
  });
  await clickTab(page, 'playground');
  const sel = page.locator('#wd-pg-preset-sel');
  await expect(sel).toBeVisible({ timeout: 8_000 });
  await expect(sel.locator('option').nth(1)).toHaveText(name);
  await sel.selectOption({ index: 1 });
  await page.locator('button[data-action="pg-preset-load"]').click();
  await expect(page.locator('.wd-toast')).toContainText(`Preset "${name}" loaded`);
  expect(await page.evaluate(() => (window as any).__pg_pwned)).toBeUndefined();
});

test('control panel: Load suggested stages classic suggestion values', async ({ page }) => {
  await clickTab(page, 'playground');
  // Mock has classic_suggestions: {off_delay: 90, min_off_gap: 240}.
  // off_delay live baseline is 120 → staged value should become 90.
  const btn = page.locator('button[data-action="pg-load-suggested"]');
  await expect(btn).toBeVisible({ timeout: 8_000 });
  await btn.click();
  // off_delay field should now read 90 (staged override differs from live 120).
  const inp = page.locator('input[data-pgkey="off_delay"]');
  await expect(inp).toHaveValue('90');
});

test('control panel: the suggestion button shows the suggestion count in its label', async ({ page }) => {
  // Mock returns 2 classic suggestions - the count must appear in the label.
  await clickTab(page, 'playground');
  const classic = page.locator('button[data-action="pg-load-suggested"]');
  await expect(classic).toBeVisible({ timeout: 8_000 });
  await expect(classic).toContainText('(2)');
  await expect(page.locator('button[data-action="pg-load-calibrated"]')).toHaveCount(0);
});

// ─── "Across your cycles" drawer: History + Optimize sub-tabs ────────────────

test('drawer: History and Optimize sub-tabs are present; History is default', async ({ page }) => {
  await clickTab(page, 'playground');
  const drawer = page.locator('.wd-pg-drawer');
  await expect(drawer).toBeVisible({ timeout: 8_000 });
  const tabs = drawer.locator('.wd-pg-subtabs');
  await expect(tabs.locator('button[data-subtab="history"]')).toHaveClass(/active/);
  await expect(tabs.locator('button[data-subtab="sweep"]')).toBeVisible();
  // The old 3-way mode switch is gone.
  await expect(page.locator('.wd-pg-modeswitch')).toHaveCount(0);
});

test('drawer/history: Run starts a task and shows the result table', async ({ page }) => {
  await clickTab(page, 'playground');
  const runBtn = page.locator('button[data-action="pg-run-history"]');
  await expect(runBtn).toBeVisible({ timeout: 8_000 });
  await runBtn.click();
  // Kicks off a detached, registry-tracked task (not a blocking call), then the
  // completed result loads via the task registry.
  await assertWsCalled(page, 'ha_washdata/start_playground_history');
  await expect(page.locator('table.wd-pg-htable')).toBeVisible({ timeout: 8_000 });
});

test('drawer/history: clicking a row loads that cycle into the graph', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('button[data-action="pg-run-history"]').click();
  const firstRow = page.locator('tr.wd-pg-hrow').first();
  await expect(firstRow).toBeVisible({ timeout: 8_000 });
  await firstRow.click();
  // Drilling a row re-runs the single-cycle sim (drives the graph above) rather
  // than switching to a separate page.
  await assertWsCalled(page, 'ha_washdata/start_playground_cycle_detail');
  await expect(page.locator('.wd-pg-drawer')).toBeVisible();
});

test('drawer/optimize: param + objective selectors and run present', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('.wd-pg-subtabs button[data-subtab="sweep"]').click();
  await expect(page.locator('#wd-pg-sw-param')).toBeVisible({ timeout: 8_000 });
  await expect(page.locator('#wd-pg-sw-obj')).toBeVisible();
  await expect(page.locator('button[data-action="pg-sweep-run2"]')).toBeVisible();
});

test('drawer/optimize: running a 1D sweep starts a sweep task', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('.wd-pg-subtabs button[data-subtab="sweep"]').click();
  await page.locator('#wd-pg-sw-from').fill('60');
  await page.locator('#wd-pg-sw-to').fill('240');
  await page.locator('#wd-pg-sw-steps').fill('3');
  await page.locator('button[data-action="pg-sweep-run2"]').click();
  await assertWsCalled(page, 'ha_washdata/start_playground_sweep');
});

test('drawer/optimize: sweep points are held to the setting range (#487)', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('.wd-pg-subtabs button[data-subtab="sweep"]').click();
  await page.locator('#wd-pg-sw-param').selectOption('profile_match_min_duration_ratio');
  await page.locator('#wd-pg-sw-from').fill('0.5');
  await page.locator('#wd-pg-sw-to').fill('5');
  await page.locator('#wd-pg-sw-steps').fill('4');
  await page.locator('button[data-action="pg-sweep-run2"]').click();
  const calls = await assertWsCalled(page, 'ha_washdata/start_playground_sweep');
  // 0.5, 2, 3.5, 5 -> 0.5 and the 1.0 ceiling, once each.
  expect(calls[calls.length - 1].values).toEqual([0.5, 1]);
});

// A sweep result belongs to the setting it swept: Apply best used whatever the
// dropdown showed by then, so an off_delay result was saved as another setting.
test('drawer/optimize: Apply best saves the setting the sweep ran on', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('.wd-pg-subtabs button[data-subtab="sweep"]').click();
  await page.evaluate(async () => {
    const el = document.querySelector('ha-washdata-panel') as any;
    el._pgSweepParam = 'stop_threshold_w';
    el._pgSweepNew = { param: 'off_delay', objective: 'match_accuracy', points: [], best_value: 240, current_value: 180 };
    window.confirm = () => true;
    await el._pgApplySweepValue(240);
  });
  const calls = await assertWsCalled(page, 'ha_washdata/set_options');
  expect(calls[calls.length - 1].options).toEqual({ off_delay: 240 });
});

// PR #558 review: an Apply that lands after a switch to another appliance wrote its
// value into that appliance's saved baseline, so a later edit there to the same
// value was left out of Save.
test('drawer/optimize: an Apply that lands after a device switch leaves the other device alone', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('.wd-pg-subtabs button[data-subtab="sweep"]').click();
  const after = await page.evaluate(async () => {
    const el = document.querySelector('ha-washdata-panel') as any;
    el._pgSweepNew = { param: 'off_delay', objective: 'match_accuracy', points: [], best_value: 180, current_value: 120 };
    window.confirm = () => true;
    const real = el._ws.bind(el);
    let release: () => void = () => {};
    const held = new Promise<void>((r) => { release = r; });
    el._ws = (msg: any) => (msg.type === 'ha_washdata/set_options' ? held.then(() => real(msg)) : real(msg));
    const run = el._pgApplySweepValue(180);
    // The user switches to the dryer and stages a cascade fix there.
    el._devices = [...el._devices, { ...el._devices[0], entry_id: 'test-entry-002', name: 'Dryer' }];
    el._selIdx = el._devices.length - 1;
    el._opts = { off_delay: 300 };
    el._preCascadeOpts = { off_delay: 300 };
    el._pgParamOverrides = {};
    release();
    await run;
    return { opts: el._opts.off_delay, pre: el._preCascadeOpts.off_delay, sim: el._pgParamOverrides.off_delay ?? null };
  });
  expect(after).toEqual({ opts: 300, pre: 300, sim: null });
});

test('drawer/optimize: a sweep that finishes after the setting changed is not shown under it', async ({ page }) => {
  await clickTab(page, 'playground');
  const kept = await page.evaluate(async () => {
    const el = document.querySelector('ha-washdata-panel') as any;
    const eid = el._devices[el._selIdx].entry_id;
    const real = el._ws.bind(el);
    el._ws = (msg: any) => (msg.type === 'ha_washdata/get_task_result'
      ? Promise.resolve({ result: { param: 'off_delay', objective: 'match_accuracy', points: [{ value: 240, metric: 1 }] } })
      : real(msg));
    el._pgSweepParam = 'stop_threshold_w';   // changed while the off_delay sweep ran
    await el._pgFinishTask({ id: 't1', entry_id: eid, state: 'done' }, false);
    return el._pgSweepNew;
  });
  expect(kept).toBeNull();
});

test('drawer/optimize: a sweep that finishes after the objective changed is not shown under it', async ({ page }) => {
  await clickTab(page, 'playground');
  const kept = await page.evaluate(async () => {
    const el = document.querySelector('ha-washdata-panel') as any;
    const eid = el._devices[el._selIdx].entry_id;
    const real = el._ws.bind(el);
    el._ws = (msg: any) => (msg.type === 'ha_washdata/get_task_result'
      ? Promise.resolve({ result: { param: 'off_delay', objective: 'match_accuracy', points: [{ value: 240, metric: 1 }] } })
      : real(msg));
    el._pgSweepParam = 'off_delay';
    el._pgSweepObjective = 'false_end_rate';   // changed while the sweep ran
    await el._pgFinishTask({ id: 't2', entry_id: eid, state: 'done' }, false);
    return el._pgSweepNew;
  });
  expect(kept).toBeNull();
});

// PLAYGROUND-23: both replay cycles against profiles built partly from those same
// cycles (no leave-one-out), so their results are in-sample and say so.
test('drawer/history: the result says it is in-sample and optimistic', async ({ page }) => {
  await clickTab(page, 'playground');
  await expect(page.locator('.wd-pg-insample')).toHaveCount(0);
  await page.locator('button[data-action="pg-run-history"]').click();
  await expect(page.locator('table.wd-pg-htable')).toBeVisible({ timeout: 8_000 });
  const note = page.locator('.wd-pg-insample');
  await expect(note).toHaveCount(1);
  await expect(note).toContainText('optimistic');
});

test('drawer/optimize: the sweep result says it is in-sample and optimistic', async ({ page }) => {
  await clickTab(page, 'playground');
  await page.locator('.wd-pg-subtabs button[data-subtab="sweep"]').click();
  await expect(page.locator('.wd-pg-insample')).toHaveCount(0);
  await page.locator('#wd-pg-sw-from').fill('60');
  await page.locator('#wd-pg-sw-to').fill('240');
  await page.locator('#wd-pg-sw-steps').fill('3');
  await page.locator('button[data-action="pg-sweep-run2"]').click();
  const note = page.locator('.wd-pg-insample');
  await expect(note).toHaveCount(1, { timeout: 8_000 });
  await expect(note).toContainText('optimistic');
});

// ─── Mobile ──────────────────────────────────────────────────────────────────

test('playground tab renders without overflow on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await clickTab(page, 'playground');
  const overflow = await page.evaluate(() => {
    const el = document.querySelector('ha-washdata-panel');
    if (!el || !el.shadowRoot) return 0;
    const body = el.shadowRoot.querySelector('.wd-body');
    return body ? body.scrollWidth - body.clientWidth : 0;
  });
  expect(overflow).toBeLessThanOrEqual(1);
});

// ─── Tab-open cost ────────────────────────────────────────────────────────────
//
// Opening the tab used to wait out four sequential round-trips, one of which computed
// auto-tuner and ML suggestions server-side (statistics over every clean cycle) purely to
// label two buttons. The fetches now go out together and the suggestions follow in the
// background.

test('opening the tab does not block on suggestion computation', async ({ page }) => {
  await clickTab(page, 'playground');
  const calls = await assertWsCalled(page, 'ha_washdata/get_playground_settings');
  // The first (blocking) call opts out; a background call then asks for them.
  expect(calls[0]).toHaveProperty('include_suggestions', false);
  await expect.poll(async () => {
    const all = await page.evaluate(() => (window as any).__ws_calls
      .filter((c: any) => c.type === 'ha_washdata/get_playground_settings')
      .map((c: any) => c.include_suggestions));
    return all.includes(true);
  }, { timeout: 8_000 }).toBe(true);
});

test('the load-suggested button appears once the counts arrive', async ({ page }) => {
  await clickTab(page, 'playground');
  // The mock answers both calls with the same payload, so the button is present after
  // the background fetch settles - it is gated on a non-zero count, not on the fetch.
  await expect(page.locator('button[data-action="pg-load-suggested"]')).toBeVisible({ timeout: 8_000 });
});

test('workbench: a replay that fails says so (PR #558 review)', async ({ page }) => {
  await clickTab(page, 'playground');
  const firstCycleOpt = page.locator('#wd-pg-cyc-sel option[value]:not([value=""])').first();
  await expect(firstCycleOpt).toBeAttached({ timeout: 8_000 });
  await page.evaluate(() => {
    (window as any).__ws_handlers['ha_washdata/run_playground_cycle_detail'] = () => {
      throw new Error('replay_failed');
    };
  });
  await page.locator('button[data-action="pg-run"]').click();
  await assertWsCalled(page, 'ha_washdata/start_playground_cycle_detail');
  await expect(page.locator('.wd-toast')).toContainText('The replay of this cycle failed', { timeout: 8_000 });
});
