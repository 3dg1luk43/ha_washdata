import { test, expect } from '@playwright/test';
import { assertWsCalled, bootPanel, clickTab, setHandler } from '../helpers/panel';
import { options, OPTION_DEFAULTS } from '../helpers/ws-handlers';

// Register item 720: the #458 / #527 corrections are "Required fix" pills with an
// "Apply fix" button, no mute control, and Dismiss keeps them.
const SUGS = [
  { key: 'stop_threshold_w', suggested: 2.75, current: 1.76, reason: 'standby', correction: true },
  { key: 'start_threshold_w', suggested: 3.44, current: 2.31, reason: 'standby', correction: true },
  { key: 'watchdog_interval', suggested: 45, current: 60, reason: 'cadence', correction: false },
];

async function boot(page: any, handlers: Record<string, unknown>) {
  await page.goto('/');
  await bootPanel(page, handlers, undefined, { settingsLevel: 'advanced' });
}

async function showSuggested(page: any) {
  await clickTab(page, 'settings');
  await page.locator('button[data-sec="detection"]').first().click();
}

test('a safety fix is badged, has Apply fix and no mute control', async ({ page }) => {
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
  });
  await showSuggested(page);
  const stop = page.locator('.wd-field[data-field="stop_threshold_w"]').first();
  await expect(stop.locator('.wd-sug-chip-fix')).toContainText('Required fix', { timeout: 8_000 });
  await expect(stop.locator('[data-action="sug-apply-fix"]')).toBeVisible();
  await expect(stop.locator('[data-suglock]')).toHaveCount(0);
  await expect(stop.locator('[data-sugkey]')).toHaveCount(0);
  // An ordinary suggestion keeps Use and its mute control.
  const wd = page.locator('.wd-field[data-field="watchdog_interval"]').first();
  if (await wd.count()) {
    await expect(wd.locator('[data-sugkey="watchdog_interval"]')).toBeVisible();
    await expect(wd.locator('[data-suglock="watchdog_interval"]')).toBeVisible();
  }
});

test('Apply fix previews and writes Stop and Start together, nothing else', async ({ page }) => {
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await expect(page.locator('.wd-confirm-list li')).toHaveCount(2, { timeout: 5_000 });
  await page.locator('[data-maction="ok"]').click();
  const [call] = await assertWsCalled(page, 'ha_washdata/apply_suggestions');
  expect(call.keys).toEqual(['stop_threshold_w', 'start_threshold_w']);
  expect(call.values).toEqual({ stop_threshold_w: 2.75, start_threshold_w: 3.44 });
});

test('Dismiss leaves the safety fix', async ({ page }) => {
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/clear_suggestions': { success: true },
  });
  await clickTab(page, 'settings');
  await page.locator('.wd-sug-banner [data-action="sug-dismiss"]').first().click();
  await expect(page.locator('.wd-toast')).toContainText('Suggestions dismissed', { timeout: 5_000 });
  await page.locator('button[data-sec="detection"]').first().click();
  await expect(page.locator('.wd-sug-chip-fix').first()).toBeVisible({ timeout: 5_000 });
});

test('Apply fix replaces an unsaved edit of a key it wrote', async ({ page }) => {
  // PR #558 review round 8: a pending 0.5 W Stop edit survived Apply fix, showed
  // over the applied 2.75 W and the next Save wrote it back.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('0.5');
  // Switching section stores the edit as pending.
  await page.locator('button[data-sec]:not([data-sec="detection"])').first().click();
  await page.locator('button[data-sec="detection"]').first().click();
  await expect(stopIn).toHaveValue('0.5');
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await expect(stopIn).toHaveValue('2.75', { timeout: 5_000 });
});

test('Apply fix keeps an off-screen cascade edit it did not write', async ({ page }) => {
  // PR #558 review round 9: the refresh after Apply fix cleared every staged
  // cascade value, so the next Save lost one it never wrote.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._cascadePending = { watchdog_interval: 11 };
    el._opts = { ...el._opts, watchdog_interval: 11 };
  });
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  const st = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return { pending: el._cascadePending, wd: el._opts.watchdog_interval, stop: el._opts.stop_threshold_w };
  });
  expect(st).toEqual({ pending: { watchdog_interval: 11 }, wd: 11, stop: 2.75 });
});

test('a user edit of a key replaces its staged cascade value', async ({ page }) => {
  // PR #558 review round 11: Save merges the cascade map last, so an older cascade
  // value of a key the user edited since was the one submitted.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._cascadePending = { stop_threshold_w: 3, watchdog_interval: 11 };
  });
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('0.7');
  let pending = await page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._cascadePending);
  expect(pending.stop_threshold_w).toBeUndefined();
  expect(pending.watchdog_interval).toBe(11);
  // And Apply keeps no cascade value for a key with a newer pending edit.
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._cascadePending = { watchdog_interval: 11 };
    el._pendingSettings = { ...el._pendingSettings, watchdog_interval: 10 };
  });
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  pending = await page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._cascadePending);
  expect(pending).toEqual({});
});

test('Apply fix leaves the settings alone when another device is selected meanwhile', async ({ page }) => {
  // PR #558 review round 9: the refresh after the get_options await wrote this
  // device's saved options over the device selected in between.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  // A value only the refresh carries: it must not land on the device selected since.
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 7.77, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    const orig = el._ws.bind(el);
    el._ws = async (msg: any) => {
      const r = await orig(msg);
      // The user picks another device while get_options is in flight.
      if (msg.type === 'ha_washdata/get_options') el._selIdx = 99;
      return r;
    };
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await page.waitForTimeout(300);
  const after = await page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._opts.stop_threshold_w);
  // The applied 2.75 went into the baseline while this device was selected (PR
  // #558 review round 25); the refresh's 7.77 never did.
  expect(after).toBe(2.75);
});

test('an edit made while Apply fix is in flight survives it', async ({ page }) => {
  // PR #558 review round 12: the cleanup after Apply dropped every pending edit of
  // an applied key, including one typed after the request went out.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const w = window as any;
    w.__applyQ = [];
    w.__ws_handlers['ha_washdata/apply_suggestions'] = () => new Promise(r => w.__applyQ.push(r));
  });
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect.poll(() => page.evaluate(() => (window as any).__applyQ.length)).toBe(1);
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('3');
  await page.locator('button[data-sec]:not([data-sec="detection"])').first().click();
  await page.locator('button[data-sec="detection"]').first().click();
  await page.evaluate(() => (window as any).__applyQ.forEach((r: any) =>
    r({ success: true, applied: ['stop_threshold_w', 'start_threshold_w'] })));
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await page.waitForTimeout(300);
  await expect(stopIn).toHaveValue('3');
});

test('an edit on the device selected while Apply fix runs survives its toast', async ({ page }) => {
  // PR #558 review round 19: the form snapshot before the toast's repaint ran only
  // for the device Apply was for, so an edit on the one shown meanwhile was lost.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const w = window as any;
    w.__applyQ = [];
    w.__ws_handlers['ha_washdata/apply_suggestions'] = () => new Promise(r => w.__applyQ.push(r));
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect.poll(() => page.evaluate(() => (window as any).__applyQ.length)).toBe(1);
  // Another device is shown now; its form is the one on screen.
  await page.evaluate(() => { (document.querySelector('ha-washdata-panel') as any)._selIdx = 99; });
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('3');
  await page.evaluate(() => (window as any).__applyQ.forEach((r: any) =>
    r({ success: true, applied: ['stop_threshold_w', 'start_threshold_w'] })));
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await page.waitForTimeout(300);
  const pending = await page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._pendingSettings);
  expect(pending.stop_threshold_w).toBe(3);
});

test('an edit typed while Apply fix is in flight survives a later section switch', async ({ page }) => {
  // PR #558 review round 13: an edit only in the form (not yet stored as pending
  // by a section switch) lost its dirty mark when Apply returned.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const w = window as any;
    w.__applyQ = [];
    w.__ws_handlers['ha_washdata/apply_suggestions'] = () => new Promise(r => w.__applyQ.push(r));
  });
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect.poll(() => page.evaluate(() => (window as any).__applyQ.length)).toBe(1);
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('3');
  await page.evaluate(() => (window as any).__applyQ.forEach((r: any) =>
    r({ success: true, applied: ['stop_threshold_w', 'start_threshold_w'] })));
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await page.waitForTimeout(300);
  await page.locator('button[data-sec]:not([data-sec="detection"])').first().click();
  await page.locator('button[data-sec="detection"]').first().click();
  await expect(stopIn).toHaveValue('3');
});

test('an edit changed and changed back while Apply fix is in flight is kept', async ({ page }) => {
  // PR #558 review round 14: the cleanup compared pending values, so 0.5 -> 0.6 ->
  // 0.5 typed during the request looked untouched and the applied value replaced it.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
  });
  await showSuggested(page);
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('0.5');
  await page.locator('button[data-sec]:not([data-sec="detection"])').first().click();
  await page.locator('button[data-sec="detection"]').first().click();
  await page.evaluate(() => {
    const w = window as any;
    w.__applyQ = [];
    w.__ws_handlers['ha_washdata/apply_suggestions'] = () => new Promise(r => w.__applyQ.push(r));
  });
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect.poll(() => page.evaluate(() => (window as any).__applyQ.length)).toBe(1);
  await stopIn.fill('0.6');
  await stopIn.fill('0.5');
  await page.evaluate(() => (window as any).__applyQ.forEach((r: any) =>
    r({ success: true, applied: ['stop_threshold_w', 'start_threshold_w'] })));
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await page.waitForTimeout(300);
  await page.locator('button[data-sec]:not([data-sec="detection"])').first().click();
  await page.locator('button[data-sec="detection"]').first().click();
  await expect(stopIn).toHaveValue('0.5');
});

test('an edit typed while Apply fix reloads the settings is kept', async ({ page }) => {
  // PR #558 review round 16: the form was read into pending before the settings
  // were fetched again, so an edit typed during that fetch was repainted away.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const w = window as any;
    w.__optsQ = [];
    w.__ws_handlers['ha_washdata/apply_suggestions'] = () => ({
      success: true, applied: ['stop_threshold_w', 'start_threshold_w'],
    });
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.evaluate((opts) => {
    const w = window as any;
    w.__ws_handlers['ha_washdata/get_options'] = () => new Promise(r => w.__optsQ.push(() => r(opts)));
  }, { options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 }, defaults: OPTION_DEFAULTS });
  await page.locator('[data-maction="ok"]').click();
  await expect.poll(() => page.evaluate(() => (window as any).__optsQ.length)).toBe(1);
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('0.8');
  await page.locator('#wd-settings-form input[data-opt="start_threshold_w"]').first().focus();
  await page.evaluate(() => (window as any).__optsQ.forEach((r: any) => r()));
  await page.waitForTimeout(300);
  await expect(stopIn).toHaveValue('0.8');
  await page.locator('button[data-sec]:not([data-sec="detection"])').first().click();
  await page.locator('button[data-sec="detection"]').first().click();
  await expect(stopIn).toHaveValue('0.8');
});

test('a value typed before Apply fix does not undo the fix', async ({ page }) => {
  // PR #558 review round 17: Stop typed and Apply fix pressed in the same section.
  // The preview repaint dropped the typed value but left Stop dirty, so the form
  // was read into pending after the response and the saved Stop shadowed the fix.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44 },
    defaults: OPTION_DEFAULTS,
  });
  const stopIn = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await stopIn.fill('0.6');
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await page.waitForTimeout(300);
  await expect(stopIn).toHaveValue('2.75');
  const pending = await page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._pendingSettings || {});
  expect('stop_threshold_w' in pending).toBe(false);
});

test('saving an ordinary suggestion keeps the safety fix', async ({ page }) => {
  // PR #558 review round 20: Save cleared every suggestion on the panel while the
  // backend kept the correction, so its Apply fix vanished until a refresh.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/set_options': { success: true },
    'ha_washdata/clear_suggestions': { success: true },
  });
  await showSuggested(page);
  await expect(page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first())
    .toBeVisible({ timeout: 8_000 });
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._pendingSettings.watchdog_interval = 45;
    el._markOptEdited('watchdog_interval');
    el._stagedSuggestions = true;
    el._suggestions = el._suggestions.filter((s: any) => s.key !== 'watchdog_interval');
  });
  await page.locator('#wd-settings-save').first().click();
  await expect(page.locator('.wd-toast')).toContainText('Settings saved', { timeout: 5_000 });
  const keys = await page.evaluate(() =>
    (document.querySelector('ha-washdata-panel') as any)._suggestions.map((s: any) => s.key));
  expect(keys).toEqual(['stop_threshold_w', 'start_threshold_w']);
});

test('a conflict fix replaces an older cascade value for its key', async ({ page }) => {
  // PR #558 review round 21: an off-screen cascade value kept after Apply outranked
  // the value the user then picked with the conflict button, so Save sent the
  // older one. The button's value is the newer edit; other cascade keys stay.
  await boot(page, { 'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] } });
  await showSuggested(page);
  await expect(page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first()).toBeVisible();
  const pending = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._cascadePending = { stop_threshold_w: 3, zz_other: 11 };
    const form = el.shadowRoot.getElementById('wd-settings-form');
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'wd-conflict-fix';
    btn.dataset.ckey = 'stop_threshold_w';
    btn.dataset.cval = '2';
    form.appendChild(btn);
    btn.click();
    return el._cascadePending;
  });
  expect(pending.stop_threshold_w).toBeUndefined();
  expect(pending.zz_other).toBe(11);
});

test('an edit that drops a cascade value puts back the saved one', async ({ page }) => {
  // PR #558 review round 22: removing a kept cascade value left it in the saved
  // baseline, so after "No changes to save" the field showed the cascade value as
  // saved while the backend still held the old one. Other cascade keys stay.
  await boot(page, { 'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] } });
  await showSuggested(page);
  const input = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await expect(input).toBeVisible();
  const got = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    const saved = el._opts.stop_threshold_w;
    el._preCascadeOpts = JSON.parse(JSON.stringify(el._opts));
    el._opts = { ...el._opts, stop_threshold_w: 9, zz_other: 11 };
    el._cascadePending = { stop_threshold_w: 9, zz_other: 11 };
    const inp = el.shadowRoot.querySelector('#wd-settings-form input[data-opt="stop_threshold_w"]');
    inp.value = String(saved);
    inp.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
    return { saved, now: el._opts.stop_threshold_w, other: el._opts.zz_other, pending: el._cascadePending };
  });
  expect(got.now).toBe(got.saved);
  expect(got.other).toBe(11);
  expect(got.pending).toEqual({ zz_other: 11 });
});

test('Discard drops a staged cascade edit and puts back the saved baseline', async ({ page }) => {
  // PR #558 review round 26: Discard cleared the pending edits but kept an
  // off-screen cascade value, which a later Save from another section wrote.
  await boot(page, { 'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] } });
  await showSuggested(page);
  const input = page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first();
  await expect(input).toBeVisible();
  const got = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._preCascadeOpts = JSON.parse(JSON.stringify(el._opts));
    el._opts = { ...el._opts, zz_other: 30 };
    el._cascadePending = { zz_other: 30 };
    const inp = el.shadowRoot.querySelector('#wd-settings-form input[data-opt="stop_threshold_w"]');
    inp.value = '12';
    inp.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
    let went = false;
    el._guardUnsaved(() => { went = true; });
    el._modal.onOk();
    return { went, pending: el._cascadePending, pre: el._preCascadeOpts, other: el._opts.zz_other };
  });
  expect(got.went).toBe(true);
  expect(got.pending).toEqual({});
  expect(got.pre).toBeNull();
  expect(got.other).toBeUndefined();
});

test('A staged cascade edit alone counts as unsaved work', async ({ page }) => {
  // PR #558 review round 27: with Stop and Start back at their saved values only
  // the off-screen cascade value was left; leaving Settings asked nothing and a
  // later Save from another section wrote it.
  await boot(page, { 'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] } });
  await showSuggested(page);
  await expect(page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first()).toBeVisible();
  const got = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._preCascadeOpts = JSON.parse(JSON.stringify(el._opts));
    el._opts = { ...el._opts, zz_other: 30 };
    el._cascadePending = { zz_other: 30 };
    const count = el._unsavedSettingsCount();
    let went = false;
    el._guardUnsaved(() => { went = true; });
    const asked = !!el._modal && el._modal.type === 'confirm';
    const kept = { ...el._cascadePending };
    return { count, went, asked, kept };
  });
  expect(got.count).toBe(1);
  expect(got.went).toBe(false);
  expect(got.asked).toBe(true);
  expect(got.kept).toEqual({ zz_other: 30 });
});

test('Apply fix moves the saved baseline even when the settings fetch fails', async ({ page }) => {
  // PR #558 review round 25: Apply fix saved Stop 2.75 but the get_options after
  // it failed, so the baseline kept the old Stop; typing that old value and
  // pressing Save reported "No changes to save" while 2.75 stayed saved.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    (window as any).__ws_errors['ha_washdata/get_options'] = { code: 'unknown_error', message: 'boom' };
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Apply failed', { timeout: 5_000 });
  const saved = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return { stop: el._opts.stop_threshold_w, start: el._opts.start_threshold_w };
  });
  expect(saved).toEqual({ stop: 2.75, start: 3.44 });
});

test('a cascade value staged while Apply refreshes the settings survives it', async ({ page }) => {
  // PR #558 review round 29: Apply wrote anti_wrinkle_max_power; a conflict fix made
  // while get_options was pending staged a newer value for it off screen, and the
  // refresh dropped it because Apply had written the key.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': {
      success: true, applied: ['stop_threshold_w', 'start_threshold_w', 'anti_wrinkle_max_power'],
    },
  });
  await showSuggested(page);
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, stop_threshold_w: 2.75, start_threshold_w: 3.44, anti_wrinkle_max_power: 30 },
    defaults: OPTION_DEFAULTS,
  });
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    // Before Apply: a value for a key Apply then writes, which the refresh drops.
    const stage = (k: string, v: number) => {
      if (typeof el._stageCascade === 'function') { el._stageCascade(k, v); return; }
      el._opts = { ...el._opts, [k]: v };
      (el._cascadePending ??= {})[k] = v;
    };
    stage('stop_threshold_w', 5);
    const orig = el._ws.bind(el);
    let staged = false;
    el._ws = async (msg: any) => {
      if (msg && msg.type === 'ha_washdata/get_options' && !staged) {
        staged = true;
        stage('anti_wrinkle_max_power', 100);  // a conflict fix while the fetch runs
      }
      return orig(msg);
    };
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Suggestions applied', { timeout: 5_000 });
  await expect.poll(async () => page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return { pending: el._cascadePending, aw: el._opts.anti_wrinkle_max_power, stop: el._opts.stop_threshold_w };
  }), { timeout: 5_000 }).toEqual({ pending: { anti_wrinkle_max_power: 100 }, aw: 100, stop: 2.75 });
});

test('Apply fix moves the cascade baseline when the settings refresh fails', async ({ page }) => {
  // PR #558 review round 31: with an off-screen cascade staged, Apply updated only
  // _opts; the baseline Save compares with kept the old Stop, so an edit back to
  // that value was never sent, and Discard restored the stale baseline.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._preCascadeOpts = JSON.parse(JSON.stringify(el._opts));
    el._cascadePending = { watchdog_interval: 11 };
    el._opts = { ...el._opts, watchdog_interval: 11 };
    (window as any).__ws_handlers['ha_washdata/get_options'] = () => Promise.reject(new Error('offline'));
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast').first()).toBeVisible({ timeout: 5_000 });
  await page.waitForTimeout(300);
  const st = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return {
      base: { stop: el._preCascadeOpts && el._preCascadeOpts.stop_threshold_w,
              start: el._preCascadeOpts && el._preCascadeOpts.start_threshold_w,
              wd: el._preCascadeOpts && el._preCascadeOpts.watchdog_interval },
      pending: el._cascadePending,
    };
  });
  expect(st.base).toEqual({ stop: 2.75, start: 3.44, wd: options.watchdog_interval });
  expect(st.pending).toEqual({ watchdog_interval: 11 });
});

test('a cascade staged while Apply ran shows its value when the settings refresh fails', async ({ page }) => {
  // PR #558 review round 32: Apply wrote Stop 2.75 into the shown values while a
  // cascade staged during Apply kept 5 for Save; with the refresh failed, the form
  // showed 2.75 and the next Save wrote 5.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: SUGS, locked_suggestions: [] },
    'ha_washdata/apply_suggestions': { success: true, applied: ['stop_threshold_w', 'start_threshold_w'] },
  });
  await showSuggested(page);
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    const orig = el._ws.bind(el);
    el._ws = async (msg: any) => {
      if (msg && msg.type === 'ha_washdata/apply_suggestions') {
        if (typeof el._stageCascade === 'function') el._stageCascade('stop_threshold_w', 5);
        else throw new Error('no _stageCascade');
      }
      if (msg && msg.type === 'ha_washdata/get_options') throw new Error('offline');
      return orig(msg);
    };
  });
  await page.locator('.wd-field[data-field="stop_threshold_w"] [data-action="sug-apply-fix"]').first().click();
  await page.locator('[data-maction="ok"]').click();
  await expect(page.locator('.wd-toast').first()).toBeVisible({ timeout: 5_000 });
  await page.waitForTimeout(300);
  const st = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return {
      shown: el._opts.stop_threshold_w,
      pending: el._cascadePending,
      base: el._preCascadeOpts && el._preCascadeOpts.stop_threshold_w,
    };
  });
  expect(st).toEqual({ shown: 5, pending: { stop_threshold_w: 5 }, base: 2.75 });
});

test('a Save held back by a conflict moves the cascade baseline to what it wrote', async ({ page }) => {
  // PR #558 review round 33: with a cascade still staged, the partial Save wrote
  // Off Delay but the next Save diffed against the old baseline, so an edit back
  // to the earlier value was dropped from the payload.
  await boot(page, {});
  const st = await page.evaluate(async () => {
    const el: any = document.querySelector('ha-washdata-panel');
    const orig = el._opts.off_delay;
    el._preCascadeOpts = JSON.parse(JSON.stringify(el._opts));
    el._cascadePending = { start_threshold_w: 7 };
    el._opts = { ...el._opts, start_threshold_w: 7 };
    el._pendingSettings = { off_delay: orig + 60 };
    el._liveValidateSettings = () => ({ start_threshold_w: 'conflict' });
    await el._saveSettings();
    return {
      back: el._changedOptions({ off_delay: orig }),
      pending: el._cascadePending,
      base: el._preCascadeOpts && el._preCascadeOpts.off_delay,
      orig,
    };
  });
  expect(st.back).toEqual({ off_delay: st.orig });
  expect(st.pending).toEqual({ start_threshold_w: 7 });
  expect(st.base).toBe(st.orig + 60);
  const [call] = await assertWsCalled(page, 'ha_washdata/set_options');
  expect(call.options).toEqual({ off_delay: st.orig + 60 });
});

test('a cascade staged again while a held-back Save runs is kept (PR #558 review)', async ({ page }) => {
  // Round 38: the partial Save cleared every cascade key it sent, also one a
  // cascade staged again during the request: the newer value was lost.
  await boot(page, {});
  const st = await page.evaluate(async () => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._stageCascade('zz_other', 11);
    el._stageCascade('start_threshold_w', 7);
    el._liveValidateSettings = () => ({ start_threshold_w: 'conflict' });
    const ws = el._ws.bind(el);
    el._ws = async (msg: any) => {
      if (msg && msg.type === 'ha_washdata/set_options') el._stageCascade('zz_other', 12);
      return ws(msg);
    };
    await el._saveSettings();
    return {
      pending: el._cascadePending,
      shown: el._opts.zz_other,
      base: el._preCascadeOpts && el._preCascadeOpts.zz_other,
    };
  });
  expect(st).toEqual({ pending: { zz_other: 12, start_threshold_w: 7 }, shown: 12, base: 11 });
  const [call] = await assertWsCalled(page, 'ha_washdata/set_options');
  expect(call.options).toEqual({ zz_other: 11 });
});

test('a per-setting Revert keeps a staged cascade over the new saved values (PR #558 review)', async ({ page }) => {
  // The Revert refresh replaced _opts and left _preCascadeOpts at the old saved
  // values: the staged cascade value dropped out of view and a later Save compared
  // with a baseline the store no longer held.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] },
    'ha_washdata/get_settings_changelog': {
      changelog: [{ key: 'off_delay', old: 240, new: 180, timestamp: '2026-11-28T10:00:00+00:00' }],
      sources: {},
    },
  });
  await showSuggested(page);
  await page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._stageCascade('zz_other', 11));
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, off_delay: 240 }, defaults: OPTION_DEFAULTS,
  });
  await page.locator('[data-action="toggle-settings-history"]').click();
  await page.locator('[data-action="settings-revert-key"]').first().click();
  await expect(page.locator('.wd-toast')).toContainText('reverted', { timeout: 5_000 });
  const st = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return {
      base: el._preCascadeOpts && el._preCascadeOpts.off_delay,
      now: el._opts.off_delay, other: el._opts.zz_other, pending: el._cascadePending,
    };
  });
  expect(st).toEqual({ base: 240, now: 240, other: 11, pending: { zz_other: 11 } });
});

test('a Revert answered after a device switch leaves the new device\'s settings (PR #558 review)', async ({ page }) => {
  // Round 42: a Revert on A that returned after switching to B and staging a
  // cascade there replaced B's saved baseline (and options) with A's.
  await boot(page, {
    'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] },
    'ha_washdata/get_settings_changelog': {
      changelog: [{ key: 'off_delay', old: 240, new: 180, timestamp: '2026-11-28T10:00:00+00:00' }],
      sources: {},
    },
  });
  await showSuggested(page);
  await setHandler(page, 'ha_washdata/get_options', {
    options: { ...options, off_delay: 240 }, defaults: OPTION_DEFAULTS,
  });
  // Hold A's refresh until the user is on B.
  await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    const ws = el._ws.bind(el);
    const gate = new Promise<void>((r) => { (window as any).__release = r; });
    el._ws = async (msg: any) => {
      if (msg && msg.type === 'ha_washdata/get_options') await gate;
      return ws(msg);
    };
  });
  await page.locator('[data-action="toggle-settings-history"]').click();
  await page.locator('[data-action="settings-revert-key"]').first().click();
  await assertWsCalled(page, 'ha_washdata/set_options');
  const before = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._devices = [...el._devices, { ...el._devices[el._selIdx], entry_id: 'entry_b', title: 'B' }];
    el._selIdx = el._devices.length - 1;
    el._opts = { ...el._opts, off_delay: 999 };
    el._cascadePending = {};
    el._preCascadeOpts = null;
    el._settingsChangelog = [];
    el._stageCascade('zz_other', 11);
    (window as any).__release();
    return { base: el._preCascadeOpts.off_delay };
  });
  expect(before.base).toBe(999);
  await expect(page.locator('.wd-toast')).toContainText('reverted', { timeout: 5_000 });
  const st = await page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return {
      base: el._preCascadeOpts && el._preCascadeOpts.off_delay,
      now: el._opts.off_delay, pending: el._cascadePending, log: el._settingsChangelog.length,
    };
  });
  expect(st).toEqual({ base: 999, now: 999, pending: { zz_other: 11 }, log: 0 });
});

test('a popup saving the appliance identity moves the staged cascade baseline', async ({ page }) => {
  // PR #558 review round 37: with a cascade kept after Apply, the store popup's
  // brand/model save updated _opts but not _preCascadeOpts, so typing the old
  // brand back was read as no change and never saved. The cascade stays staged.
  await boot(page, { 'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] } });
  await showSuggested(page);
  await expect(page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first()).toBeVisible();
  const got = await page.evaluate(async () => {
    const el: any = document.querySelector('ha-washdata-panel');
    el._opts = { ...el._opts, store_brand: 'Bosch', store_model: 'WAT1' };
    el._preCascadeOpts = JSON.parse(JSON.stringify(el._opts));
    el._opts = { ...el._opts, zz_other: 11 };
    el._cascadePending = { zz_other: 11 };
    const ok = await el._saveStoreOptions({ store_brand: 'Miele', store_model: 'W1' }, { silent: true });
    return { ok, pre: el._preCascadeOpts, pending: el._cascadePending, opts: el._opts };
  });
  expect(got.ok).toBe(true);
  expect(got.pre.store_brand).toBe('Miele');
  expect(got.pre.store_model).toBe('W1');
  expect(got.pre.zz_other).toBeUndefined();
  expect(got.pending).toEqual({ zz_other: 11 });
  expect(got.opts.zz_other).toBe(11);
});

test('an edit that drops the last cascade value releases the baseline (PR #558 review)', async ({ page }) => {
  // Round 39: the edit removed the last staged value but kept _preCascadeOpts; a
  // Playground publish then moved _opts only, so Settings read an edit back to
  // the earlier value as no change and dropped it from the Save.
  await boot(page, { 'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] } });
  await showSuggested(page);
  await expect(page.locator('#wd-settings-form input[data-opt="stop_threshold_w"]').first()).toBeVisible();
  const got = await page.evaluate(async () => {
    const el: any = document.querySelector('ha-washdata-panel');
    const saved = el._opts.stop_threshold_w;
    const off = el._opts.off_delay;
    el._stageCascade('stop_threshold_w', saved + 6);
    const inp = el.shadowRoot.querySelector('#wd-settings-form input[data-opt="stop_threshold_w"]');
    inp.value = String(saved);
    inp.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
    const after = { pre: el._preCascadeOpts, pending: { ...el._cascadePending } };
    window.confirm = () => true;
    el._pgParamOverrides = { ...(el._pgParamOverrides || {}), off_delay: off + 60 };
    await el._pgPublishOne('off_delay');
    return { ...after, off, published: el._opts.off_delay, back: el._changedOptions({ off_delay: off }) };
  });
  expect(got.pre).toBeNull();
  expect(got.pending).toEqual({});
  expect(got.published).toBe(got.off + 60);
  expect(got.back).toEqual({ off_delay: got.off });
});

test('a Playground publish moves a staged cascade baseline (PR #558 review)', async ({ page }) => {
  // Round 39, the same with a cascade still staged: the publish wrote _opts only,
  // so an edit back to the earlier value compared equal to the stale baseline.
  await boot(page, { 'ha_washdata/get_suggestions': { suggestions: [], locked_suggestions: [] } });
  const got = await page.evaluate(async () => {
    const el: any = document.querySelector('ha-washdata-panel');
    const off = el._opts.off_delay;
    el._stageCascade('zz_other', 11);
    window.confirm = () => true;
    el._pgParamOverrides = { ...(el._pgParamOverrides || {}), off_delay: off + 60 };
    await el._pgPublishOne('off_delay');
    return {
      off, base: el._preCascadeOpts && el._preCascadeOpts.off_delay,
      pending: el._cascadePending, back: el._changedOptions({ off_delay: off }),
    };
  });
  expect(got.base).toBe(got.off + 60);
  expect(got.pending).toEqual({ zz_other: 11 });
  expect(got.back).toEqual({ off_delay: got.off });
});
