import { test, expect } from '@playwright/test';

// #544: the Detail layout is the full card. Besides its status, program, time and
// progress it can show the elapsed time, when it should be done, the last cycle
// while idle, the cycle count and its pace, and a maintenance section (due tasks or
// every task, at the top or the bottom) with a two-tap Mark done that calls
// ha_washdata.mark_maintenance_done.
test.use({ timezoneId: 'UTC', locale: 'en-US' });

const SALT = { id: 'salt', name: 'Refill salt', cycles_since: 32, cycles_interval: 30, days_since: 20, days_interval: 0 };
const FILTER = { id: 'filter_clean', name: 'Clean the filter', cycles_since: 12, cycles_interval: 50, days_since: null, days_interval: 0 };
const ALL = [{ ...SALT, due: true }, { ...FILTER, due: false }];
const NOW = new Date('2026-12-02T12:00:00Z');

function device(state: string, due: any[], all: any[], opts: { sensor?: boolean; remaining?: [string, string] } = {}): Record<string, unknown> {
  const [rem, unit] = opts.remaining || ['45', 'min'];
  const states: Record<string, unknown> = {
    'sensor.dw_state': { state, attributes: {} },
    'sensor.dw_time_remaining': { state: rem, attributes: { unit_of_measurement: unit }, last_changed: NOW.toISOString() },
    'sensor.dw_elapsed_time': { state: '4320', attributes: { unit_of_measurement: 's' } },
    'sensor.dw_cycle_progress': { state: '60', attributes: {} },
    'sensor.dw_current_power': { state: '420', attributes: { unit_of_measurement: 'W' } },
    'sensor.dw_last_cycle_duration': { state: '92', attributes: { unit_of_measurement: 'min', program: 'Eco', ended_at: new Date(NOW.getTime() - 2 * 3600 * 1000).toISOString() } },
    'sensor.dw_last_cycle_energy': { state: '0.84', attributes: { unit_of_measurement: 'kWh' } },
    'sensor.dw_cycle_count': { state: '212', attributes: { cycles_per_week_90d: 4.1 } },
  };
  const entities: Record<string, unknown> = {
    'sensor.dw_state': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'washer_state' },
    'sensor.dw_time_remaining': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'time_remaining' },
    'sensor.dw_elapsed_time': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'elapsed_time' },
    'sensor.dw_cycle_progress': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'cycle_progress' },
    'sensor.dw_current_power': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'current_power' },
    'sensor.dw_last_cycle_duration': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'last_cycle_duration' },
    'sensor.dw_last_cycle_energy': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'last_cycle_energy' },
    'sensor.dw_cycle_count': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'cycle_count' },
  };
  if (opts.sensor !== false) {
    states['binary_sensor.dw_maintenance_due'] = {
      state: due.length ? 'on' : 'off',
      attributes: { due_tasks: due, due_task_ids: due.map((t) => t.id), tasks: all },
    };
    entities['binary_sensor.dw_maintenance_due'] = { device_id: 'd1', platform: 'ha_washdata', translation_key: 'maintenance_due' };
  }
  return { states, entities, devices: { d1: { name: 'Dishwasher' } } };
}

const DETAIL = { entity: 'sensor.dw_state', layout: 'detail' };

test.beforeEach(async ({ page }) => {
  await page.clock.install({ time: NOW });
  await page.goto('/card.html');
  await page.waitForFunction(() => (window as any).__ready === true, { timeout: 10_000 });
});

async function mount(page: any, config: unknown, data: unknown) {
  await page.evaluate(({ c, d }: any) => (window as any).__mountCard(c, d), { c: config, d: data });
}

const card = (page: any) => page.locator('ha-washdata-card');

test('the status part is the Detail card, with no section unless asked', async ({ page }) => {
  await mount(page, DETAIL, device('running', [SALT], ALL));
  await expect(card(page).locator('#eta')).toHaveText('45 min');
  await expect(card(page).locator('#maint')).toHaveCount(0);
});

test('due tasks at the bottom; nothing due shows no section', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('running', [SALT], ALL));
  const sec = card(page).locator('#maint');
  await expect(sec).toHaveClass(/bottom/);
  await expect(sec.locator('.mrow')).toHaveCount(1);
  await expect(sec.locator('.mrow .primary')).toHaveText('Refill salt');
  await expect(sec.locator('.mrow .secondary')).toHaveText('32 / 30 cycles');
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', [], ALL));
  await expect(card(page).locator('#maint')).toBeHidden();
});

test('a built-in task reads in the viewer\'s language, a custom one keeps its name', async ({ page }) => {
  // PR #558 review round 26: the entity names a built-in task in the system
  // language, which the card showed as it was to a German viewer.
  const custom = { id: 'custom_ab12cd34ef', name: 'Mein Sieb', cycles_since: 1, cycles_interval: 9, days_since: null, days_interval: 0, due: false };
  const data: any = device('off', [], [{ ...FILTER, due: false }, custom]);
  data.language = 'de';
  await mount(page, { ...DETAIL, maintenance: 'all' }, data);
  const names = card(page).locator('#maint .mrow .primary');
  await expect(names).toHaveText(['Filter reinigen', 'Mein Sieb']);
});

test('every task, at the top', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'all', maintenance_position: 'top' }, device('off', [SALT], ALL));
  const sec = card(page).locator('#maint');
  await expect(sec).toHaveClass(/top/);
  await expect(sec.locator('.mrow')).toHaveCount(2);
  await expect(sec.locator('.mrow.due')).toHaveCount(1);
  const order = await page.evaluate(() => {
    const root = (document.querySelector('ha-washdata-card') as any).shadowRoot.querySelector('.detail');
    return Array.from(root.children).map((c: any) => c.id || c.className);
  });
  expect(order.indexOf('maint')).toBeLessThan(order.indexOf('top'));
});

test('editing the config on the same card rebuilds the section', async ({ page }) => {
  await mount(page, DETAIL, device('off', [SALT], ALL));
  await expect(card(page).locator('#maint')).toHaveCount(0);
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.dw_state', layout: 'detail', maintenance: 'due' }));
  await expect(card(page).locator('#maint.bottom .mrow')).toHaveCount(1);
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.dw_state', layout: 'detail', maintenance: 'due', maintenance_position: 'top' }));
  await expect(card(page).locator('#maint.top .mrow')).toHaveCount(1);
});

test('Mark done needs a second tap, then calls the service', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', [SALT], ALL));
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.click();
  await expect(btn).toHaveText('Tap again to confirm');
  expect(await page.evaluate(() => (window as any).__svcCalls().length)).toBe(0);
  await btn.click();
  const calls = await page.evaluate(() => (window as any).__svcCalls());
  expect(calls).toEqual([
    { domain: 'ha_washdata', service: 'mark_maintenance_done', data: { device_id: 'd1', task_id: 'salt' }, target: undefined },
  ]);
});

test('a rejected Mark done says why and can be retried', async ({ page }) => {
  // PR #558 review round 9: a read-only user's rejection was discarded silently.
  await mount(page, { ...DETAIL, maintenance: 'due' }, { ...device('off', [SALT], ALL), svcError: 'Unauthorized' });
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.click();
  await btn.click();
  const err = card(page).locator('.mrow .merror');
  await expect(err).toHaveText('Failed: Unauthorized');
  await expect(err).toHaveAttribute('role', 'alert');
  await expect(btn).toBeEnabled();
  await btn.click();
  await expect(card(page).locator('.mrow .merror')).toHaveCount(0);
});

test('a config change clears a failed Mark done', async ({ page }) => {
  // PR #558 review round 11: the message stayed and showed under the next
  // appliance's task of the same id.
  await mount(page, { ...DETAIL, maintenance: 'due' }, { ...device('off', [SALT], ALL), svcError: 'Unauthorized' });
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.click();
  await btn.click();
  await expect(card(page).locator('.mrow .merror')).toHaveText('Failed: Unauthorized');
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.dw_state', layout: 'detail', maintenance: 'due', show_power: false }));
  await expect(card(page).locator('.mrow .merror')).toHaveCount(0);
});

test('a config change drops an armed Mark done', async ({ page }) => {
  // PR #558 review: the armed tap carried over to the next appliance on the same card.
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', [SALT], ALL));
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.click();
  await expect(btn).toHaveText('Tap again to confirm');
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.dw_state', layout: 'detail', maintenance: 'due', show_power: false }));
  await card(page).locator('button[data-task="salt"]').click();
  expect(await page.evaluate(() => (window as any).__svcCalls().length)).toBe(0);
  await expect(card(page).locator('button[data-task="salt"]')).toHaveText('Tap again to confirm');
});

test('a tap in the section does not run the card tap action (#468)', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'all' }, { ...device('off', [SALT], ALL), isAdmin: true });
  const fired = await page.evaluate(() => {
    const c = (window as any).__card;
    const btn = c.shadowRoot.querySelector('button[data-task="salt"]');
    let n = 0;
    c.addEventListener('hass-more-info', () => { n += 1; });
    const opts = { bubbles: true, composed: true, clientX: 10, clientY: 10, pointerId: 1 };
    btn.dispatchEvent(new PointerEvent('pointerdown', opts));
    btn.dispatchEvent(new PointerEvent('pointerup', opts));
    btn.dispatchEvent(new MouseEvent('click', opts));
    return n;
  });
  expect(fired).toBe(0);
});

test('Mark done by keyboard keeps the focus on the button', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', [SALT], ALL));
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.focus();
  await page.keyboard.press('Enter');
  await expect(btn).toHaveText('Tap again to confirm');
  const focused = await page.evaluate(() => {
    const el = (window as any).__card.shadowRoot.activeElement;
    return el && el.dataset ? el.dataset.task : null;
  });
  expect(focused).toBe('salt');
  await page.keyboard.press('Enter');
  expect(await page.evaluate(() => (window as any).__svcCalls().length)).toBe(1);
});

test('Mark done can be turned off; "all" explains an empty list', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'due', maintenance_mark_done: false }, device('off', [SALT], ALL));
  await expect(card(page).locator('button[data-task]')).toHaveCount(0);
  await mount(page, { ...DETAIL, maintenance: 'all' }, device('off', [], []));
  await expect(card(page).locator('#maint .mempty')).toHaveText('No reminders set.');
  await mount(page, { ...DETAIL, maintenance: 'all' }, device('off', [], [], { sensor: false }));
  await expect(card(page).locator('#maint .mempty')).toHaveText('No maintenance reminders found for this appliance.');
});

test('the grid reserves rows for the listed tasks', async ({ page }) => {
  const rows = async (cfg: any, data: any) => {
    await mount(page, cfg, data);
    return page.evaluate(() => (window as any).__card.getGridOptions().rows);
  };
  const base = await rows(DETAIL, device('off', [SALT], ALL));
  const two = await rows({ ...DETAIL, maintenance: 'all' }, device('off', [SALT], ALL));
  const many = Array.from({ length: 10 }, (_, i) => ({ ...FILTER, id: `t${i}`, due: false }));
  const ten = await rows({ ...DETAIL, maintenance: 'all' }, device('off', [], many));
  expect(two).toBe(base + 2);   // 2 x 38 + 16 = 92 px -> 2 rows of 64
  expect(ten).toBe(base + 7);   // 396 px -> 7 rows
});

test('running: elapsed time and the exact finish time', async ({ page }) => {
  await mount(page, { ...DETAIL, show_elapsed: true, show_finish_time: true }, device('running', [], ALL));
  const meta = card(page).locator('#meta');
  await expect(meta).toContainText('Elapsed 4320 s');
  await expect(meta).toContainText('Done at 12:45 PM');  // 45 min (floored) from when it last changed
});

test('the finish time follows the unit and the 12 / 24 h setting', async ({ page }) => {
  await mount(page, { ...DETAIL, show_finish_time: true }, { ...device('running', [], ALL, { remaining: ['2', 'h'] }), timeFormat: '24' });
  await expect(card(page).locator('#meta')).toContainText('Done at 14:00');
  await mount(page, { ...DETAIL, show_finish_time: true }, device('running', [], ALL, { remaining: ['90', 's'] }));
  await expect(card(page).locator('#meta')).toContainText('Done at 12:01 PM');
  await mount(page, { ...DETAIL, show_finish_time: true }, device('running', [], ALL, { remaining: ['unknown', 'min'] }));
  await expect(card(page).locator('#meta')).not.toContainText('Done at');
});

test('the remaining time is read whole: exponent yes, a second dot no (PR #558 review)', async ({ page }) => {
  // Round 38: "1e2" s (100 s) hid the time, and "1.2.3" passed as 1.2 s.
  await mount(page, { ...DETAIL, show_finish_time: true }, device('running', [], ALL, { remaining: ['1.2e2', 's'] }));
  await expect(card(page).locator('#meta')).toContainText('Done at 12:02 PM');
  await mount(page, { ...DETAIL, show_finish_time: true }, device('running', [], ALL, { remaining: ['1.2.3', 'min'] }));
  await expect(card(page).locator('#meta')).toContainText('420 W');
  expect(await card(page).locator('#meta').textContent()).not.toContain('Done at');
  await mount(page, { ...DETAIL, show_finish_time: true }, device('running', [], ALL, { remaining: ['0', 'min'] }));
  await expect(card(page).locator('#meta')).toContainText('Done at 12:00 PM');
});

test('no finish time while paused by the user, and a resume restarts it', async ({ page }) => {
  // PR #558 review: the remaining time stands still in a user pause, so its
  // last change is before the pause and the clock time was too early.
  await mount(page, { ...DETAIL, show_finish_time: true }, device('user_paused', [], ALL));
  await expect(card(page).locator('#meta')).not.toContainText('Done at');
  const resumed = device('running', [], ALL) as any;
  resumed.states['sensor.dw_time_remaining'].last_changed = new Date(NOW.getTime() - 30 * 60000).toISOString();
  resumed.states['sensor.dw_state'].last_changed = NOW.toISOString();
  // A card opened after the resume reads it from the backend (round 42: a return
  // to running alone is no restart).
  resumed.states['sensor.dw_state'].attributes = { resumed_at: NOW.toISOString() };
  await mount(page, { ...DETAIL, show_finish_time: true }, resumed);
  await expect(card(page).locator('#meta')).toContainText('Done at 12:45 PM');
});

test('a card opened after a resume into ending counts from the resume', async ({ page }) => {
  // PR #558 review: only a card that saw the pause knew when it ended, so one
  // opened afterwards counted 45 min from 11:30 (12:15) instead of from 12:00.
  const d = device('ending', [], ALL) as any;
  d.states['sensor.dw_time_remaining'].last_changed = new Date(NOW.getTime() - 30 * 60000).toISOString();
  d.states['sensor.dw_state'] = { state: 'ending', attributes: { resumed_at: NOW.toISOString() },
    last_changed: new Date(NOW.getTime() - 10 * 60000).toISOString() };
  await mount(page, { ...DETAIL, show_finish_time: true }, d);
  await expect(card(page).locator('#meta')).toContainText('Done at 12:45 PM');
});

test('a resume on one appliance does not move another appliance\'s finish time', async ({ page }) => {
  // PR #558 review round 18: the resume stamp outlived setConfig, so appliance B
  // counted down from appliance A's resume.
  await mount(page, { ...DETAIL, show_finish_time: true }, device('user_paused', [], ALL));
  const other = device('running', [], ALL) as any;
  const rename = (o: Record<string, any>) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k.replace('.dw_', '.b_'), { ...v, ...(v.device_id ? { device_id: 'd2' } : {}) }]));
  const statesB = rename(other.states);
  statesB['sensor.b_time_remaining'] = { ...statesB['sensor.b_time_remaining'], state: '20', last_changed: new Date(NOW.getTime() - 5 * 60000).toISOString() };
  statesB['sensor.b_state'] = { ...statesB['sensor.b_state'], last_changed: new Date(NOW.getTime() - 10 * 60000).toISOString() };
  await page.evaluate(({ resumed, sB, eB }: any) => {
    const c = (window as any).__card;
    const h = c._hass;
    c.hass = { ...h, states: { ...h.states, 'sensor.dw_state': resumed } };  // A resumes now
    c.setConfig({ entity: 'sensor.b_state', layout: 'detail', show_finish_time: true });
    c.hass = { ...c._hass, states: sB, entities: eB, devices: { d2: { name: 'Other' } } };
  }, { resumed: { state: 'running', attributes: {}, last_changed: NOW.toISOString() }, sB: statesB, eB: rename(other.entities) });
  await expect(card(page).locator('#meta')).toContainText('Done at 12:15 PM');
});

test('idle: the last cycle, and the cycle count with its pace', async ({ page }) => {
  await mount(page, { ...DETAIL, show_last_cycle: true, show_usage: true }, device('off', [], ALL));
  const meta = card(page).locator('#meta');
  await expect(meta).toContainText('Last cycle: Eco');
  await expect(meta).toContainText('92 min');
  await expect(meta).toContainText('0.84 kWh');
  await expect(meta).toContainText('Ended 2 hours ago');
  await expect(meta).toContainText('Cycles: 212');
  await expect(meta).toContainText('About 4.1 cycles a week');
});

test('the fields stay off by default, and power can be turned off', async ({ page }) => {
  await mount(page, DETAIL, device('running', [], ALL));
  const meta = card(page).locator('#meta');
  await expect(meta).toContainText('420 W');
  await expect(meta).not.toContainText('Elapsed');
  await expect(meta).not.toContainText('Done at');
  await mount(page, { ...DETAIL, show_power: false }, device('running', [], ALL));
  await expect(card(page).locator('#meta')).not.toContainText('420 W');
  await mount(page, DETAIL, device('off', [], ALL));
  await expect(card(page).locator('#meta')).not.toContainText('Last cycle');
  await expect(card(page).locator('#meta')).not.toContainText('Cycles:');
});

test('the editor offers the fields and the section on Detail, with its defaults', async ({ page }) => {
  await page.evaluate(({ c, d }: any) => (window as any).__mountEditor(c, d), { c: DETAIL, d: device('off', [SALT], ALL) });
  const got = await page.evaluate(() => {
    const ed: any = (window as any).__editor;
    const form = ed.shadowRoot.querySelector('ha-form');
    return { schema: form.schema.map((f: any) => f.name), data: form.data };
  });
  for (const name of ['show_power', 'show_elapsed', 'show_finish_time', 'show_last_cycle', 'show_usage',
    'maintenance', 'maintenance_position', 'maintenance_mark_done']) {
    expect(got.schema).toContain(name);
  }
  expect(got.data).toMatchObject({
    show_state: true, show_program: true, show_progress_bar: true, show_phase: true, show_energy: true,
    show_anomaly: true, show_power: true, maintenance: 'off', maintenance_position: 'bottom', maintenance_mark_done: true,
  });
});

// PR #558 review, round 6.
test('a state change that is no resume keeps the finish time', async ({ page }) => {
  const d = device('ending', [], ALL) as any;
  d.states['sensor.dw_time_remaining'].last_changed = new Date(NOW.getTime() - 10 * 60000).toISOString();
  d.states['sensor.dw_state'].last_changed = NOW.toISOString();
  await mount(page, { ...DETAIL, show_finish_time: true }, d);
  await expect(card(page).locator('#meta')).toContainText('Done at 12:35 PM');
});

test('no finish time in a stall or once it has passed', async ({ page }) => {
  const stalled = device('paused', [], ALL) as any;
  stalled.states['sensor.dw_state'].attributes = { cycle_anomaly: 'stalled' };
  await mount(page, { ...DETAIL, show_finish_time: true }, stalled);
  await expect(card(page).locator('#meta')).not.toContainText('Done at');
  const overrun = device('ending', [], ALL, { remaining: ['0', 'min'] }) as any;
  overrun.states['sensor.dw_time_remaining'].last_changed = new Date(NOW.getTime() - 5 * 60000).toISOString();
  await mount(page, { ...DETAIL, show_finish_time: true }, overrun);
  await expect(card(page).locator('#meta')).not.toContainText('Done at');
});

test('a missing primary entity drops the maintenance section', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('running', [{ ...SALT, due: true }], ALL));
  await expect(card(page).locator('button[data-task]')).toHaveCount(1);
  // The same card pointed at an entity with no state keeps its shell.
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.gone_state', layout: 'detail', maintenance: 'due' }));
  await expect(card(page)).toContainText('Entity not found');
  await expect(card(page).locator('button[data-task]')).toHaveCount(0);
});

test('an armed Mark done does not confirm on another appliance', async ({ page }) => {
  // PR #558 review round 8: the arm kept only the task id; a registry move of the
  // card's entities within the 4 s window confirmed the same task id on device d2.
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', [SALT], ALL));
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.click();
  await expect(btn).toHaveText('Tap again to confirm');
  await page.evaluate(() => {
    const c = (window as any).__card;
    const h = c._hass;
    const entities: Record<string, any> = {};
    for (const [k, v] of Object.entries(h.entities)) entities[k] = { ...(v as any), device_id: 'd2' };
    c.hass = { ...h, entities, devices: { ...h.devices, d2: { name: 'Other dishwasher' } } };
  });
  // Round 38: the label follows the same check, so d2 does not ask to confirm. Read
  // at once: a retrying assertion would pass on the 4 s arm timer.
  expect(await card(page).locator('button[data-task="salt"]').evaluate((b) => b.textContent)).toBe('Mark done');
  await card(page).locator('button[data-task="salt"]').click();
  expect(await page.evaluate(() => (window as any).__svcCalls().length)).toBe(0);
  await expect(card(page).locator('button[data-task="salt"]')).toHaveText('Tap again to confirm');
  await card(page).locator('button[data-task="salt"]').click();
  const calls = await page.evaluate(() => (window as any).__svcCalls());
  expect(calls.map((c: any) => c.data.device_id)).toEqual(['d2']);
});

test('a failed Mark done does not stay on another appliance', async ({ page }) => {
  // PR #558 review round 19: the render signature held no device, so a rebind to
  // another appliance with the same tasks kept the first one's error on screen.
  await mount(page, { ...DETAIL, maintenance: 'due' }, { ...device('off', [SALT], ALL), svcError: 'Unauthorized' });
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.click();
  await btn.click();
  await expect(card(page).locator('.mrow .merror')).toHaveText('Failed: Unauthorized');
  await page.evaluate(() => {
    const c = (window as any).__card;
    const h = c._hass;
    const entities: Record<string, any> = {};
    for (const [k, v] of Object.entries(h.entities)) entities[k] = { ...(v as any), device_id: 'd2' };
    c.hass = { ...h, entities, devices: { ...h.devices, d2: { name: 'Other dishwasher' } } };
  });
  await expect(card(page).locator('.mrow .merror')).toHaveCount(0);
});

test('a display edit while Mark done runs does not allow a second log (PR #558 review)', async ({ page }) => {
  // Round 42: setConfig cleared the pending call, so the same task could be
  // confirmed again before the first call returned and both logged it.
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', [SALT], ALL));
  await page.evaluate(() => {
    const c = (window as any).__card;
    c.hass = { ...c._hass, callService: (d: string, s: string, data: any) => {
      (window as any).__svc.push({ domain: d, service: s, data });
      return new Promise<void>((r) => { (window as any).__release = r; });
    } };
  });
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.click();
  await btn.click();
  await expect.poll(() => page.evaluate(() => (window as any).__svcCalls().length)).toBe(1);
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.dw_state', layout: 'detail', maintenance: 'due', show_power: false }));
  await expect(card(page).locator('button[data-task="salt"]')).toHaveAttribute('aria-disabled', 'true');
  await card(page).locator('button[data-task="salt"]').dispatchEvent('click');
  await card(page).locator('button[data-task="salt"]').dispatchEvent('click');
  expect(await page.evaluate(() => (window as any).__svcCalls().length)).toBe(1);
  // Settled: the task can be marked again.
  await page.evaluate(() => (window as any).__release());
  await expect(card(page).locator('button[data-task="salt"]')).not.toHaveAttribute('aria-disabled', 'true');
  await card(page).locator('button[data-task="salt"]').click();
  await expect(card(page).locator('button[data-task="salt"]')).toHaveText('Tap again to confirm');
});

test('maintenance text follows the language once its translations load', async ({ page }) => {
  // PR #558 review round 12: the first render used the English fallback while the
  // German file was still loading; the render signature already held "de", so the
  // load's re-render skipped the section and it stayed English.
  let release: () => void = () => {};
  const gate = new Promise<void>((r) => { release = r; });
  await page.route('**/panel-translations/de.json*', async (route) => { await gate; await route.continue(); });
  const data: any = device('running', [SALT], ALL);
  data.language = 'de';
  await mount(page, { ...DETAIL, maintenance: 'due' }, data);
  const sub = card(page).locator('#maint .mrow .secondary');
  await expect(sub).toHaveText('32 / 30 cycles');
  release();
  await expect(sub).toHaveText('32 / 30 Zyklen');
});

for (const fails of [true, false]) {
  test(`keyboard focus stays on Mark done after a ${fails ? 'failed' : 'successful'} call`, async ({ page }) => {
    // PR #558 review round 15: the busy render disabled the focused button, focus
    // fell to the page, and nothing put it back after the call returned.
    const data = device('off', [SALT], ALL);
    await mount(page, { ...DETAIL, maintenance: 'all' }, fails ? { ...data, svcError: 'Unauthorized' } : data);
    const btn = card(page).locator('button[data-task="salt"]');
    await btn.focus();
    await page.keyboard.press('Enter');
    await page.keyboard.press('Enter');
    await expect.poll(() => page.evaluate(() => (window as any).__svcCalls().length)).toBe(1);
    if (fails) await expect(card(page).locator('.mrow .merror')).toHaveText('Failed: Unauthorized');
    await expect.poll(() => page.evaluate(() => {
      const el = document.querySelector('ha-washdata-card') as any;
      const a = el && el.shadowRoot && el.shadowRoot.activeElement;
      return a && a.dataset ? a.dataset.task : null;
    })).toBe('salt');
  });
}

// PR #558 review round 16: the sensor update after a successful Mark done removed
// the focused button (no longer due) and focus fell to the page.
async function markDoneThenUpdate(page: any, stillDue: string[]) {
  const btn = card(page).locator('button[data-task="salt"]');
  await btn.focus();
  await page.keyboard.press('Enter');
  await page.keyboard.press('Enter');
  await expect.poll(() => page.evaluate(() => (window as any).__svcCalls().length)).toBe(1);
  await page.evaluate((keep: string[]) => {
    const el = (window as any).__card;
    const h = el._hass; const st = h.states;
    const tasks = st['binary_sensor.dw_maintenance_due'].attributes.tasks.map((t: any) => ({ ...t, due: keep.includes(t.id) }));
    const due = tasks.filter((t: any) => t.due);
    const attrs = { due_tasks: due, due_task_ids: due.map((t: any) => t.id), tasks };
    el.hass = { ...h, states: { ...st, 'binary_sensor.dw_maintenance_due': { state: due.length ? 'on' : 'off', attributes: attrs } } };
  }, stillDue);
}

const focusedIn = (page: any) => page.evaluate(() => {
  const a = (window as any).__card.shadowRoot.activeElement;
  return a ? (a.dataset && a.dataset.task) || a.id : null;
});

test('marking the last due task done leaves keyboard focus on the card', async ({ page }) => {
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', [SALT], ALL));
  await markDoneThenUpdate(page, []);
  await expect(card(page).locator('#maint')).toBeHidden();
  await expect.poll(() => focusedIn(page)).toBe('title');
});

test('marking one of two due tasks done moves keyboard focus to the other', async ({ page }) => {
  const both = [{ ...SALT, due: true }, { ...FILTER, due: true }];
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', both, both));
  await markDoneThenUpdate(page, ['filter_clean']);
  await expect(card(page).locator('button[data-task="salt"]')).toHaveCount(0);
  await expect.poll(() => focusedIn(page)).toBe('filter_clean');
});

test('a resume back to ending restarts the finish time too', async ({ page }) => {
  // PR #558 review round 17: a pause taken in ending resumes to ending, and only a
  // return to running counted as the resume, so "Done at" stayed away.
  await mount(page, { ...DETAIL, show_finish_time: true }, device('user_paused', [], ALL));
  await expect(card(page).locator('#meta')).not.toContainText('Done at');
  await page.evaluate((now: string) => {
    const el = (window as any).__card;
    const h = el._hass;
    const st = { ...h.states };
    st['sensor.dw_time_remaining'] = { ...st['sensor.dw_time_remaining'], last_changed: new Date(Date.parse(now) - 30 * 60000).toISOString() };
    st['sensor.dw_state'] = { ...st['sensor.dw_state'], state: 'ending', last_changed: now, last_updated: now };
    el.hass = { ...h, states: st };
  }, NOW.toISOString());
  await expect(card(page).locator('#meta')).toContainText('Done at 12:45 PM');
});

test('a plain change to ending keeps the countdown base', async ({ page }) => {
  const d = device('ending', [], ALL) as any;
  d.states['sensor.dw_time_remaining'].last_changed = new Date(NOW.getTime() - 5 * 60000).toISOString();
  d.states['sensor.dw_state'].last_changed = NOW.toISOString();
  await mount(page, { ...DETAIL, show_finish_time: true }, d);
  await expect(card(page).locator('#meta')).toContainText('Done at 12:40 PM');
});

test('a change from running to ending keeps the running anchor (PR #558 review)', async ({ page }) => {
  // The remaining time last changed 20 min before the run started: "Done at" counts
  // from the start (the backend's started_at), and a move to ending with no new
  // reading must not drop that.
  const d = device('running', [], ALL) as any;
  d.states['sensor.dw_time_remaining'].last_changed = new Date(NOW.getTime() - 20 * 60000).toISOString();
  d.states['sensor.dw_state'].last_changed = NOW.toISOString();
  d.states['sensor.dw_state'].attributes = { started_at: NOW.toISOString() };
  await mount(page, { ...DETAIL, show_finish_time: true }, d);
  await expect(card(page).locator('#meta')).toContainText('Done at 12:45 PM');
  await page.evaluate((now: string) => {
    const el = (window as any).__card;
    const h = el._hass;
    const st = { ...h.states };
    st['sensor.dw_state'] = { ...st['sensor.dw_state'], state: 'ending', last_changed: now, last_updated: now };
    el.hass = { ...h, states: st };
  }, NOW.toISOString());
  await expect(card(page).locator('#meta')).toContainText('Done at 12:45 PM');
});

test('a cycle that ended in a user pause does not move the next cycle\'s finish time (PR #558 review)', async ({ page }) => {
  // Round 41: cycle A ended while paused by the user; the card kept that pause
  // through idle and took cycle B's start (12:00) as a resume, counting the 10 min
  // read at 11:59 from 12:00 (12:10) instead of from the reading (12:09).
  const at = (min: number) => new Date(NOW.getTime() + min * 60000).toISOString();
  const data: any = device('user_paused', [], ALL);
  data.states['sensor.other_remaining'] = { state: '30', attributes: { unit_of_measurement: 'min' }, last_changed: at(-40) };
  await mount(page, { ...DETAIL, show_finish_time: true, time_entity: 'sensor.other_remaining' }, { ...data, timeFormat: '24' });
  const meta = card(page).locator('#meta');
  await expect(meta).not.toContainText('Done at');
  const update = (states: Record<string, unknown>) => page.evaluate((s: any) => {
    const el = (window as any).__card;
    el.hass = { ...el._hass, states: { ...el._hass.states, ...s } };
  }, states);
  await update({ 'sensor.dw_state': { state: 'off', attributes: {}, last_changed: at(-5), last_updated: at(-5) } });
  await expect(meta).not.toContainText('Done at');
  await update({
    'sensor.other_remaining': { state: '10', attributes: { unit_of_measurement: 'min' }, last_changed: at(-1) },
    'sensor.dw_state': { state: 'starting', attributes: {}, last_changed: at(0), last_updated: at(0) },
  });
  await expect(meta).toContainText('Done at 12:09');
});

test('a pace of one cycle a week is singular', async ({ page }) => {
  // PR #558 review round 17: the card's text had no plural forms.
  const d = device('off', [], ALL) as any;
  d.states['sensor.dw_cycle_count'].attributes.cycles_per_week_90d = 1;
  await mount(page, { ...DETAIL, show_usage: true }, d);
  await expect(card(page).locator('#meta')).toContainText('About 1 cycle a week');
});

test('an override reading in fractional minutes gets no half-minute (PR #558 review)', async ({ page }) => {
  const data: any = device('running', [], ALL);
  data.states['sensor.other_remaining'] = { state: '0.5', attributes: { unit_of_measurement: 'min' }, last_changed: NOW.toISOString() };
  await mount(page, { ...DETAIL, show_finish_time: true, time_entity: 'sensor.other_remaining' }, { ...data, timeFormat: '24' });
  await expect(card(page).locator('#meta')).toContainText('Done at 12:00');
});

test('a missing entity clears the previous appliance\'s chips (PR #558 review)', async ({ page }) => {
  await mount(page, { ...DETAIL, show_elapsed: true }, device('running', [], ALL));
  await expect(card(page).locator('#meta')).toContainText('Elapsed');
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.gone', layout: 'detail', show_elapsed: true }));
  await expect(card(page).locator('#title')).toContainText('Entity not found');
  await expect(card(page).locator('#meta')).not.toContainText('Elapsed');
});

test('each Mark done names its task, also when it asks to confirm (PR #558 review)', async ({ page }) => {
  // Round 40: two tasks gave a screen reader two identical "Mark done" buttons.
  const both = [{ ...SALT, due: true }, { ...FILTER, due: true }];
  await mount(page, { ...DETAIL, maintenance: 'due' }, device('off', both, both));
  const salt = card(page).locator('button[data-task="salt"]');
  await expect(salt).toHaveAccessibleName('Mark done Refill salt');
  await expect(card(page).locator('button[data-task="filter_clean"]')).toHaveAccessibleName('Mark done Clean filter');
  await salt.click();
  await expect(salt).toHaveAccessibleName('Tap again to confirm Refill salt');
});

test('a return from an ordinary pause keeps the finish time (PR #558 review)', async ({ page }) => {
  // Round 40: the remaining time read 30 min at 11:50; a return from a plain pause
  // at 11:55 with no new reading moved "Done at" from 12:20 to 12:25.
  const at = (min: number) => new Date(NOW.getTime() + min * 60000).toISOString();
  const data: any = device('running', [], ALL);
  data.states['sensor.dw_state'].last_changed = at(-20);
  data.states['sensor.other_remaining'] = { state: '30', attributes: { unit_of_measurement: 'min' }, last_changed: at(-10) };
  await mount(page, { ...DETAIL, show_finish_time: true, time_entity: 'sensor.other_remaining' }, { ...data, timeFormat: '24' });
  const meta = card(page).locator('#meta');
  await expect(meta).toContainText('Done at 12:20');
  const update = (states: Record<string, unknown>) => page.evaluate((s: any) => {
    const el = (window as any).__card;
    el.hass = { ...el._hass, states: { ...el._hass.states, ...s } };
  }, states);
  const state = (s: string, changed: string) => ({ 'sensor.dw_state': { state: s, attributes: {}, last_changed: changed, last_updated: changed } });
  await update(state('paused', at(-8)));
  await expect(meta).toContainText('Done at 12:20');
  await update(state('running', at(-5)));
  await expect(meta).toContainText('Done at 12:20');
  await update({ 'sensor.dw_current_power': { state: '600', attributes: { unit_of_measurement: 'W' } } });
  await expect(meta).toContainText('600 W');
  await expect(meta).toContainText('Done at 12:20');
  // A newer reading is the base again.
  await update({ 'sensor.other_remaining': { state: '25', attributes: { unit_of_measurement: 'min' }, last_changed: at(-2) } });
  await expect(meta).toContainText('Done at 12:23');
});

test('a card opened after an ordinary pause counts from the reading, not the return (PR #558 review)', async ({ page }) => {
  // Round 42: the override read 20 min at 11:57; a plain pause ended at 12:00. A
  // card that saw the pause showed 12:17, one opened afterwards read the return
  // to running as a restart and showed 12:20.
  const at = (min: number) => new Date(NOW.getTime() + min * 60000).toISOString();
  const data: any = device('running', [], ALL);
  data.states['sensor.dw_state'] = { state: 'running', attributes: { started_at: at(-30) }, last_changed: at(0), last_updated: at(0) };
  data.states['sensor.other_remaining'] = { state: '20', attributes: { unit_of_measurement: 'min' }, last_changed: at(-3) };
  await mount(page, { ...DETAIL, show_finish_time: true, time_entity: 'sensor.other_remaining' }, { ...data, timeFormat: '24' });
  await expect(card(page).locator('#meta')).toContainText('Done at 12:17');
});

test('a reading from before the run counts from the run\'s start, on a card opened later (PR #558 review)', async ({ page }) => {
  const at = (min: number) => new Date(NOW.getTime() + min * 60000).toISOString();
  const data: any = device('running', [], ALL);
  data.states['sensor.dw_state'] = { state: 'running', attributes: { started_at: at(-10) }, last_changed: at(-2), last_updated: at(-2) };
  data.states['sensor.other_remaining'] = { state: '30', attributes: { unit_of_measurement: 'min' }, last_changed: at(-25) };
  await mount(page, { ...DETAIL, show_finish_time: true, time_entity: 'sensor.other_remaining' }, { ...data, timeFormat: '24' });
  await expect(card(page).locator('#meta')).toContainText('Done at 12:20');
});
