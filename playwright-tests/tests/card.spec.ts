/**
 * Bundled Lovelace card (ha-washdata-card) tests.
 *
 * Boots the real card resource in a browser against a mock `hass`, and verifies
 * the three layouts (tile / detail / glance), zero-config entity auto-discovery,
 * state coloring from STATE_COLORS, the progress bar, action buttons, and the
 * editor schema. The card renders into an open shadow root, which Playwright
 * pierces automatically.
 */

import { test, expect } from '@playwright/test';

// A washing machine mid-cycle, wired as a real WashData device: only the state
// sensor is configured on the card; every sibling is discovered by device +
// translation_key.
const RUN: Record<string, unknown> = {
  currency: 'EUR',
  stateColors: {
    running: 'var(--success-color, #4caf50)',
    off: 'var(--state-inactive-color, #9e9e9e)',
    clean: 'var(--teal-color, #009688)',
  },
  states: {
    'sensor.wm_state': { state: 'running', attributes: { sub_state: 'Running (Rinsing)', current_program_guess: 'Cotton 40', cycle_anomaly: 'overrun', overrun_ratio: 1.2 } },
    'sensor.wm_cycle_progress': { state: '64', attributes: { projected_energy_kwh: 0.42, projected_cost: 0.13 } },
    'sensor.wm_time_remaining': { state: '16', attributes: { unit_of_measurement: 'min' } },
    'sensor.wm_program': { state: 'Cotton 40', attributes: { active_phase: 'Rinse' } },
    'sensor.wm_current_power': { state: '420', attributes: { unit_of_measurement: 'W' } },
    'select.wm_program': { state: 'Cotton 40', attributes: { options: ['Eco', 'Cotton 40'] } },
    'button.wm_pause': { state: '2026-01-01T00:00:00+00:00', attributes: {} },
    'button.wm_resume': { state: '2026-01-01T00:00:00+00:00', attributes: {} },
    'button.wm_terminate': { state: '2026-01-01T00:00:00+00:00', attributes: {} },
  },
  entities: {
    'sensor.wm_state': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'washer_state' },
    'sensor.wm_cycle_progress': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'cycle_progress' },
    'sensor.wm_time_remaining': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'time_remaining' },
    'sensor.wm_program': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'washer_program' },
    'sensor.wm_current_power': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'current_power' },
    'select.wm_program': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'program_select' },
    'button.wm_pause': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'pause_cycle' },
    'button.wm_resume': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'resume_cycle' },
    'button.wm_terminate': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'force_end_cycle' },
  },
  devices: { d1: { name: 'Washing Machine' } },
};

function withState(state: string): Record<string, unknown> {
  const clone = JSON.parse(JSON.stringify(RUN));
  clone.states['sensor.wm_state'].state = state;
  return clone;
}

test.beforeEach(async ({ page }) => {
  await page.goto('/card.html');
  await page.waitForFunction(() => (window as any).__ready === true, { timeout: 10_000 });
});

async function mount(page: any, config: unknown, data: unknown) {
  await page.evaluate(
    ({ c, d }: any) => (window as any).__mountCard(c, d),
    { c: config, d: data },
  );
}

test('tile: zero-config auto-discovery fills program, sub-state and time', async ({ page }) => {
  // Only the state entity is given; program/time/progress must be discovered.
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile' }, RUN);
  const vm = await page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    return {
      title: sr.getElementById('title').textContent,
      secondary: sr.getElementById('state').textContent,
      barWidth: sr.getElementById('barfill') ? sr.getElementById('barfill').style.width : null,
    };
  });
  expect(vm.title).toBe('Washing Machine');
  expect(vm.secondary).toContain('Rinsing');
  expect(vm.secondary).toContain('Cotton 40');
  expect(vm.secondary).toContain('16 min');
  expect(vm.barWidth).toBe('64%');
});

test('tile: state color comes from STATE_COLORS (running = success color)', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile' }, RUN);
  const bg = await page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    return sr.getElementById('barfill').style.background;
  });
  expect(bg).toContain('--success-color');
});

test('tile: inactive appliance hides the progress bar and shows the state', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile' }, withState('off'));
  const vm = await page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    return {
      barVisibility: sr.getElementById('bar').style.visibility,
      secondary: sr.getElementById('state').textContent,
    };
  });
  expect(vm.barVisibility).toBe('hidden');
  expect(vm.secondary.toLowerCase()).toContain('off');
});

test('detail: big ETA, phase/energy/power chips and overrun warning render', async ({ page }) => {
  await mount(
    page,
    { entity: 'sensor.wm_state', layout: 'detail', show_sparkline: true, buttons: ['pause', 'resume', 'terminate', 'program', 'open_panel'] },
    RUN,
  );
  const d = await page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    const meta = sr.getElementById('meta');
    const chips = meta ? Array.from(meta.querySelectorAll('.chip')).map((c: any) => c.textContent) : [];
    const warnChips = meta ? Array.from(meta.querySelectorAll('.chip.warn')).map((c: any) => c.textContent) : [];
    const acts = Array.from(sr.querySelectorAll('.wd-act')).map((b: any) => b.dataset.btn);
    return {
      eta: sr.getElementById('eta').textContent,
      etalbl: sr.getElementById('etalbl').textContent,
      chips,
      warnChips,
      acts,
      hasSpark: !!sr.getElementById('spark'),
      hasSelect: !!sr.getElementById('prog-select'),
    };
  });
  expect(d.eta).toBe('16 min');
  expect(d.etalbl).toBe('remaining'); // localized from the real en.json (card.remaining)
  const chipStr = d.chips.join('|');
  expect(chipStr).toContain('Rinse'); // phase
  expect(chipStr).toContain('0.42 kWh'); // projected energy
  expect(chipStr).toContain('0.13'); // projected cost (currency symbol varies)
  expect(chipStr).toContain('420 W'); // current power
  expect(d.warnChips.join('|').toLowerCase()).toContain('running long'); // overrun accent
  expect(d.acts).toEqual(expect.arrayContaining(['pause', 'resume', 'terminate', 'open_panel']));
  expect(d.hasSpark).toBeTruthy();
  expect(d.hasSelect).toBeTruthy();
});

test('detail: action buttons are state-gated (pause enabled, resume disabled while running)', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['pause', 'resume', 'terminate'] }, RUN);
  const gated = await page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    const q = (b: string) => sr.querySelector(`.wd-act[data-btn="${b}"]`);
    return {
      pauseDisabled: q('pause').hasAttribute('disabled'),
      resumeDisabled: q('resume').hasAttribute('disabled'),
      terminateDisabled: q('terminate').hasAttribute('disabled'),
    };
  });
  expect(gated.pauseDisabled).toBe(false);
  expect(gated.resumeDisabled).toBe(true);
  expect(gated.terminateDisabled).toBe(false);
});

test('detail: Finish and Cancel are disabled while the ended run waits for its label', async ({ page }) => {
  // Shown as ending while the held end waits (item 725); the detector ignores both
  // presses there, so the card offered two buttons that did nothing (PR #558 review).
  const data = withState('ending');
  (data as any).states['sensor.wm_state'].attributes.end_label_pending = true;
  (data as any).states['button.wm_cancel'] = { state: '2026-01-01T00:00:00+00:00', attributes: {} };
  (data as any).entities['button.wm_cancel'] = { device_id: 'd1', platform: 'ha_washdata', translation_key: 'cancel_cycle' };
  const gated = async () => page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    const q = (b: string) => sr.querySelector(`.wd-act[data-btn="${b}"]`);
    return { terminate: q('terminate').hasAttribute('disabled'), cancel: q('cancel').hasAttribute('disabled') };
  });
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['terminate', 'cancel'] }, data);
  expect(await gated()).toEqual({ terminate: true, cancel: true });
  // A cycle still in its own ENDING keeps both.
  delete (data as any).states['sensor.wm_state'].attributes.end_label_pending;
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['terminate', 'cancel'] }, data);
  expect(await gated()).toEqual({ terminate: false, cancel: false });
});

test('detail: pressing Pause calls button.press on the discovered pause entity', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['pause'] }, RUN);
  await page.evaluate(() => (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="pause"]').click());
  const svc = await page.evaluate(() => (window as any).__svcCalls());
  expect(
    svc.some((c: any) => c.domain === 'button' && c.service === 'press' && c.data.entity_id === 'button.wm_pause'),
  ).toBeTruthy();
});

test('detail: tapping the program select does not run the card tap_action (#468)', async ({ page }) => {
  // The select stopped pointerdown and click but not pointerup, which reached the
  // card and ran more-info: the dialog closed the dropdown before a pick.
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['program'] }, RUN);
  const fired = await page.evaluate(() => {
    const card = (window as any).__card;
    const sel = card.shadowRoot.getElementById('prog-select');
    let n = 0;
    card.addEventListener('hass-more-info', () => { n += 1; });
    const opts = { bubbles: true, composed: true, clientX: 10, clientY: 10, pointerId: 1 };
    sel.dispatchEvent(new PointerEvent('pointerdown', opts));
    sel.dispatchEvent(new PointerEvent('pointerup', opts));
    sel.dispatchEvent(new MouseEvent('click', opts));
    return n;
  });
  expect(fired).toBe(0);
});

test('detail with controls: the button role sits on a part without them', async ({ page }) => {
  // A role="button" may not contain interactive controls: with action buttons or
  // the program selector the keyboard target is the top row, not the whole card.
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['pause', 'program'] }, RUN);
  const got = await page.evaluate(() => {
    const card = (window as any).__card;
    const els = card.shadowRoot.querySelectorAll('[role="button"]');
    const el = els[0];
    let fired: string | null = null;
    card.addEventListener('hass-more-info', (ev: any) => { fired = ev.detail && ev.detail.entityId; });
    el.focus();
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    return { n: els.length, nested: !!el.querySelector('button, select'), fired };
  });
  expect(got.n).toBe(1);
  expect(got.nested).toBe(false);
  expect(got.fired).toBe('sensor.wm_state');
});

test('a role found in live states is not cached before its sensor appears', async ({ page }) => {
  // The registry lacks the time sensor, so the suffix fallback looks in live
  // states; caching that miss left the card without a time once it appeared.
  const data = JSON.parse(JSON.stringify(RUN));
  delete data.entities['sensor.wm_time_remaining'];
  const time = data.states['sensor.wm_time_remaining'];
  delete data.states['sensor.wm_time_remaining'];
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile' }, data);
  const before = await page.evaluate(() => (window as any).__card.shadowRoot.getElementById('state').textContent);
  expect(before).not.toContain('16 min');
  const after = await page.evaluate((t: any) => {
    const card = (window as any).__card;
    const h = card._hass;
    card.hass = { ...h, states: { ...h.states, 'sensor.wm_time_remaining': t } };
    return card.shadowRoot.getElementById('state').textContent;
  }, time);
  expect(after).toContain('16 min');
});

test('glance: renders one row per device with state dot and time', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', entities: ['sensor.wm_state'], layout: 'glance' }, RUN);
  const rows = await page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    return Array.from(sr.querySelectorAll('.row')).map((r: any) => ({
      title: r.querySelector('[data-title]').textContent,
      sub: r.querySelector('[data-sub]').textContent,
      rt: r.querySelector('[data-rt]').textContent,
      dot: r.querySelector('[data-dot]').style.background,
    }));
  });
  expect(rows.length).toBe(1);
  expect(rows[0].title).toBe('Washing Machine');
  expect(rows[0].sub).toContain('Rinsing');
  expect(rows[0].rt).toBe('16 min');
  expect(rows[0].dot).toContain('--success-color');
});

test('a default "Running" sub_state shows the localized state in every layout (#526)', async ({ page }) => {
  const data = JSON.parse(JSON.stringify(RUN));
  data.language = 'de';
  data.stateTranslations = { running: 'Läuft' };
  data.states['sensor.wm_state'].attributes.sub_state = 'Running';
  const texts: Record<string, string> = {};
  for (const layout of ['tile', 'detail', 'glance']) {
    await mount(page, { entity: 'sensor.wm_state', entities: ['sensor.wm_state'], layout }, data);
    texts[layout] = await page.evaluate((l: string) => {
      const sr = (window as any).__card.shadowRoot;
      return l === 'glance'
        ? sr.querySelector('.row [data-sub]').textContent
        : sr.getElementById('state').textContent;
    }, layout);
  }
  for (const [layout, text] of Object.entries(texts)) {
    expect(text.split(' • ')[0], layout).toBe('Läuft');
    expect(text, layout).not.toContain('Running');
  }
  // A phase in the sub_state still wins over the state label.
  data.states['sensor.wm_state'].attributes.sub_state = 'Running (Spülen)';
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile' }, data);
  const tile = await page.evaluate(() => (window as any).__card.shadowRoot.getElementById('state').textContent);
  expect(tile.split(' • ')[0]).toBe('Spülen');
});

test('editor: exposes a layout-aware flat schema', async ({ page }) => {
  await page.evaluate(
    ({ c, d }: any) => (window as any).__mountEditor(c, d),
    { c: { entity: 'sensor.wm_state', layout: 'detail' }, d: RUN },
  );
  const ed = await page.evaluate(() => {
    const f = (window as any).__editor._form;
    const names = f && f.schema ? f.schema.map((s: any) => s.name) : [];
    return { hasForm: !!f, names };
  });
  expect(ed.hasForm).toBeTruthy();
  expect(ed.names).toContain('layout');
  expect(ed.names).toContain('entity');
  expect(ed.names).toContain('buttons'); // detail-only field
  // Flat schema: no nested/expandable groups that would break the config shape.
  expect(ed.names).not.toContain('appearance');
});

// ── #438: "Open WashData" opens THIS appliance ────────────────────────────────
// The button used to navigate to a bare /ha-washdata, so the panel landed on
// whichever appliance was viewed last. It now carries the ?device= deep link
// added in #428.

async function clickOpenPanel(page: any) {
  return page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    const seen: string[] = [];
    const push = history.pushState.bind(history);
    history.pushState = (a: any, b: any, url: any) => { seen.push(String(url)); return push(a, b, url); };
    (sr.querySelector('.wd-act[data-btn="open_panel"]') as any).click();
    history.pushState = push;
    return seen;
  });
}

test('detail: Open WashData deep-links to this card\'s config entry', async ({ page }) => {
  const data = JSON.parse(JSON.stringify(RUN));
  data.devices.d1 = { name: 'Washing Machine', config_entries: ['abc123'], primary_config_entry: 'abc123' };
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['open_panel'] }, data);
  expect(await clickOpenPanel(page)).toEqual(['/ha-washdata?device=abc123']);
});

test('detail: Open WashData falls back to the device name when no entry id is known', async ({ page }) => {
  // Older/registry-incomplete hass payloads carry no config_entries at all; the
  // panel resolves a name case- and accent-insensitively, so it still lands right.
  const data = JSON.parse(JSON.stringify(RUN));
  data.devices.d1 = { name: 'Waschmaschine Küche' };
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['open_panel'] }, data);
  expect(await clickOpenPanel(page)).toEqual(['/ha-washdata?device=Waschmaschine%20K%C3%BCche']);
});

test('detail: a foreign integration\'s entry id is never used as the token', async ({ page }) => {
  // A card pointed at a template/third-party entity must not hand the panel an
  // entry id belonging to another integration - that resolves to nothing.
  const data = JSON.parse(JSON.stringify(RUN));
  data.entities['sensor.wm_state'].platform = 'template';
  data.devices.d1 = { name: 'Washing Machine', config_entries: ['other_entry'], primary_config_entry: 'other_entry' };
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['open_panel'] }, data);
  expect(await clickOpenPanel(page)).toEqual(['/ha-washdata?device=Washing%20Machine']);
});

test('tile: keyboard Enter opens more-info like a tap (audit UI-17)', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile' }, RUN);
  const got = await page.evaluate(() => {
    const card = (window as any).__card;
    const el = card.shadowRoot.querySelector('[role="button"]');
    if (!el) return { focusable: false, fired: null };
    let fired: string | null = null;
    card.addEventListener('hass-more-info', (ev: any) => { fired = ev.detail && ev.detail.entityId; });
    el.focus();
    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    return { focusable: el.tabIndex === 0, fired };
  });
  expect(got.focusable).toBe(true);
  expect(got.fired).toBe('sensor.wm_state');
});

test('tile: tap_action none leaves the card out of the tab order', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile', tap_action: { action: 'none' } }, RUN);
  const n = await page.evaluate(() => (window as any).__card.shadowRoot.querySelectorAll('[role="button"]').length);
  expect(n).toBe(0);
});

test('tile: an editor tap_action change rebuilds the keyboard binding', async ({ page }) => {
  // _attachGestures binds focus only at build time; setConfig must rebuild when
  // the tap action is switched on or off, or the card keeps the old behaviour.
  await mount(page, { entity: 'sensor.wm_state', layout: 'tile', tap_action: { action: 'none' } }, RUN);
  const count = () => page.evaluate(() => (window as any).__card.shadowRoot.querySelectorAll('[role="button"]').length);
  expect(await count()).toBe(0);
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.wm_state', layout: 'tile', tap_action: { action: 'more-info' } }));
  expect(await count()).toBe(1);
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.wm_state', layout: 'tile', tap_action: { action: 'none' } }));
  expect(await count()).toBe(0);
});

test('detail: Pause is disabled while the ended run waits for its label (PR #558 review)', async ({ page }) => {
  // Shown as Ending while the held end waits; the Pause entity is unavailable
  // there, so the card offered a button that paused nothing.
  const data = withState('ending');
  (data as any).states['sensor.wm_state'].attributes.end_label_pending = true;
  const pauseOff = async () => page.evaluate(() =>
    (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="pause"]').hasAttribute('disabled'));
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['pause'] }, data);
  expect(await pauseOff()).toBe(true);
  // A live Ending keeps it.
  delete (data as any).states['sensor.wm_state'].attributes.end_label_pending;
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['pause'] }, data);
  expect(await pauseOff()).toBe(false);
});

test('detail: button titles follow the catalogue once it loads (PR #558 review)', async ({ page }) => {
  // Built before the German catalogue arrived, the titles stayed English until
  // the shell was rebuilt.
  const data = JSON.parse(JSON.stringify(RUN));
  data.language = 'de';
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', buttons: ['pause', 'terminate'] }, data);
  await expect.poll(async () => page.evaluate(() =>
    (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="pause"]').title)).toBe('Pausieren');
  const t = await page.evaluate(() =>
    (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="terminate"]').title);
  expect(t).toBe('Abschließen');
});

test('detail: a missing primary entity disables the controls (PR #558 review)', async ({ page }) => {
  // Rebound to a device whose state is missing, the kept shell left Pause and
  // Finish enabled: a press reached the new device's buttons under "Entity not found".
  const cfg = { entity: 'sensor.wm_state', layout: 'detail', buttons: ['pause', 'terminate'] };
  await mount(page, cfg, RUN);
  const off = async () => page.evaluate(() => {
    const sr = (window as any).__card.shadowRoot;
    return ['pause', 'terminate'].map((b) => sr.querySelector(`.wd-act[data-btn="${b}"]`).hasAttribute('disabled'));
  });
  expect(await off()).toEqual([false, false]);
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.gone', layout: 'detail', buttons: ['pause', 'terminate'] }));
  await expect(page.locator('ha-washdata-card').locator('#title')).toContainText('Entity not found');
  expect(await off()).toEqual([true, true]);
  // Back on a present device: the normal update enables them again.
  await page.evaluate((c: any) => (window as any).__card.setConfig(c), cfg);
  await expect.poll(off).toEqual([false, false]);
});

test('detail: the program select comes back with its entity (PR #558 review)', async ({ page }) => {
  // The missing-entity branch disabled the select, and the recovery path refreshed
  // its options but never enabled it again.
  const cfg = { entity: 'sensor.wm_state', layout: 'detail', buttons: ['program'] };
  await mount(page, cfg, RUN);
  const off = async () => page.evaluate(() =>
    (window as any).__card.shadowRoot.getElementById('prog-select').hasAttribute('disabled'));
  expect(await off()).toBe(false);
  await page.evaluate(() => (window as any).__card.setConfig({ entity: 'sensor.gone', layout: 'detail', buttons: ['program'] }));
  await expect(page.locator('ha-washdata-card').locator('#title')).toContainText('Entity not found');
  expect(await off()).toBe(true);
  await page.evaluate((c: any) => (window as any).__card.setConfig(c), cfg);
  await expect.poll(off).toBe(false);
});

// ── #580: the door chip ──────────────────────────────────────────────────────
// The state sensor names the configured door sensor in `door_entity`; the detail
// card shows a chip from that entity's state, unless show_door is false.

function withDoor(state: string): Record<string, unknown> {
  const clone = JSON.parse(JSON.stringify(RUN));
  clone.states['sensor.wm_state'].attributes.door_entity = 'binary_sensor.wm_door';
  clone.states['binary_sensor.wm_door'] = { state, attributes: {} };
  return clone;
}

async function chips(page: any): Promise<string[]> {
  return page.evaluate(() => {
    const meta = (window as any).__card.shadowRoot.getElementById('meta');
    return meta ? Array.from(meta.querySelectorAll('.chip')).map((c: any) => c.textContent) : [];
  });
}

test('#580: detail shows a door chip from the state sensor\'s door_entity', async ({ page }) => {
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail' }, withDoor('on'));
  expect(await chips(page)).toContain('Door open');
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail' }, withDoor('off'));
  expect(await chips(page)).toContain('Door closed');
  // Unavailable, no door sensor, or show_door off: no door chip.
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail' }, withDoor('unavailable'));
  expect((await chips(page)).filter((c) => c.startsWith('Door'))).toEqual([]);
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail' }, RUN);
  expect((await chips(page)).filter((c) => c.startsWith('Door'))).toEqual([]);
  await mount(page, { entity: 'sensor.wm_state', layout: 'detail', show_door: false }, withDoor('on'));
  expect(await chips(page)).not.toContain('Door open');
  // The editor offers it on Detail, on by default.
  await page.evaluate(
    ({ c, d }: any) => (window as any).__mountEditor(c, d),
    { c: { entity: 'sensor.wm_state', layout: 'detail' }, d: RUN },
  );
  const ed = await page.evaluate(() => {
    const f = (window as any).__editor._form;
    return { names: f.schema.map((s: any) => s.name), value: f.data.show_door };
  });
  expect(ed.names).toContain('show_door');
  expect(ed.value).toBe(true);
});
