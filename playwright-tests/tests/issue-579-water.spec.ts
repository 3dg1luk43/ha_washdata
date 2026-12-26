/**
 * #579: water per cycle. Read only and out of the way until a water entity is set:
 * Settings shows the Water group in Advanced (in Basic once an entity is set), and
 * the meter's dependent fields only while a meter is set; Status, History, the
 * cycle inspector, Profiles and the card show water only when there is some.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab } from '../helpers/panel';
import { options, cycles, profiles } from '../helpers/ws-handlers';
import deviceRunning from '../fixtures/mock-data/device-running.json';
import deviceIdle from '../fixtures/mock-data/device-idle.json';

// The water side of the mocks (#579): the get_devices `water` block, the entities it
// names, price candidates, per-cycle fields (merged into cycles.json by id) and
// per-profile statistics (merged into profiles.json by name). Inline rather than a
// fixture file: tests/test_e2e_mock_contract.py checks each fixture file against
// one WS command, and these are fragments merged into existing payloads.
const water: Record<string, any> = {
  device_water: {
    meter_entity: 'sensor.house_water',
    flow_entity: 'sensor.house_water_flow',
    meter_factor: 1000.0,
    flow_factor: 1.0,
    meter_unit: 'm³',
    flow_unit: 'L/min',
    start_l: 1234500.0
  },
  states: {
    'sensor.house_water': {
      entity_id: 'sensor.house_water',
      state: '1234.523',
      attributes: {
        unit_of_measurement: 'm³',
        device_class: 'water',
        state_class: 'total_increasing'
      }
    },
    'sensor.house_water_flow': {
      entity_id: 'sensor.house_water_flow',
      state: '12.4',
      attributes: {
        unit_of_measurement: 'L/min'
      }
    }
  },
  cycle_water: {
    'cyc-001': {
      water_l: 47.4,
      water_status: 'ok',
      water_scope: 'household',
      water_price: 4.0,
      water_cost: 0.1896
    },
    'cyc-002': {
      water_status: 'reset',
      water_scope: 'household'
    },
    'cyc-005': {
      water_l: 52.1,
      water_status: 'ok',
      water_scope: 'appliance'
    },
    'cyc-004': {
      water_l: 900.0,
      water_status: 'implausible',
      water_scope: 'household'
    }
  },
  profile_water: {
    'Cotton 40°C': {
      water_n: 2,
      avg_water_l: 49.7,
      min_water_l: 47.4,
      max_water_l: 52.1,
      total_water_l: 99.4,
      avg_water_cost: 0.19
    }
  },
  price_states: {
    'sensor.water_tariff': {
      entity_id: 'sensor.water_tariff',
      state: '4.1',
      attributes: {
        unit_of_measurement: 'EUR/m³'
      }
    },
    'sensor.spot_tariff': {
      entity_id: 'sensor.spot_tariff',
      state: '0.37',
      attributes: {
        unit_of_measurement: 'EUR/kWh'
      }
    },
    'sensor.tank_volume': {
      entity_id: 'sensor.tank_volume',
      state: '120',
      attributes: {
        unit_of_measurement: 'L',
        device_class: 'volume_storage'
      }
    },
    'sensor.rain_total': {
      entity_id: 'sensor.rain_total',
      state: '8',
      attributes: {
        unit_of_measurement: 'm³'
      }
    }
  }
};

const clone = <T>(o: T): T => JSON.parse(JSON.stringify(o));

function devicesWithWater(base: any, w: unknown = water.device_water): any {
  const d = clone(base);
  d.devices[0].water = w;
  return d;
}

function cyclesWithWater(): any {
  const c = clone(cycles) as any;
  for (const cyc of c.cycles) Object.assign(cyc, (water.cycle_water as any)[cyc.id] || {});
  return c;
}

// get_cycle_power_data answers with the cycle's own water fields, as the backend does.
async function cycleDetailWithWater(page: any): Promise<void> {
  await page.evaluate((byId: any) => {
    const base = (window as any).__ws_handlers['ha_washdata/get_cycle_power_data'];
    (window as any).__set_handler('ha_washdata/get_cycle_power_data',
      (msg: any) => ({ ...base, cycle_id: msg.cycle_id, ...(byId[msg.cycle_id] || {}) }));
  }, water.cycle_water);
}

function profilesWithWater(): any {
  const p = clone(profiles) as any;
  for (const prof of p.profiles) Object.assign(prof, (water.profile_water as any)[prof.name] || {});
  return p;
}

test.describe('panel', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
  });

  // ── Settings ────────────────────────────────────────────────────────────────

  const groupHead = (page: any) => page.locator('#wd-settings-form .wd-subhead', { hasText: /^Water$/ });

  test('Basic hides the Water group while no water entity is set; Advanced shows it', async ({ page }) => {
    await bootPanel(page, {}, { states: water.states });
    await clickTab(page, 'settings');
    await expect(page.locator('input[data-opt="power_sensor"]')).toBeVisible({ timeout: 8_000 });
    await expect(groupHead(page)).toHaveCount(0);
    await expect(page.locator('[data-opt="water_meter_entity"]')).toHaveCount(0);

    await page.locator('.wd-mode-switch .wd-toggle-track').first().click();
    await expect(page.locator('#wd-settings-level-chk')).toBeChecked();
    await expect(groupHead(page)).toHaveCount(1);
    await expect(page.locator('input[data-opt="water_meter_entity"]')).toBeVisible();
    await expect(page.locator('input[data-opt="water_flow_entity"]')).toBeVisible();
  });

  test('picking a meter re-renders the form with its dependent fields, keeping edits', async ({ page }) => {
    await bootPanel(page, {}, { states: water.states }, { settingsLevel: 'advanced' });
    await clickTab(page, 'settings');
    const meter = page.locator('input[data-opt="water_meter_entity"]');
    await expect(meter).toBeVisible({ timeout: 8_000 });
    const deps = ['water_meter_dedicated', 'water_price_entity', 'water_price_static'];
    for (const k of deps) await expect(page.locator(`[data-opt="${k}"]`)).toHaveCount(0);
    // An unsaved edit elsewhere survives the re-render the pick makes.
    await page.locator('input[data-opt="name"]').fill('Edited Washer');

    // Pick the meter from the entity list.
    await meter.click();
    await meter.fill('house_water');
    const item = page.locator('.wd-combo:has(input[data-opt="water_meter_entity"]) .wd-combo-item[data-val="sensor.house_water"]');
    await expect(item).toHaveCount(1, { timeout: 8_000 });
    await item.dispatchEvent('mousedown');
    await expect(meter).toHaveValue('sensor.house_water');
    await expect(page.locator('input[data-opt="water_price_entity"]')).toBeVisible();
    await expect(page.locator('input[data-opt="water_price_static"]')).toBeVisible();
    await expect(page.locator('.wd-switch-text', { hasText: 'Meter Measures Only This Appliance' })).toBeVisible();
    await expect(page.locator('.wd-field[data-field="water_price_static"] label')).toHaveText('Static Water Price (per m³)');
    await expect(page.locator('input[data-opt="name"]')).toHaveValue('Edited Washer');

    // Saving sends the meter; the untouched dependents are no edit.
    await page.locator('#wd-settings-save').click();
    await expect.poll(async () => page.evaluate(() => (window as any).__get_calls('ha_washdata/set_options').length)).toBe(1);
    const sent = await page.evaluate(() => (window as any).__get_calls('ha_washdata/set_options')[0].options);
    expect(sent.water_meter_entity).toBe('sensor.house_water');
    expect(sent.name).toBe('Edited Washer');
    expect(sent).not.toHaveProperty('water_price_static');
    expect(sent).not.toHaveProperty('water_meter_dedicated');
  });

  test('clearing the meter hides the dependent fields again', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_options': { options: { ...options, water_meter_entity: 'sensor.house_water', water_price_static: 3.2 } },
    }, { states: water.states }, { settingsLevel: 'advanced' });
    await clickTab(page, 'settings');
    const price = page.locator('input[data-opt="water_price_static"]');
    await expect(price).toBeVisible({ timeout: 8_000 });
    await expect(price).toHaveValue('3.2');
    const meter = page.locator('input[data-opt="water_meter_entity"]');
    await meter.fill('');
    await meter.dispatchEvent('change');
    await expect(price).toHaveCount(0);
    await expect(page.locator('input[data-opt="water_price_entity"]')).toHaveCount(0);
    await expect(meter).toHaveValue('');
    // Not rendered, not sent: the stored price stays.
    await page.locator('#wd-settings-save').click();
    await expect.poll(async () => page.evaluate(() => (window as any).__get_calls('ha_washdata/set_options').length)).toBe(1);
    const sent = await page.evaluate(() => (window as any).__get_calls('ha_washdata/set_options')[0].options);
    expect(sent.water_meter_entity).toBeNull();
    expect(sent).not.toHaveProperty('water_price_static');
  });

  test('a blank static price is sent as null, a ticked switch as a boolean', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_options': { options: { ...options, water_meter_entity: 'sensor.house_water', water_price_static: 3.2 } },
    }, { states: water.states }, { settingsLevel: 'advanced' });
    await clickTab(page, 'settings');
    const price = page.locator('input[data-opt="water_price_static"]');
    await expect(price).toBeVisible({ timeout: 8_000 });
    await price.fill('');
    await page.locator('.wd-switch-lbl', { hasText: 'Meter Measures Only This Appliance' }).click();
    await page.locator('#wd-settings-save').click();
    await expect.poll(async () => page.evaluate(() => (window as any).__get_calls('ha_washdata/set_options').length)).toBe(1);
    const sent = await page.evaluate(() => (window as any).__get_calls('ha_washdata/set_options')[0].options);
    expect(sent.water_price_static).toBeNull();
    expect(sent.water_meter_dedicated).toBe(true);
  });

  test('the water price picker offers prices only, and flags the meter as a conflict', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_options': { options: { ...options, water_meter_entity: 'sensor.house_water', water_flow_entity: 'sensor.house_water_flow' } },
    }, { states: { ...water.states, ...water.price_states } }, { settingsLevel: 'advanced' });
    await clickTab(page, 'settings');
    const inp = page.locator('input[data-opt="water_price_entity"]');
    await expect(inp).toBeVisible({ timeout: 8_000 });
    await inp.click();
    await inp.fill('sensor.');
    const drop = page.locator('.wd-combo:has(input[data-opt="water_price_entity"]) .wd-combo-drop');
    await expect(drop.locator('.wd-combo-item[data-val="sensor.water_tariff"]')).toHaveCount(1, { timeout: 8_000 });
    for (const id of ['sensor.house_water', 'sensor.house_water_flow', 'sensor.spot_tariff', 'sensor.tank_volume', 'sensor.rain_total']) {
      await expect(drop.locator(`.wd-combo-item[data-val="${id}"]`)).toHaveCount(0);
    }
    // Typed anyway: a conflict that names the meter.
    await inp.fill('sensor.house_water');
    const err = page.locator('[data-cerr="water_price_entity"]');
    await expect(err).toBeVisible();
    await expect(err).toContainText('This is the Water Meter Entity, not a price.');
    await inp.fill('sensor.rain_total');
    await expect(err).toContainText('This entity reads in m³, not a price per volume');
    await inp.fill('sensor.water_tariff');
    await expect(err).toBeHidden();
  });

  test('a saved water entity shows the Water group in Basic, US units price per gal', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_options': { options: { ...options, water_flow_entity: 'sensor.house_water_flow' } },
    }, {
      states: water.states,
      config: { currency: 'USD', unit_system: { temperature: '°F', length: 'mi', volume: 'gal' } },
    });
    await clickTab(page, 'settings');
    await expect(page.locator('#wd-settings-level-chk')).not.toBeChecked({ timeout: 8_000 });
    await expect(groupHead(page)).toHaveCount(1);
    await expect(page.locator('input[data-opt="water_flow_entity"]')).toHaveValue('sensor.house_water_flow');
    await expect(page.locator('input[data-opt="water_meter_entity"]')).toBeVisible();
    // No meter yet: its price stays hidden until one is entered.
    await expect(page.locator('input[data-opt="water_price_static"]')).toHaveCount(0);
    const meter = page.locator('input[data-opt="water_meter_entity"]');
    await meter.fill('sensor.house_water');
    await meter.dispatchEvent('change');
    await expect(page.locator('.wd-field[data-field="water_price_static"] label')).toHaveText('Static Water Price (per gal)');
  });

  // ── Status ──────────────────────────────────────────────────────────────────

  test('the status card shows live flow and litres so far while a cycle runs', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': devicesWithWater(deviceRunning) }, { states: clone(water.states) });
    const tile = page.locator('[data-water-tile]');
    await expect(tile).toBeVisible({ timeout: 8_000 });
    await expect(tile.locator('.wd-stat-val')).toHaveText('12.4 L/min · 23 L so far');
    await expect(tile.locator('.wd-stat-lbl')).toHaveText('Water');

    // A part without a numeric state drops out; with neither, no tile.
    const setState = (id: string, s: string) => page.evaluate(([i, v]) => {
      const el = document.querySelector('ha-washdata-panel') as any;
      el._hass.states[i].state = v;
      el._render();
    }, [id, s]);
    await setState('sensor.house_water_flow', 'unavailable');
    await expect(tile.locator('.wd-stat-val')).toHaveText('23 L so far');
    await setState('sensor.house_water', 'unknown');
    await expect(page.locator('[data-water-tile]')).toHaveCount(0);
  });

  test('a unit the factor was not made for, or a meter below its start, shows nothing', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': devicesWithWater(deviceRunning) }, { states: clone(water.states) });
    const val = page.locator('[data-water-tile] .wd-stat-val');
    await expect(val).toHaveText('12.4 L/min · 23 L so far', { timeout: 8_000 });
    const patch = (id: string, state: string, unit: string) => page.evaluate(([i, s, u]) => {
      const el = document.querySelector('ha-washdata-panel') as any;
      el._hass.states[i].state = s;
      el._hass.states[i].attributes.unit_of_measurement = u;
      el._render();
    }, [id, state, unit]);
    // The flow sensor now reads L/h: its L/min factor no longer applies.
    await patch('sensor.house_water_flow', '744', 'L/h');
    await expect(val).toHaveText('23 L so far');
    // The meter went back below the cycle's start reading (reset or replaced).
    await patch('sensor.house_water_flow', '12.4', 'L/min');
    await patch('sensor.house_water', '1234.4', 'm³');
    await expect(val).toHaveText('12.4 L/min');
  });

  test('the status tile reads in gallons on US units, and not at all when idle', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': devicesWithWater(deviceRunning) }, {
      states: clone(water.states),
      config: { currency: 'USD', unit_system: { temperature: '°F', length: 'mi', volume: 'gal' } },
    });
    await expect(page.locator('[data-water-tile] .wd-stat-val')).toHaveText('3.3 gal/min · 6 gal so far', { timeout: 8_000 });

    await bootPanel(page, { 'ha_washdata/get_devices': devicesWithWater(deviceIdle) }, { states: clone(water.states) });
    await expect(page.locator('.wd-stat').first()).toBeVisible({ timeout: 8_000 });
    await expect(page.locator('[data-water-tile]')).toHaveCount(0);
  });

  test('no water tile without a water block', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': deviceRunning }, { states: clone(water.states) });
    await expect(page.locator('.wd-stat').first()).toBeVisible({ timeout: 8_000 });
    await expect(page.locator('[data-water-tile]')).toHaveCount(0);
  });

  // ── History and the cycle inspector ─────────────────────────────────────────

  test('History has a Water column only when a cycle has water', async ({ page }) => {
    await bootPanel(page);
    await clickTab(page, 'history');
    await expect(page.locator('tr[data-cid]').first()).toBeVisible({ timeout: 8_000 });
    await expect(page.locator('th[data-sortcol="water"]')).toHaveCount(0);
    await expect(page.locator('[data-water-cell]')).toHaveCount(0);

    await bootPanel(page, { 'ha_washdata/get_device_cycles': cyclesWithWater() });
    await clickTab(page, 'history');
    await expect(page.locator('th[data-sortcol="water"]')).toHaveCount(1, { timeout: 8_000 });
    const cell = (id: string) => page.locator(`tr[data-cid="${id}"] [data-water-cell]`);
    await expect(cell('cyc-001')).toHaveText('47.4 L');
    const tip = await cell('cyc-001').locator('span').getAttribute('title');
    expect(tip).toContain('Water cost: €0.19');
    expect(tip).toContain('Household water used during the cycle (shared meter)');
    // A dedicated meter: no household note, and no cost without a price.
    await expect(cell('cyc-005')).toHaveText('52.1 L');
    await expect(cell('cyc-005').locator('span')).toHaveCount(0);
    // A reset meter: "-" with the reason; a cycle without water fields: "-".
    await expect(cell('cyc-002')).toHaveText('-');
    await expect(cell('cyc-002').locator('[data-water-na]')).toHaveAttribute('title', 'The meter was reset during the cycle');
    await expect(cell('cyc-003')).toHaveText('-');
    // Not ok with a raw difference: still "-", never the raw figure.
    await expect(cell('cyc-004')).toHaveText('-');
    await expect(cell('cyc-004').locator('[data-water-na]')).toHaveAttribute('title', 'Too much water for one cycle: a wrong unit or meter?');

    // Sortable like cost: ascending puts the cycles without water first.
    await page.locator('th[data-sortcol="water"]').click();
    await page.locator('th[data-sortcol="water"]').click();
    await expect(page.locator('tr[data-cid]').first()).toHaveAttribute('data-cid', 'cyc-005');
  });

  test('the cycle inspector shows the household water and its cost', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_device_cycles': cyclesWithWater() });
    await cycleDetailWithWater(page);
    await clickTab(page, 'history');
    await page.locator('tr[data-cid="cyc-001"]').click();
    const kv = page.locator('.wd-modal [data-cyc-water]');
    await expect(kv).toBeVisible({ timeout: 8_000 });
    await expect(kv.locator('.wd-kv-val')).toHaveText('47.4 L · €0.19');
    await expect(kv.locator('.wd-kv-lbl').first()).toHaveText('Household water during this cycle');
  });

  test('the cycle inspector names a dedicated meter Water and explains a missing figure', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_device_cycles': cyclesWithWater() });
    await cycleDetailWithWater(page);
    await clickTab(page, 'history');
    await page.locator('tr[data-cid="cyc-005"]').click();
    const kv = page.locator('.wd-modal [data-cyc-water]');
    await expect(kv.locator('.wd-kv-val')).toHaveText('52.1 L', { timeout: 8_000 });
    await expect(kv.locator('.wd-kv-lbl').first()).toHaveText('Water');
    await page.locator('.wd-modal [data-maction="cancel"]').first().click();

    await page.locator('tr[data-cid="cyc-002"]').click();
    await expect(kv.locator('.wd-kv-val')).toHaveText('Unavailable', { timeout: 8_000 });
    await expect(kv.locator('[data-water-reason]')).toHaveText('The meter was reset during the cycle');
    await page.locator('.wd-modal [data-maction="cancel"]').first().click();

    // Not ok but with a raw difference: only a muted note beside the reason.
    await page.locator('tr[data-cid="cyc-004"]').click();
    await expect(kv.locator('.wd-kv-val')).toHaveText('Unavailable', { timeout: 8_000 });
    await expect(kv.locator('[data-water-reason]')).toHaveText('Too much water for one cycle: a wrong unit or meter? (meter difference 900.0 L, not counted)');
    await page.locator('.wd-modal [data-maction="cancel"]').first().click();

    await page.locator('tr[data-cid="cyc-003"]').click();
    await expect(page.locator('.wd-modal .wd-kv-item').first()).toBeVisible({ timeout: 8_000 });
    await expect(kv).toHaveCount(0);
  });

  // ── Profiles ────────────────────────────────────────────────────────────────

  test('a profile card and its Overview show the water per cycle', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_profiles': profilesWithWater() });
    await clickTab(page, 'profiles');
    const cotton = page.locator('.wd-profile-card').filter({ hasText: 'Cotton 40°C' });
    await expect(cotton.locator('[data-prof-water]')).toHaveText('50 L/cycle', { timeout: 8_000 });
    await expect(page.locator('.wd-profile-card').filter({ hasText: 'Eco 60°C' }).locator('[data-prof-water]')).toHaveCount(0);

    await cotton.click();
    const tile = page.locator('.wd-modal [data-prof-water-stats]');
    await expect(tile).toBeVisible({ timeout: 8_000 });
    await expect(tile.locator('.wd-sg-main')).toHaveText('49.7 Lavg');
    await expect(tile.locator('.wd-sg-sub')).toContainText('min 47.4 L · max 52.1 L · total 99 L');
    await expect(tile.locator('.wd-sg-sub')).toContainText('Avg cost €0.19');
  });

  test('no water on a profile without water readings', async ({ page }) => {
    await bootPanel(page);
    await clickTab(page, 'profiles');
    await expect(page.locator('.wd-profile-card').first()).toBeVisible({ timeout: 8_000 });
    await expect(page.locator('[data-prof-water]')).toHaveCount(0);
    await page.locator('.wd-profile-card').filter({ hasText: 'Cotton 40°C' }).click();
    await expect(page.locator('.wd-modal .wd-sg').first()).toBeVisible({ timeout: 8_000 });
    await expect(page.locator('[data-prof-water-stats]')).toHaveCount(0);
  });
});

// ── Card ────────────────────────────────────────────────────────────────────
// The state sensor names the water entities and their factors; the detail card
// shows the same live text as the status tile, unless show_water is false.

test.describe('card', () => {
  const CARD: Record<string, any> = {
    currency: 'EUR',
    states: {
      'sensor.wm_state': {
        state: 'running',
        attributes: {
          water_meter_entity: 'sensor.house_water', water_flow_entity: 'sensor.house_water_flow',
          water_meter_factor: 1000, water_flow_factor: 1, water_start_l: 1234500,
          water_meter_unit: 'm³', water_flow_unit: 'L/min',
        },
      },
      ...clone(water.states),
    },
    entities: { 'sensor.wm_state': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'washer_state' } },
    devices: { d1: { name: 'Washing Machine' } },
  };

  test.beforeEach(async ({ page }) => {
    await page.goto('/card.html');
    await page.waitForFunction(() => (window as any).__ready === true, { timeout: 10_000 });
  });

  const mount = (page: any, config: unknown, data: unknown) =>
    page.evaluate(({ c, d }: any) => (window as any).__mountCard(c, d), { c: config, d: data });
  const chips = (page: any): Promise<string[]> => page.evaluate(() => {
    const meta = (window as any).__card.shadowRoot.getElementById('meta');
    return meta ? Array.from(meta.querySelectorAll('.chip')).map((c: any) => c.textContent) : [];
  });
  const DETAIL = { entity: 'sensor.wm_state', layout: 'detail' };

  test('detail shows a water chip from the state sensor, show_water hides it', async ({ page }) => {
    await mount(page, DETAIL, CARD);
    expect(await chips(page)).toContain('12.4 L/min · 23 L so far');

    await mount(page, { ...DETAIL, show_water: false }, CARD);
    expect((await chips(page)).filter((c) => c.includes(' L'))).toEqual([]);

    // US units read in gallons.
    await mount(page, DETAIL, { ...CARD, unitSystem: { volume: 'gal' } });
    expect(await chips(page)).toContain('3.3 gal/min · 6 gal so far');

    // The flow sensor switched unit: its factor no longer applies.
    const relabelled = clone(CARD);
    relabelled.states['sensor.house_water_flow'].attributes.unit_of_measurement = 'L/h';
    await mount(page, DETAIL, relabelled);
    expect(await chips(page)).toContain('23 L so far');

    // Idle, or a state sensor without the attributes: no chip.
    const idle = clone(CARD);
    idle.states['sensor.wm_state'].state = 'off';
    await mount(page, DETAIL, idle);
    expect((await chips(page)).filter((c) => c.includes(' L'))).toEqual([]);
    const bare = clone(CARD);
    bare.states['sensor.wm_state'].attributes = {};
    await mount(page, DETAIL, bare);
    expect((await chips(page)).filter((c) => c.includes(' L'))).toEqual([]);
  });

  test('the editor offers show_water on Detail, on by default', async ({ page }) => {
    await page.evaluate(({ c, d }: any) => (window as any).__mountEditor(c, d), { c: DETAIL, d: CARD });
    const ed = await page.evaluate(() => {
      const f = (window as any).__editor._form;
      return { names: f.schema.map((s: any) => s.name), value: f.data.show_water };
    });
    expect(ed.names).toContain('show_water');
    expect(ed.value).toBe(true);
  });
});
