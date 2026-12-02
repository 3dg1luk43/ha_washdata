import { test, expect } from '@playwright/test';

// #544: the card's Maintenance layout lists the appliance's reminders from its
// maintenance-due binary sensor (found by device + translation_key from the state
// sensor), due ones by default or every task with its progress, and marks one done
// with a second tap through ha_washdata.mark_maintenance_done.
const SALT = { id: 'salt', name: 'Refill salt', cycles_since: 32, cycles_interval: 30, days_since: 20, days_interval: 0 };
const FILTER = { id: 'filter_clean', name: 'Clean the filter', cycles_since: 12, cycles_interval: 50, days_since: null, days_interval: 0 };

function device(due: any[], all: any[], withSensor = true): Record<string, unknown> {
  const states: Record<string, unknown> = {
    'sensor.dw_state': { state: 'off', attributes: {} },
  };
  const entities: Record<string, unknown> = {
    'sensor.dw_state': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'washer_state' },
  };
  if (withSensor) {
    states['binary_sensor.dw_maintenance_due'] = {
      state: due.length ? 'on' : 'off',
      attributes: { due_tasks: due, due_task_ids: due.map((t) => t.id), tasks: all },
    };
    entities['binary_sensor.dw_maintenance_due'] = { device_id: 'd1', platform: 'ha_washdata', translation_key: 'maintenance_due' };
  }
  return { states, entities, devices: { d1: { name: 'Dishwasher' } } };
}

const ALL = [{ ...SALT, due: true }, { ...FILTER, due: false }];

test.beforeEach(async ({ page }) => {
  await page.goto('/card.html');
  await page.waitForFunction(() => (window as any).__ready === true, { timeout: 10_000 });
});

async function mount(page: any, config: unknown, data: unknown) {
  await page.evaluate(({ c, d }: any) => (window as any).__mountCard(c, d), { c: config, d: data });
}

function shadow(page: any) {
  return page.locator('ha-washdata-card');
}

test('due tasks only, by default', async ({ page }) => {
  await mount(page, { entity: 'sensor.dw_state', layout: 'maintenance' }, device([SALT], ALL));
  const card = shadow(page);
  await expect(card.locator('.mrow')).toHaveCount(1);
  await expect(card.locator('.mrow .primary')).toHaveText('Refill salt');
  await expect(card.locator('.mrow .secondary')).toHaveText('32 / 30 cycles');
  await expect(card.locator('#mtitle')).toHaveText('Dishwasher');
});

test('every task with its progress', async ({ page }) => {
  await mount(page, { entity: 'sensor.dw_state', layout: 'maintenance', maintenance_show: 'all' }, device([SALT], ALL));
  const card = shadow(page);
  await expect(card.locator('.mrow')).toHaveCount(2);
  await expect(card.locator('.mrow.due')).toHaveCount(1);
  await expect(card.locator('.mrow').nth(1).locator('.secondary')).toHaveText('12 / 50 cycles');
});

test('Mark done needs a second tap, then calls the service', async ({ page }) => {
  await mount(page, { entity: 'sensor.dw_state', layout: 'maintenance' }, device([SALT], ALL));
  const btn = shadow(page).locator('button[data-task="salt"]');
  await btn.click();
  await expect(btn).toHaveText('Tap again to confirm');
  expect(await page.evaluate(() => (window as any).__svcCalls().length)).toBe(0);
  await btn.click();
  const calls = await page.evaluate(() => (window as any).__svcCalls());
  expect(calls).toEqual([
    { domain: 'ha_washdata', service: 'mark_maintenance_done', data: { device_id: 'd1', task_id: 'salt' }, target: undefined },
  ]);
});

test('Mark done can be turned off', async ({ page }) => {
  await mount(page, { entity: 'sensor.dw_state', layout: 'maintenance', maintenance_mark_done: false }, device([SALT], ALL));
  await expect(shadow(page).locator('button[data-task]')).toHaveCount(0);
});

test('empty states', async ({ page }) => {
  await mount(page, { entity: 'sensor.dw_state', layout: 'maintenance' }, device([], ALL));
  await expect(shadow(page).locator('#mempty')).toHaveText('No maintenance due.');
  await mount(page, { entity: 'sensor.dw_state', layout: 'maintenance' }, device([], []));
  await expect(shadow(page).locator('#mempty')).toHaveText('No reminders set.');
  await mount(page, { entity: 'sensor.dw_state', layout: 'maintenance' }, device([], [], false));
  await expect(shadow(page).locator('#mempty')).toHaveText('No maintenance reminders found for this appliance.');
});

test('the editor offers the layout and its own fields', async ({ page }) => {
  await page.evaluate(({ d }: any) => (window as any).__mountEditor({ entity: 'sensor.dw_state', layout: 'maintenance' }, d), { d: device([SALT], ALL) });
  const names = await page.evaluate(() => {
    const ed: any = (window as any).__editor;
    const form = ed.shadowRoot.querySelector('ha-form');
    return { schema: form.schema.map((f: any) => f.name), data: form.data };
  });
  expect(names.schema).toEqual(['layout', 'entity', 'title', 'maintenance_show', 'maintenance_mark_done']);
  expect(names.data).toMatchObject({ maintenance_show: 'due', maintenance_mark_done: true });
});
