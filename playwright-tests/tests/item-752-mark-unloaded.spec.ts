/**
 * Register item 752: Mark unloaded on the panel's status card and the Lovelace card.
 *
 * The button entity and the service existed, but neither surface offered the
 * confirmation. The panel shows it while a load waits (get_devices
 * unload_pending) and sends mark_unloaded; the card's optional "unload" button
 * presses the mark_unloaded button entity, which is available only then.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, assertWsCalled } from '../helpers/panel';
import deviceRunning from '../fixtures/mock-data/device-running.json';

function device(overrides: Record<string, unknown>) {
  return { devices: [{ ...deviceRunning.devices[0], ...overrides }] };
}

const unload = '[data-action="mark-unloaded"]';

test.describe('panel status card', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
  });

  test('a load waiting to be taken out offers Mark unloaded', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'off', sub_state: 'Off', unload_pending: true }),
      'ha_washdata/mark_unloaded': { ok: true },
    });
    await expect(page.locator(unload)).toBeVisible({ timeout: 5_000 });
    await expect(page.locator(unload)).toHaveText('Mark unloaded');
    await expect(page.locator('[data-action="terminate-cycle"]')).toHaveCount(0);
    await page.locator(unload).click();
    const calls = await assertWsCalled(page, 'ha_washdata/mark_unloaded');
    expect(calls[0]).toMatchObject({ entry_id: deviceRunning.devices[0].entry_id });
  });

  test('Mark unloaded names the load its button was shown for; a newer one is refused (PR #558 review)', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'off', sub_state: 'Off', unload_pending: true, unload_episode: 1765800000 }),
      'ha_washdata/mark_unloaded': { ok: false, error: 'episode_changed' },
    });
    await expect(page.locator(unload)).toHaveAttribute('data-unload-episode', '1765800000', { timeout: 5_000 });
    // A poll that already names the next load, not yet rendered.
    await page.evaluate(() => {
      const el: any = document.querySelector('ha-washdata-panel');
      el._devices[el._selIdx] = { ...el._devices[el._selIdx], unload_episode: 1765900000 };
    });
    await page.locator(unload).click();
    const calls = await assertWsCalled(page, 'ha_washdata/mark_unloaded');
    expect(calls[0]).toMatchObject({ episode: 1765800000 });
    await expect(page.locator('ha-washdata-panel')).toContainText('That load is no longer waiting');
    await expect(page.locator('ha-washdata-panel')).not.toContainText('Marked as unloaded');
  });

  test('nothing waiting offers no Mark unloaded', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': device({ detector_state: 'off', sub_state: 'Off' }) });
    await expect(page.locator('.wd-badge').first()).toBeVisible({ timeout: 5_000 });
    await expect(page.locator(unload)).toHaveCount(0);
  });
});

const CARD: Record<string, any> = {
  currency: 'EUR',
  states: {
    'sensor.wm_state': { state: 'clean', attributes: {} },
    'button.wm_unloaded': { state: 'unknown', attributes: {} },
  },
  entities: {
    'sensor.wm_state': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'washer_state' },
    'button.wm_unloaded': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'mark_unloaded' },
  },
  devices: { d1: { name: 'Washing Machine' } },
};

test.describe('Lovelace card', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/card.html');
    await page.waitForFunction(() => (window as any).__ready === true, { timeout: 10_000 });
  });

  async function mount(page: any, data: unknown) {
    await page.evaluate(
      ({ c, d }: any) => (window as any).__mountCard(c, d),
      { c: { entity: 'sensor.wm_state', layout: 'detail', buttons: ['unload'] }, d: data },
    );
  }

  test('Mark unloaded presses its button while a load waits', async ({ page }) => {
    await mount(page, CARD);
    const info = await page.evaluate(() => {
      const b = (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="unload"]');
      return { title: b.title, icon: b.querySelector('ha-icon').getAttribute('icon'), disabled: b.hasAttribute('disabled') };
    });
    expect(info).toEqual({ title: 'Mark unloaded', icon: 'mdi:basket-check-outline', disabled: false });
    await page.evaluate(() => (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="unload"]').click());
    const pressed = await page.evaluate(() =>
      (window as any).__svcCalls().filter((c: any) => c.domain === 'button' && c.service === 'press').map((c: any) => c.data.entity_id),
    );
    expect(pressed).toEqual(['button.wm_unloaded']);
  });

  test('Mark unloaded is greyed out when nothing waits', async ({ page }) => {
    const idle = JSON.parse(JSON.stringify(CARD));
    idle.states['sensor.wm_state'].state = 'off';
    idle.states['button.wm_unloaded'].state = 'unavailable';
    await mount(page, idle);
    const disabled = await page.evaluate(() =>
      (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="unload"]').hasAttribute('disabled'),
    );
    expect(disabled).toBe(true);
  });
});
