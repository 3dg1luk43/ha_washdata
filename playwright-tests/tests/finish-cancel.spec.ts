/**
 * Register item 753: Finish ("it finished, WashData missed it") and Cancel
 * ("I stopped it early") on the panel's status card and the Lovelace card.
 *
 * Finish keeps the terminate_cycle WS command and the force_end_cycle button;
 * Cancel is the new cancel_cycle command and cancel_cycle button. Cancel is not
 * offered during an anti-crease watch, which it never ends.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, getModal, assertWsCalled, assertWsNotCalled } from '../helpers/panel';
import deviceRunning from '../fixtures/mock-data/device-running.json';

function device(overrides: Record<string, unknown>) {
  return { devices: [{ ...deviceRunning.devices[0], ...overrides }] };
}

const finish = '[data-action="terminate-cycle"]';
const cancel = '[data-action="cancel-cycle"]';

test.describe('panel status card', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
  });

  test('a running cycle offers Finish and Cancel', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': device({ detector_state: 'running' }) });
    await expect(page.locator(finish)).toBeVisible({ timeout: 5_000 });
    await expect(page.locator(finish)).toHaveText('Finish');
    await expect(page.locator(cancel)).toBeVisible();
    await expect(page.locator(cancel)).toHaveText('Cancel');
  });

  test('Finish confirms, then sends terminate_cycle', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running' }),
      'ha_washdata/terminate_cycle': { ok: true },
    });
    await page.locator(finish).click();
    const modal = getModal(page);
    await expect(modal).toContainText('Finish Cycle');
    await expect(modal).toContainText('finish notification');
    await modal.locator('[data-maction="ok"]').click();
    await assertWsCalled(page, 'ha_washdata/terminate_cycle');
    await assertWsNotCalled(page, 'ha_washdata/cancel_cycle');
  });

  for (const [outcome, text] of [
    ['finished', 'Cycle finished'],
    ['stopped', 'Cycle ended by hand'],
    ['recording', 'Recording stopped'],
  ] as const) {
    test(`Finish says what it did: ${outcome} (PR #558 review)`, async ({ page }) => {
      // A press while the appliance still drew power is a hand end, not a
      // finished run; it read "Cycle finished" all the same.
      await bootPanel(page, {
        'ha_washdata/get_devices': device({ detector_state: 'running' }),
        'ha_washdata/terminate_cycle': { ok: true, outcome },
      });
      await page.locator(finish).click();
      await getModal(page).locator('[data-maction="ok"]').click();
      const toast = await page.waitForFunction(() => {
        const el = document.querySelector('ha-washdata-panel') as any;
        return el && el._toast ? el._toast.msg || el._toast.text || JSON.stringify(el._toast) : null;
      }, null, { timeout: 5_000 });
      const msg = String(await toast.jsonValue());
      expect(msg).toContain(text);
      if (outcome !== 'finished') expect(msg).not.toContain('Cycle finished');
    });
  }

  test('Cancel on a start still being confirmed does not promise a saved record', async ({ page }) => {
    // PR #558 review round 12: a Starting probe is dropped, not saved as interrupted.
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'starting' }),
      'ha_washdata/cancel_cycle': { ok: true },
    });
    await page.locator(cancel).click();
    const modal = getModal(page);
    await expect(modal).toContainText('Nothing is saved');
    await expect(modal).not.toContainText('saved as interrupted');
  });

  test('Cancel confirms, then sends cancel_cycle', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running' }),
      'ha_washdata/cancel_cycle': { ok: true },
    });
    await page.locator(cancel).click();
    const modal = getModal(page);
    await expect(modal).toContainText('ends as interrupted');
    // The dismiss button is not a second "Cancel" beside the confirming one.
    await expect(modal.locator('[data-maction="cancel"]')).toHaveText('Keep Cycle');
    await expect(modal.locator('[data-maction="ok"]')).toHaveText('Cancel Cycle');
    await modal.locator('[data-maction="ok"]').click();
    const calls = await assertWsCalled(page, 'ha_washdata/cancel_cycle');
    expect(calls[0]).toMatchObject({ entry_id: deviceRunning.devices[0].entry_id });
    await assertWsNotCalled(page, 'ha_washdata/terminate_cycle');
  });

  test('Cancel that only stopped a recording says so (PR #558 review)', async ({ page }) => {
    // An idle appliance only recording: the recording is stopped and kept, no
    // cycle is cancelled; it read "Cycle cancelled" all the same.
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running' }),
      'ha_washdata/cancel_cycle': { ok: true, outcome: 'recording' },
    });
    await page.locator(cancel).click();
    await getModal(page).locator('[data-maction="ok"]').click();
    await assertWsCalled(page, 'ha_washdata/cancel_cycle');
    await expect(page.locator('ha-washdata-panel')).toContainText('Recording stopped');
    await expect(page.locator('ha-washdata-panel')).not.toContainText('Cycle cancelled');
  });

  test('Finish on a run that already ended says nothing was finished (PR #558 review)', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running' }),
      'ha_washdata/terminate_cycle': { ok: false },
    });
    await page.locator(finish).click();
    await getModal(page).locator('[data-maction="ok"]').click();
    await assertWsCalled(page, 'ha_washdata/terminate_cycle');
    await expect(page.locator('ha-washdata-panel')).toContainText('Nothing was finished');
    await expect(page.locator('ha-washdata-panel')).not.toContainText('Cycle finished');
  });

  test('Cancel names the cycle it was opened on; a changed cycle is refused (PR #558 review)', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running' }),
      'ha_washdata/get_power_history': { cycle_active: true, cycle_elapsed_s: 60, live: [[0, 300], [60, 320]], raw: [], restart_gaps: [], cycle_token: 'cycle-a' },
      'ha_washdata/cancel_cycle': { ok: false, error: 'cycle_changed' },
    });
    await page.waitForFunction(() => {
      const el: any = document.querySelector('ha-washdata-panel');
      return !!(el && el._powerData && el._powerData.cycle_token === 'cycle-a');
    });
    await page.locator(cancel).click();
    await getModal(page).locator('[data-maction="ok"]').click();
    const calls = await assertWsCalled(page, 'ha_washdata/cancel_cycle');
    expect(calls[0]).toMatchObject({ cycle_token: 'cycle-a' });
    await expect(page.locator('ha-washdata-panel')).toContainText('That cycle has already ended');
  });

  test('Cancel names the cycle from the device row when the chart read failed (PR #558 review)', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running', cycle_token: 'cycle-row' }),
      'ha_washdata/get_power_history': { cycle_active: false, cycle_elapsed_s: 0, live: [], raw: [], restart_gaps: [] },
      'ha_washdata/cancel_cycle': { ok: true },
    });
    await page.locator(cancel).click();
    await getModal(page).locator('[data-maction="ok"]').click();
    const calls = await assertWsCalled(page, 'ha_washdata/cancel_cycle');
    expect(calls[0]).toMatchObject({ cycle_token: 'cycle-row' });
  });

  test('Cancel names the cycle its button was rendered for, not a newer poll (PR #558 review)', async ({ page }) => {
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running', cycle_token: 'cycle-a' }),
      'ha_washdata/cancel_cycle': { ok: false, error: 'cycle_changed' },
    });
    await expect(page.locator(cancel)).toHaveAttribute('data-cycle-token', 'cycle-a');
    // A poll that already names the next cycle, not yet rendered.
    await page.evaluate(() => {
      const el: any = document.querySelector('ha-washdata-panel');
      el._devices[el._selIdx] = { ...el._devices[el._selIdx], cycle_token: 'cycle-b' };
    });
    await page.locator(cancel).click();
    await getModal(page).locator('[data-maction="ok"]').click();
    const calls = await assertWsCalled(page, 'ha_washdata/cancel_cycle');
    expect(calls[0]).toMatchObject({ cycle_token: 'cycle-a' });
  });

  test('Finish states when a short run still counts, and its floor (PR #558 review)', async ({ page }) => {
    // Round 42: only a Finish on an already quiet appliance can count a run under
    // Min Cycle Duration by its program, and never under 2.5 min; neither the
    // confirmation nor the short-run reply said so.
    await bootPanel(page, {
      'ha_washdata/get_devices': device({ detector_state: 'running' }),
      'ha_washdata/terminate_cycle': { ok: true, outcome: 'ended' },
    });
    await page.locator(finish).click();
    const modal = getModal(page);
    await expect(modal).toContainText('already quiet');
    await expect(modal).toContainText('2.5 min (5 s on a pump)');
    await expect(modal).toContainText('use Cancel');
    await modal.locator('[data-maction="ok"]').click();
    await expect(page.locator('.wd-toast')).toContainText('2.5 min (5 s on a pump)', { timeout: 5_000 });
  });

  test('Cancel promises no history record (PR #558 review)', async ({ page }) => {
    // Round 42: a blip under a minute on almost no power is dropped, not saved.
    await bootPanel(page, { 'ha_washdata/get_devices': device({ detector_state: 'running' }) });
    await page.locator(cancel).click();
    const modal = getModal(page);
    await expect(modal).toContainText('ends as interrupted');
    await expect(modal).not.toContainText('saved');
  });

  for (const [which, sel] of [['Cancel', cancel], ['Finish', finish]] as const) {
    test(`${which} during a manual recording asks to stop the recording (PR #558 review)`, async ({ page }) => {
      // Round 42: with only a recording running, the press stops it and keeps it
      // for review; the prompt spoke of a cycle saved as interrupted or finished.
      await bootPanel(page, { 'ha_washdata/get_devices': device({ detector_state: 'running', recording: true }) });
      await page.locator(sel).click();
      const modal = getModal(page);
      await expect(modal).toContainText('Stop recording and hold the captured trace for review');
      await expect(modal).not.toContainText('interrupted');
      await expect(modal).not.toContainText('finish notification');
    });
  }

  test('dismissing the Cancel confirm sends nothing', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': device({ detector_state: 'running' }) });
    await page.locator(cancel).click();
    await getModal(page).locator('[data-maction="cancel"]').click();
    await expect(getModal(page)).toHaveCount(0);
    await assertWsNotCalled(page, 'ha_washdata/cancel_cycle');
  });

  test('an anti-crease watch offers Finish but not Cancel', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': device({ detector_state: 'anti_wrinkle' }) });
    await expect(page.locator(finish)).toBeVisible({ timeout: 5_000 });
    await expect(page.locator(cancel)).toHaveCount(0);
  });

  test('an idle device offers neither', async ({ page }) => {
    await bootPanel(page, { 'ha_washdata/get_devices': device({ detector_state: 'off', sub_state: 'Off' }) });
    await expect(page.locator('.wd-badge').first()).toBeVisible({ timeout: 5_000 });
    await expect(page.locator(finish)).toHaveCount(0);
    await expect(page.locator(cancel)).toHaveCount(0);
  });
});

// The Lovelace card finds each button by its translation key.
const CARD: Record<string, any> = {
  currency: 'EUR',
  states: {
    'sensor.wm_state': { state: 'running', attributes: { sub_state: 'Running' } },
    'button.wm_finish': { state: '2026-01-01T00:00:00+00:00', attributes: {} },
    'button.wm_cancel': { state: '2026-01-01T00:00:00+00:00', attributes: {} },
  },
  entities: {
    'sensor.wm_state': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'washer_state' },
    'button.wm_finish': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'force_end_cycle' },
    'button.wm_cancel': { device_id: 'd1', platform: 'ha_washdata', translation_key: 'cancel_cycle' },
  },
  devices: { d1: { name: 'Washing Machine' } },
};

function cardWithState(state: string): Record<string, unknown> {
  const clone = JSON.parse(JSON.stringify(CARD));
  clone.states['sensor.wm_state'].state = state;
  return clone;
}

test.describe('Lovelace card', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/card.html');
    await page.waitForFunction(() => (window as any).__ready === true, { timeout: 10_000 });
  });

  async function mount(page: any, data: unknown) {
    await page.evaluate(
      ({ c, d }: any) => (window as any).__mountCard(c, d),
      { c: { entity: 'sensor.wm_state', layout: 'detail', buttons: ['terminate', 'cancel'] }, d: data },
    );
  }

  test('Finish and Cancel press their own buttons', async ({ page }) => {
    await mount(page, CARD);
    const info = await page.evaluate(() => {
      const sr = (window as any).__card.shadowRoot;
      const q = (b: string) => sr.querySelector(`.wd-act[data-btn="${b}"]`);
      return {
        finishTitle: q('terminate').title,
        finishIcon: q('terminate').querySelector('ha-icon').getAttribute('icon'),
        cancelTitle: q('cancel').title,
        cancelIcon: q('cancel').querySelector('ha-icon').getAttribute('icon'),
        cancelDisabled: q('cancel').hasAttribute('disabled'),
      };
    });
    expect(info).toEqual({
      finishTitle: 'Finish', finishIcon: 'mdi:flag-checkered',
      cancelTitle: 'Cancel', cancelIcon: 'mdi:cancel', cancelDisabled: false,
    });
    await page.evaluate(() => (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="cancel"]').click());
    await page.evaluate(() => (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="terminate"]').click());
    const pressed = await page.evaluate(() =>
      (window as any).__svcCalls().filter((c: any) => c.domain === 'button' && c.service === 'press').map((c: any) => c.data.entity_id),
    );
    expect(pressed).toEqual(['button.wm_cancel', 'button.wm_finish']);
  });

  test('Cancel is greyed out during an anti-crease watch and when idle', async ({ page }) => {
    for (const state of ['anti_wrinkle', 'off']) {
      await mount(page, cardWithState(state));
      const disabled = await page.evaluate(() =>
        (window as any).__card.shadowRoot.querySelector('.wd-act[data-btn="cancel"]').hasAttribute('disabled'),
      );
      expect(disabled, state).toBe(true);
    }
  });
});
