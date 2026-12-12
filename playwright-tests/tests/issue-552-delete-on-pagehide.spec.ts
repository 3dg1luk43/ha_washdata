import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, assertWsNotCalled } from '../helpers/panel';

// #552: a delete waits out its 10 s Undo window before it is sent. A reload or a
// closed tab inside that window never reached disconnectedCallback, so nothing was
// sent and the row came back; a bulk delete also sent one request at a time, so a
// flush on unload would have sent only the first. Leaving the page now sends them all.

async function selectThree(page: any) {
  await clickTab(page, 'history');
  await expect(page.locator('tr[data-cid]').first()).toBeVisible({ timeout: 8_000 });
  await page.locator('button[data-action="cyc-select-toggle"]').first().click();
  const boxes = page.locator('tr[data-cid] input[type="checkbox"]');
  await boxes.nth(0).check();
  await boxes.nth(1).check();
  await boxes.nth(2).check();
}

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await bootPanel(page);
});

test('leaving the page sends every pending cycle delete at once', async ({ page }) => {
  await selectThree(page);
  await page.locator('button[data-action="cyc-bulk-del"]').click();
  await expect(page.locator('tr[data-cid]')).toHaveCount(2, { timeout: 5_000 });
  await assertWsNotCalled(page, 'ha_washdata/delete_cycle');  // still in the Undo window
  // Synchronously, as a page being torn down: nothing after the first await runs.
  const sent = await page.evaluate(() => {
    window.dispatchEvent(new Event('pagehide'));
    return window.__get_calls('ha_washdata/delete_cycle').length;
  });
  expect(sent).toBe(3);
});

test('a hidden page commits the pending delete too', async ({ page }) => {
  await selectThree(page);
  await page.locator('button[data-action="cyc-bulk-del"]').click();
  const sent = await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true });
    document.dispatchEvent(new Event('visibilitychange'));
    return window.__get_calls('ha_washdata/delete_cycle').length;
  });
  expect(sent).toBe(3);
});

test('Undo inside the window still sends nothing', async ({ page }) => {
  await selectThree(page);
  await page.locator('button[data-action="cyc-bulk-del"]').click();
  await page.locator('.wd-toast [data-action], .wd-toast button').filter({ hasText: /Undo/ }).first().click();
  await expect(page.locator('tr[data-cid]')).toHaveCount(5, { timeout: 5_000 });
  await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
  await assertWsNotCalled(page, 'ha_washdata/delete_cycle');
});

test('a delete committed by hiding the page takes its Undo toast with it', async ({ page }) => {
  await selectThree(page);
  await page.locator('button[data-action="cyc-bulk-del"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Undo', { timeout: 5_000 });
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await expect(page.locator('.wd-toast')).toHaveCount(0, { timeout: 5_000 });
});

test('hiding the page keeps an unsaved Settings edit', async ({ page }) => {
  // PR #558 review: clearing the Undo toast re-rendered Settings from the saved values.
  await selectThree(page);
  await page.locator('button[data-action="cyc-bulk-del"]').click();
  await expect(page.locator('.wd-toast')).toContainText('Undo', { timeout: 5_000 });
  await clickTab(page, 'settings');
  const inp = page.locator('input[data-opt="min_power"]').first();
  await expect(inp).toBeVisible({ timeout: 8_000 });
  await inp.fill('7.5');
  await inp.blur();
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await expect(page.locator('.wd-toast')).toHaveCount(0, { timeout: 5_000 });
  await expect(page.locator('input[data-opt="min_power"]').first()).toHaveValue('7.5');
});
