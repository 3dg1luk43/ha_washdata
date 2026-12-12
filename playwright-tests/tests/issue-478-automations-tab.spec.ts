/**
 * #478: the Automations tab.
 *
 * The Notifications > Automations subsection moved to its own top-level tab, which
 * also offers the online template library (ha_washdata/blueprints/list, its own
 * repository on GitHub, only with online features on), filtered to the device
 * type. An administrator installs a template with HA's blueprint/save; one whose
 * only open input is the device ("one_click") then becomes an automation for this
 * device in the same step. Every save first shows the YAML it saves, as text, to
 * confirm. Everyone may read a template's details and YAML.
 *
 * Item 545: whether this exact version is installed comes from the backend
 * (`installed` on an administrator's items), which compares HA's copy with what
 * saving the template stores. HA's blueprint/list shows only the metadata, so a
 * version that changed only its triggers or actions read as installed.
 *
 * v2: "Start from a trigger" lists every WashData integration trigger the device
 * type offers, and everything the panel creates gets the "WashData" label and the
 * "WashData" automation category (found by name or created), without ever failing
 * the creation over it.
 */

import { test, expect } from '@playwright/test';
import { bootPanel, clickTab, assertWsCalled, assertWsNotCalled } from '../helpers/panel';
import optionsData from '../fixtures/mock-data/options.json';
import panelConfig from '../fixtures/mock-data/panel-config.json';
import constants from '../fixtures/mock-data/constants.json';

const ENTRY = 'test-entry-001';
const HASS = {
  devices: {
    plug: { id: 'plug', identifiers: [['tasmota', 'abc']], config_entries: ['other-entry'] },
    wd: { id: 'wd-device', identifiers: [['ha_washdata', ENTRY]], config_entries: [ENTRY] },
  },
};
const SRC = 'https://github.com/3dg1luk43/washdata-automations/blob/main/automation/';
const ONLINE = { 'ha_washdata/get_constants': { ...constants, store_online_enabled: true } };

const DRYER = {
  id: 'dryer_anti_crease_power_cut',
  name: 'WashData: end a long dryer anti-crease phase',
  description: 'Ends the anti-crease tumbling.\n\nRisk: it switches a relay.\n\nNeeds WashData 0.5.9 or newer.',
  author: 'WashData',
  icon: 'plug',
  device_types: ['dryer', 'washer_dryer'],
  min_version: '0.5.9',
  compatible: true,
  tags: ['anti-crease', 'smart plug'],
  source_url: SRC + 'dryer_anti_crease_power_cut.yaml',
  path: 'ha_washdata/dryer_anti_crease_power_cut.yaml',
  yaml: 'blueprint:\n  name: "WashData: end a long dryer anti-crease phase"\n  domain: automation\n',
  one_click: true,
  inputs: [
    { key: 'washdata_device', name: 'Dryer', description: '', selector: 'device', has_default: false },
    { key: 'wait_minutes', name: 'Wait first', description: 'Minutes after the program.', selector: 'number', has_default: true },
  ],
};
const INDICATOR = {
  id: 'cycle_running_indicator',
  name: 'WashData: turn something on while a cycle runs',
  description: 'Turns a light on while a cycle runs.',
  author: 'Alex',
  icon: 'light',
  device_types: ['all'],
  min_version: '0.5.9',
  compatible: true,
  tags: ['light'],
  source_url: SRC + 'cycle_running_indicator.yaml',
  path: 'ha_washdata/cycle_running_indicator.yaml',
  yaml: 'blueprint:\n  name: "WashData: turn something on while a cycle runs"\n  domain: automation\n',
  one_click: false,
  inputs: [
    { key: 'washdata_device', name: 'Appliance', description: '', selector: 'device', has_default: false },
    { key: 'target_entity', name: 'Turn on while running', description: '', selector: 'entity', has_default: false },
  ],
};
const CATALOG = { blueprints: [DRYER, INDICATOR] };
const DRYER_OPTIONS = { 'ha_washdata/get_options': { options: { ...optionsData, device_type: 'dryer' }, defaults: {} } };

/** The library as an administrator gets it: the backend's verdict on HA's copy of DRYER. */
const withDryer = (installed?: string) => ({ blueprints: [{ ...DRYER, ...(installed ? { installed } : {}) }, INDICATOR] });

async function openTab(
  page,
  overrides: Record<string, unknown> = {},
  hassExtra: Record<string, unknown> = HASS,
  related: Record<string, unknown> | null = null,
) {
  await page.goto('/');
  await bootPanel(page, {
    ...ONLINE,
    'ha_washdata/blueprints/list': CATALOG,
    'blueprint/save': { overrides_existing: false },
    'config/label_registry/list': [],
    'config/category_registry/list': [],
    'config/entity_registry/update': {},
    ...overrides,
  }, hassExtra);
  await page.evaluate((rel) => {
    const el: any = document.querySelector('ha-washdata-panel');
    const w = window as any;
    w.__api = [];
    w.__apiFail = null;
    w.__notified = [];
    window.addEventListener('hass-notification', (e: any) => w.__notified.push(e.detail));
    // HA's registries answer a create with the new entry.
    w.__ws_handlers['config/label_registry/create'] = (m: any) => ({ label_id: 'washdata', name: m.name, icon: m.icon, color: null, description: null });
    w.__ws_handlers['config/category_registry/create'] = (m: any) => ({ category_id: 'cat_washdata', name: m.name, icon: m.icon });
    // Record what the panel POSTs to HA's automation config API. Like HA, the
    // automation entity appears a moment after the POST returns.
    el._hass.callApi = (method: string, path: string, body: any) => {
      w.__api.push({ method, path, body });
      const fail = w.__apiFail;
      if (fail) return Promise.reject(fail);
      if (method === 'POST') {
        const id = path.split('/').pop();
        setTimeout(() => {
          const entityId = 'automation.' + id;
          el._hass.states[entityId] = { entity_id: entityId, state: 'on', attributes: { id, friendly_name: body.alias } };
          el._hass.entities[entityId] = { entity_id: entityId, labels: w.__newEntityLabels || [] };
        }, 300);
      }
      return Promise.resolve({});
    };
    el._hass.callWS = (msg: any) => (msg.type === 'search/related' && rel
      ? Promise.resolve(rel) : Promise.reject({ code: 'unknown_command', message: msg.type }));
  }, related);
  await clickTab(page, 'automations');
  await expect(page.locator('.wd-auto-card')).toBeVisible({ timeout: 8_000 });
}

const card = (page, id: string) => page.locator(`.wd-bp-card[data-bpid="${id}"]`);
const apiCalls = (page) => page.evaluate(() => (window as any).__api);
// The dialog every save goes through: the template's YAML, then confirm.
const review = (page) => page.locator('.wd-modal.wd-bp-review');
const reviewText = (page) => review(page).locator('.wd-bp-yaml').evaluate((el) => el.textContent);
async function confirmReview(page, yaml: string) {
  await expect(review(page)).toBeVisible();
  expect(await reviewText(page)).toBe(yaml);
  await assertWsNotCalled(page, 'blueprint/save');
  await review(page).locator('[data-maction="ok"]').click();
}
/** A template whose YAML tries to be markup, and is long enough to scroll. */
const HOSTILE_YAML = 'blueprint:\n  name: "WashData: <img src=x onerror=window.__xss=1>"\n  domain: automation\n'
  + '  description: </pre><b id="injected">bold</b> & "quoted" \'single\'\n'
  + Array.from({ length: 80 }, (_, i) => `  # line ${i}: ${'x'.repeat(i % 3 ? 20 : 140)}`).join('\n') + '\n';

test('the tab follows Settings and Notifications no longer carries the automations', async ({ page }) => {
  await page.goto('/');
  await bootPanel(page, { 'ha_washdata/blueprints/list': CATALOG }, HASS, { settingsLevel: 'advanced' });
  const ids = await page.locator('button.wd-tab').evaluateAll((els) => els.map((e) => (e as HTMLElement).dataset.tab));
  expect(ids.indexOf('automations')).toBe(ids.indexOf('settings') + 1);

  await clickTab(page, 'settings');
  await page.locator('button[data-sec="notifications"]').first().click();
  await expect(page.locator('[data-opt="notify_people"]').first()).toBeAttached({ timeout: 8_000 });
  await expect(page.locator('[data-action="auto-new"]')).toHaveCount(0);
  await expect(page.locator('.wd-auto-list, .wd-auto-empty')).toHaveCount(0);

  await clickTab(page, 'automations');
  await expect(page.locator('[data-action="auto-new"]')).toBeVisible({ timeout: 8_000 });
  await expect(page.locator('.wd-bp-section')).toBeVisible();
});

test('a washer sees only the templates for every device type', async ({ page }) => {
  await openTab(page);
  await expect(card(page, 'cycle_running_indicator')).toBeVisible();
  await expect(card(page, 'dryer_anti_crease_power_cut')).toHaveCount(0);
});

test('a dryer sees both templates: name, author, summary and tags', async ({ page }) => {
  await openTab(page, DRYER_OPTIONS);
  const dryer = card(page, 'dryer_anti_crease_power_cut');
  await expect(dryer).toBeVisible();
  await expect(card(page, 'cycle_running_indicator')).toBeVisible();
  await expect(dryer.locator('.wd-bp-name')).toHaveText('End a long dryer anti-crease phase');
  await expect(dryer.locator('.wd-bp-by')).toHaveText('by WashData');
  await expect(card(page, 'cycle_running_indicator').locator('.wd-bp-by')).toHaveText('by Alex');
  // The tile shows the first paragraph only; the rest is in Details.
  await expect(dryer.locator('.wd-bp-desc')).toHaveText('Ends the anti-crease tumbling.');
  await expect(dryer.locator('.wd-bp-tag')).toHaveText(['anti-crease', 'smart plug']);
  await expect(dryer.locator('[data-action="auto-bp-use"]')).toHaveText('Add to Test Washer');
  await expect(card(page, 'cycle_running_indicator').locator('[data-action="auto-bp-install"]')).toHaveText('Set up in Home Assistant');
  await expect(page.locator('.wd-bp-section .wd-auto-lead')).toContainText('only with online features on');
});

test('a long description is clamped on the tile', async ({ page }) => {
  const long = { ...DRYER, description: 'word '.repeat(150).trim() };
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': { blueprints: [long, INDICATOR] } });
  const desc = card(page, 'dryer_anti_crease_power_cut').locator('.wd-bp-desc');
  const h = await desc.evaluate((el) => [el.clientHeight, el.scrollHeight]);
  expect(h[0]).toBeLessThan(h[1]);
  expect(h[0]).toBeLessThan(90);
});

test('the share link opens GitHub\'s new-file form in the library, prefilled', async ({ page }) => {
  await openTab(page);
  const href = await page.locator('.wd-bp-share a').getAttribute('href');
  expect(href).toMatch(/^https:\/\/github\.com\/3dg1luk43\/washdata-automations\/new\/main\/automation\?filename=my_template\.yaml&value=/);
  const value = new URL(href!).searchParams.get('value')!;
  expect(value).toContain('author: ');
  expect(value).toContain('- integration: ha_washdata');
  expect(value).toContain('device_id: !input washdata_device');
  expect(value).toContain('# icon: plug');
  expect(value).not.toContain('catalog.json');
  await expect(page.locator('.wd-bp-share a')).toHaveAttribute('target', '_blank');
  await expect(page.locator('.wd-bp-share a')).toContainText('pull request on GitHub');
});

test('with online features off the library says so and downloads nothing', async ({ page }) => {
  await openTab(page, { 'ha_washdata/get_constants': constants });
  const notice = page.locator('.wd-bp-section .wd-bp-notice');
  await expect(notice).toContainText('needs online features');
  await expect(page.locator('.wd-bp-card')).toHaveCount(0);
  await assertWsNotCalled(page, 'ha_washdata/blueprints/list');
  // The share link works without them: it is a plain link to GitHub.
  await expect(page.locator('.wd-bp-share a')).toBeVisible();
});

test('an administrator turns online features on from the tab and gets the library', async ({ page }) => {
  await openTab(page, { 'ha_washdata/get_constants': constants, 'ha_washdata/store_set_online': { enabled: true } });
  await page.locator('[data-action="auto-online-on"]').click();
  await expect(card(page, 'cycle_running_indicator')).toBeVisible({ timeout: 8_000 });
  const [on] = await assertWsCalled(page, 'ha_washdata/store_set_online');
  expect(on).toMatchObject({ entry_id: ENTRY, enabled: true });
  await assertWsCalled(page, 'ha_washdata/blueprints/list');
});

test('a non-admin with online features off is told who can turn them on', async ({ page }) => {
  await openTab(page, { 'ha_washdata/get_constants': constants, 'ha_washdata/get_panel_config': { ...panelConfig, is_admin: false } });
  await expect(page.locator('.wd-bp-notice')).toContainText('administrator');
  await expect(page.locator('[data-action="auto-online-on"]')).toHaveCount(0);
});

test('backend says disabled: the library shows the online notice', async ({ page }) => {
  await openTab(page, { 'ha_washdata/blueprints/list': { blueprints: [], disabled: true } });
  await expect(page.locator('.wd-bp-notice')).toContainText('needs online features');
});

test('an unreachable library offers a retry that asks for a fresh download', async ({ page }) => {
  await openTab(page, { 'ha_washdata/blueprints/list': { blueprints: [], error: 'unreachable' } });
  await expect(page.locator('.wd-bp-notice')).toContainText('could not be reached');
  await page.evaluate((cat) => { (window as any).__ws_handlers['ha_washdata/blueprints/list'] = () => cat; }, CATALOG);
  await page.locator('.wd-bp-notice [data-action="auto-bp-refresh"]').click();
  await expect(card(page, 'cycle_running_indicator')).toBeVisible({ timeout: 8_000 });
  const calls = await assertWsCalled(page, 'ha_washdata/blueprints/list', 2);
  expect(calls[calls.length - 1].refresh).toBe(true);
});

test('a failed refresh keeps the earlier list and says so', async ({ page }) => {
  await openTab(page, { 'ha_washdata/blueprints/list': { blueprints: [INDICATOR], error: 'unreachable' } });
  await expect(card(page, 'cycle_running_indicator')).toBeVisible();
  await expect(page.locator('.wd-bp-section .wd-bp-note')).toContainText('downloaded earlier');
});

test('a template for a newer WashData cannot be added', async ({ page }) => {
  const future = { ...INDICATOR, id: 'future', compatible: false, min_version: '0.6.0', path: 'ha_washdata/future.yaml' };
  await openTab(page, { 'ha_washdata/blueprints/list': { blueprints: [future] } });
  const tile = card(page, 'future');
  await expect(tile.locator('.wd-bp-note')).toHaveText('Needs WashData 0.6.0 or newer.');
  await expect(tile.locator('[data-action="auto-bp-use"], [data-action="auto-bp-install"]')).toHaveCount(0);
  await expect(tile.locator('[data-action="auto-bp-details"]')).toBeVisible();
});

test('Add shows the YAML first, then installs the blueprint, creates the automation for this device and opens it', async ({ page }) => {
  await openTab(page, DRYER_OPTIONS);
  await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-use"]').click();

  const dlg = review(page);
  await expect(dlg.locator('h2')).toHaveText('End a long dryer anti-crease phase');
  await expect(dlg.locator('.wd-bp-risk')).toHaveText('Check this before saving: Home Assistant will run it exactly as written.');
  await expect(dlg.locator('[data-maction="ok"]')).toHaveText('Add to Test Washer');
  await expect(dlg.locator('.wd-bp-yaml')).toBeVisible();
  await confirmReview(page, DRYER.yaml);

  await expect(page).toHaveURL(/\/config\/automation\/edit\/washdata_[a-z0-9]+$/, { timeout: 8_000 });
  const [save] = await assertWsCalled(page, 'blueprint/save');
  expect(save).toMatchObject({ domain: 'automation', path: DRYER.path, yaml: DRYER.yaml, source_url: DRYER.source_url });
  expect(save).not.toHaveProperty('allow_override');

  const [call] = await apiCalls(page);
  expect(call.method).toBe('POST');
  expect(call.path).toMatch(/^config\/automation\/config\/washdata_[a-z0-9]+$/);
  expect(page.url().endsWith(call.path.split('/').pop())).toBe(true);
  expect(call.body.use_blueprint).toEqual({ path: DRYER.path, input: { washdata_device: 'wd-device' } });
  expect(call.body.alias).toBe('Test Washer: End a long dryer anti-crease phase');
  const [update] = await assertWsCalled(page, 'config/entity_registry/update');
  expect(update).toMatchObject({ entity_id: 'automation.' + call.path.split('/').pop(), labels: ['washdata'], categories: { automation: 'cat_washdata' } });
});

test('the YAML under review is plain text, scrolls, and is exactly the text that is saved', async ({ page }) => {
  const hostile = { ...DRYER, yaml: HOSTILE_YAML };
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': { blueprints: [hostile, INDICATOR] } });
  await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-use"]').click();

  const pre = review(page).locator('.wd-bp-yaml');
  await expect(pre).toBeVisible();
  // Rendered as text: no element came out of it, nothing ran.
  expect(await reviewText(page)).toBe(HOSTILE_YAML);
  await expect(pre.locator('*')).toHaveCount(0);
  await expect(page.locator('#injected, .wd-bp-review img')).toHaveCount(0);
  await expect(pre).toContainText('<img src=x onerror=window.__xss=1>');
  const style = await pre.evaluate((el) => {
    const cs = getComputedStyle(el);
    return { font: cs.fontFamily, overflowY: cs.overflowY, scrolls: el.scrollHeight > el.clientHeight };
  });
  expect(style.font).toContain('monospace');
  expect(style.overflowY).toBe('auto');
  expect(style.scrolls).toBe(true);
  // A re-render (a live update while the dialog is open) keeps the reading position.
  await pre.evaluate((el) => { el.scrollTop = 200; });
  await page.evaluate(() => (document.querySelector('ha-washdata-panel') as any)._render());
  expect(await review(page).locator('.wd-bp-yaml').evaluate((el) => el.scrollTop)).toBe(200);

  await review(page).locator('[data-maction="ok"]').click();
  await expect(page).toHaveURL(/\/config\/automation\/edit\/washdata_[a-z0-9]+$/, { timeout: 8_000 });
  const [save] = await assertWsCalled(page, 'blueprint/save');
  expect(save.yaml).toBe(HOSTILE_YAML);
  expect(await page.evaluate(() => (window as any).__xss)).toBeUndefined();
});

test('cancelling the review saves and creates nothing', async ({ page }) => {
  await openTab(page, DRYER_OPTIONS);
  await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-use"]').click();
  await expect(review(page)).toBeVisible();
  await review(page).locator('[data-maction="cancel"]').click();
  await expect(review(page)).toHaveCount(0);
  await assertWsNotCalled(page, 'blueprint/save');
  expect(await apiCalls(page)).toEqual([]);
});

test('an installed copy of the same version is not saved again', async ({ page }) => {
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': withDryer('same') });
  const dryer = card(page, 'dryer_anti_crease_power_cut');
  await expect(dryer.locator('.wd-bp-status')).toHaveText('Installed');
  await dryer.locator('[data-action="auto-bp-use"]').click();

  // Nothing is saved, so there is nothing to review.
  await expect.poll(() => apiCalls(page).then((c) => c.length)).toBe(1);
  await expect(review(page)).toHaveCount(0);
  await assertWsNotCalled(page, 'blueprint/save');
});

test('a different installed copy is replaced only after a confirm', async ({ page }) => {
  // Item 545: "different" also for a copy whose metadata is the same (a new
  // version that changed only its triggers or actions); the backend compares it all.
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': withDryer('different') });
  const dryer = card(page, 'dryer_anti_crease_power_cut');
  await expect(dryer.locator('.wd-bp-status')).toHaveText('Other version installed');
  await dryer.locator('[data-action="auto-bp-use"]').click();

  // One dialog: the replace warning above the YAML that replaces it.
  await expect(review(page)).toContainText('different version');
  await expect(review(page).locator('[data-maction="ok"]')).toHaveText('Replace');
  await confirmReview(page, DRYER.yaml);

  await expect.poll(() => apiCalls(page).then((c) => c.length)).toBe(1);
  const [save] = await assertWsCalled(page, 'blueprint/save');
  expect(save.allow_override).toBe(true);
});

test('item 545: the tab never judges a version from HA\'s metadata-only blueprint list', async ({ page }) => {
  // HA lists an installed copy with the very same metadata, but the backend
  // found its triggers or actions differ: the backend's verdict is the one shown.
  await openTab(page, {
    ...DRYER_OPTIONS,
    'ha_washdata/blueprints/list': withDryer('different'),
    'blueprint/list': { [DRYER.path]: { metadata: { name: DRYER.name, description: DRYER.description, source_url: DRYER.source_url, domain: 'automation', input: { washdata_device: { name: 'Dryer' }, wait_minutes: { name: 'Wait first', default: 1 } } } } },
  });
  await expect(card(page, 'dryer_anti_crease_power_cut').locator('.wd-bp-status')).toHaveText('Other version installed');
  await assertWsNotCalled(page, 'blueprint/list');
});

test('item 545: every visit asks again, so a version published meanwhile is offered', async ({ page }) => {
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': withDryer('same') });
  const status = card(page, 'dryer_anti_crease_power_cut').locator('.wd-bp-status');
  await expect(status).toHaveText('Installed');
  await page.evaluate((cat) => { (window as any).__ws_handlers['ha_washdata/blueprints/list'] = () => cat; }, withDryer('different'));
  await clickTab(page, 'status');
  await clickTab(page, 'automations');
  await expect(status).toHaveText('Other version installed', { timeout: 8_000 });
  const calls = await assertWsCalled(page, 'ha_washdata/blueprints/list', 2);
  // A plain list (the backend's cached download), not a new download from GitHub.
  expect(calls[calls.length - 1].refresh).toBeUndefined();
});

test('item 545: after a save the tab asks again and shows the version as installed', async ({ page }) => {
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': withDryer('none') });
  await page.evaluate(({ before, after }) => {
    const w = window as any;
    w.__ws_handlers['blueprint/save'] = () => { w.__saved = true; return { overrides_existing: false }; };
    w.__ws_handlers['ha_washdata/blueprints/list'] = () => (w.__saved ? after : before);
  }, { before: withDryer('none'), after: withDryer('same') });
  const listed = (await assertWsCalled(page, 'ha_washdata/blueprints/list')).length;
  await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-use"]').click();
  await confirmReview(page, DRYER.yaml);
  await expect(page).toHaveURL(/\/config\/automation\/edit\/washdata_[a-z0-9]+$/, { timeout: 8_000 });
  await expect.poll(() => page.evaluate(() => (window as any).__get_calls('ha_washdata/blueprints/list').length)).toBeGreaterThan(listed);
  await expect.poll(() => page.evaluate(() => {
    const el: any = document.querySelector('ha-washdata-panel');
    return el._bpInstalledState(el._bpById('dryer_anti_crease_power_cut'));
  })).toBe('same');
});

test('item 545: with no verdict there is no status, and a save that meets a copy asks first', async ({ page }) => {
  // The backend could not judge HA's copy (or is older than the panel).
  await openTab(page, DRYER_OPTIONS);
  const dryer = card(page, 'dryer_anti_crease_power_cut');
  await expect(dryer).toBeVisible();
  await expect(dryer.locator('.wd-bp-status')).toHaveCount(0);
  await page.evaluate(() => {
    const w = window as any;
    w.__saves = [];
    w.__ws_handlers['blueprint/save'] = (m: any) => {
      w.__saves.push(m);
      if (!m.allow_override) throw { code: 'already_exists', message: 'File already exists' };
      return { overrides_existing: true };
    };
  });
  await dryer.locator('[data-action="auto-bp-use"]').click();
  await expect(review(page).locator('[data-maction="ok"]')).toHaveText('Add to Test Washer');
  await review(page).locator('[data-maction="ok"]').click();
  const confirm = page.locator('.wd-modal').filter({ hasText: 'Replace the installed template?' });
  await expect(confirm).toBeVisible();
  expect(await apiCalls(page)).toEqual([]);
  await confirm.locator('[data-maction="ok"]').click();
  await expect(page).toHaveURL(/\/config\/automation\/edit\/washdata_[a-z0-9]+$/, { timeout: 8_000 });
  const saves = await page.evaluate(() => (window as any).__saves);
  expect(saves.map((m: any) => !!m.allow_override)).toEqual([false, true]);
});

test('a failed automation step leaves the blueprint installed and says so', async ({ page }) => {
  await openTab(page, DRYER_OPTIONS);
  await page.evaluate(() => { (window as any).__apiFail = { status_code: 400, body: { message: 'Message malformed' } }; });
  await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-use"]').click();
  await confirmReview(page, DRYER.yaml);

  await expect(page.locator('.wd-toast')).toContainText('template is installed', { timeout: 8_000 });
  await expect(page.locator('.wd-toast')).toContainText('Message malformed');
  await assertWsCalled(page, 'blueprint/save');
  // Nothing rolled back: one POST, no DELETE; nothing to label.
  expect((await apiCalls(page)).map((c) => c.method)).toEqual(['POST']);
  await expect(page).not.toHaveURL(/\/config\//);
  await assertWsNotCalled(page, 'config/entity_registry/update');
});

test('a template with open inputs is installed and finished in Home Assistant', async ({ page }) => {
  await openTab(page);
  const ind = card(page, 'cycle_running_indicator');
  await expect(ind.locator('[data-action="auto-bp-use"]')).toHaveCount(0);
  await ind.locator('[data-action="auto-bp-install"]').click();
  await expect(review(page).locator('[data-maction="ok"]')).toHaveText('Set up in Home Assistant');
  await confirmReview(page, INDICATOR.yaml);

  await expect(page).toHaveURL(/\/config\/blueprint\/dashboard$/, { timeout: 8_000 });
  const [save] = await assertWsCalled(page, 'blueprint/save');
  expect(save).toMatchObject({ domain: 'automation', path: INDICATOR.path, yaml: INDICATOR.yaml });
  expect(await apiCalls(page)).toEqual([]);
});

test('a non-admin reads templates but cannot install them', async ({ page }) => {
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/get_panel_config': { ...panelConfig, is_admin: false } });
  await expect(card(page, 'dryer_anti_crease_power_cut')).toBeVisible();
  await expect(page.locator('.wd-bp-admin-hint')).toBeVisible();
  await expect(page.locator('[data-action="auto-bp-use"], [data-action="auto-bp-install"]')).toHaveCount(0);
  await expect(page.locator('[data-action="auto-new"]')).toHaveCount(0);
  await expect(page.locator('[data-action="auto-toggle-triggers"]')).toHaveCount(0);
  // HA's automation list is under /config, which is admin-only.
  await expect(page.locator('a.wd-auto-all')).toHaveCount(0);
  await expect(page.locator('[data-action="auto-bp-details"]')).toHaveCount(2);
  await expect(page.locator('.wd-bp-status')).toHaveCount(0);
  await assertWsNotCalled(page, 'blueprint/list');
});

test('Details shows the whole template, its settings and where each link goes', async ({ page }) => {
  await openTab(page, DRYER_OPTIONS);
  await page.evaluate(() => {
    (window as any).__copied = null;
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: (t: string) => { (window as any).__copied = t; return Promise.resolve(); } },
    });
  });
  await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-details"]').click();
  const modal = page.locator('.wd-modal');
  await expect(modal.locator('h2')).toHaveText('End a long dryer anti-crease phase');
  await expect(modal.locator('.wd-bp-risk')).toHaveText('Risk: it switches a relay.');
  // The version line is the facts' job, not repeated as text.
  await expect(modal.locator('.wd-bp-dbody > p', { hasText: 'Needs WashData 0.5.9 or newer.' })).toHaveCount(0);
  await expect(modal.locator('.wd-bp-facts')).toContainText('WashData 0.5.9 or newer');
  await expect(modal.locator('.wd-bp-facts')).toContainText('WashData');
  await expect(modal.locator('.wd-bp-inputs li')).toHaveText(['Wait firstMinutes after the program.']);
  await expect(modal.locator('a.wd-bp-github')).toHaveAttribute('href', DRYER.source_url);
  await expect(modal.locator('a.wd-bp-github')).toContainText('View on GitHub');
  await expect(modal.locator('a.wd-bp-import')).toHaveAttribute('href',
    'https://my.home-assistant.io/redirect/blueprint_import/?blueprint_url=' + encodeURIComponent(DRYER.source_url));
  await expect(modal.locator('a.wd-bp-import')).toContainText('My Home Assistant');

  await expect(modal.locator('.wd-bp-yaml')).toHaveCount(0);
  await modal.locator('[data-maction="bp-toggle-yaml"]').click();
  await expect(modal.locator('.wd-bp-yaml')).toHaveText(DRYER.yaml.trimEnd());
  await modal.locator('[data-maction="bp-copy"]').click();
  await expect.poll(() => page.evaluate(() => (window as any).__copied)).toBe(DRYER.yaml);
  await expect(page.locator('.wd-toast')).toContainText('Copied');

  // The modal stays inside the viewport and scrolls its own content.
  const box = await modal.boundingBox();
  const vp = page.viewportSize()!;
  expect(box!.y).toBeGreaterThanOrEqual(0);
  expect(box!.y + box!.height).toBeLessThanOrEqual(vp.height + 0.5);
  expect(box!.x + box!.width).toBeLessThanOrEqual(vp.width + 0.5);
  await modal.locator('[data-maction="cancel"]').click();
  await expect(modal).toHaveCount(0);
});

test('Add from Details reviews, installs and opens the automation like the tile does', async ({ page }) => {
  await openTab(page, DRYER_OPTIONS);
  await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-details"]').click();
  await page.locator('.wd-modal [data-maction="bp-use"]').click();
  await confirmReview(page, DRYER.yaml);
  await expect(page).toHaveURL(/\/config\/automation\/edit\/washdata_[a-z0-9]+$/, { timeout: 8_000 });
  await assertWsCalled(page, 'blueprint/save');
});

test('legacy custom actions still offer the converter on the tab', async ({ page }) => {
  const step = { action: 'notify.notify', data: { message: 'done' } };
  await openTab(page, { 'ha_washdata/get_options': { options: { ...optionsData, notify_actions: [step] }, defaults: {} } });
  await expect(page.locator('.wd-auto-legacy')).toBeVisible();
  await expect(page.locator('[data-action="auto-convert-legacy"]')).toBeVisible();
});

// ── v2: labels, category, the full trigger list, the default tab ──

const WASHER_ID = /\/config\/automation\/edit\/washdata_[a-z0-9]+$/;
const triggerKeys = (page) => page.locator('[data-action="auto-new-trigger"]').evaluateAll(
  (els) => els.map((e) => (e as HTMLElement).dataset.trigger));
const typeOptions = (type: string) => ({ 'ha_washdata/get_options': { options: { ...optionsData, device_type: type }, defaults: {} } });

async function startFromTrigger(page, key: string) {
  await page.locator('[data-action="auto-toggle-triggers"]').click();
  await page.locator(`[data-action="auto-new-trigger"][data-trigger="${key}"]`).click();
}

test('a trigger creates a labelled automation, creating the label and the category', async ({ page }) => {
  await openTab(page);
  await startFromTrigger(page, 'finishing_soon');
  await expect(page).toHaveURL(WASHER_ID, { timeout: 8_000 });

  const [call] = await apiCalls(page);
  expect(call.method).toBe('POST');
  expect(call.body).toMatchObject({
    alias: 'Test Washer: Finishing soon',
    triggers: [{ trigger: 'ha_washdata.finishing_soon', target: { device_id: ['wd-device'] }, options: { minutes: 10 } }],
    conditions: [],
    actions: [],
  });
  const id = call.path.split('/').pop();
  expect(page.url().endsWith(id)).toBe(true);

  const [label] = await assertWsCalled(page, 'config/label_registry/create');
  expect(label).toMatchObject({ name: 'WashData', icon: 'mdi:washing-machine' });
  const [cat] = await assertWsCalled(page, 'config/category_registry/create');
  expect(cat).toMatchObject({ scope: 'automation', name: 'WashData' });
  const [list] = await assertWsCalled(page, 'config/category_registry/list');
  expect(list.scope).toBe('automation');
  const [update] = await assertWsCalled(page, 'config/entity_registry/update');
  expect(update).toEqual({
    type: 'config/entity_registry/update',
    entity_id: 'automation.' + id,
    labels: ['washdata'],
    categories: { automation: 'cat_washdata' },
  });
});

test('an existing label and category are reused by name and existing labels kept', async ({ page }) => {
  await openTab(page, {
    'config/label_registry/list': [{ label_id: 'other', name: 'Kitchen' }, { label_id: 'wd_label', name: 'washdata' }],
    'config/category_registry/list': [{ category_id: 'wd_cat', name: 'WASHDATA ' }],
  });
  await page.evaluate(() => { (window as any).__newEntityLabels = ['other']; });
  await startFromTrigger(page, 'cycle_finished');
  await expect(page).toHaveURL(WASHER_ID, { timeout: 8_000 });

  await assertWsNotCalled(page, 'config/label_registry/create');
  await assertWsNotCalled(page, 'config/category_registry/create');
  const [update] = await assertWsCalled(page, 'config/entity_registry/update');
  expect(update).toMatchObject({ labels: ['other', 'wd_label'], categories: { automation: 'wd_cat' } });
});

test('a failed labelling still creates and opens the automation, with a warning', async ({ page }) => {
  await openTab(page);
  await page.evaluate(() => {
    (window as any).__set_error('config/label_registry/list', { code: 'unauthorized', message: 'Unauthorized' });
    (window as any).__set_error('config/category_registry/list', { code: 'unauthorized', message: 'Unauthorized' });
  });
  await startFromTrigger(page, 'cycle_started');

  await expect(page).toHaveURL(WASHER_ID, { timeout: 8_000 });
  expect((await apiCalls(page)).map((c) => c.method)).toEqual(['POST']);
  await assertWsNotCalled(page, 'config/entity_registry/update');
  await expect(page.locator('.wd-toast')).toContainText('label or category could not be added');
  // Home Assistant's own toast carries it past the navigation into the editor.
  const notified = await page.evaluate(() => (window as any).__notified);
  expect(notified.map((n) => n.message)).toEqual([expect.stringContaining('could not be added')]);
});

test('"New automation" creates a blank labelled automation and opens it', async ({ page }) => {
  await openTab(page);
  await page.locator('[data-action="auto-new"]').click();
  await expect(page).toHaveURL(WASHER_ID, { timeout: 8_000 });
  const [call] = await apiCalls(page);
  expect(call.body).toMatchObject({ alias: 'Test Washer: new automation', triggers: [], actions: [] });
  await assertWsCalled(page, 'config/entity_registry/update');
});

test('the trigger list follows the device type', async ({ page }) => {
  // Washer: matching and anti-wrinkle triggers, no pump.
  await openTab(page);
  await page.locator('[data-action="auto-toggle-triggers"]').click();
  let keys = await triggerKeys(page);
  expect(keys).toContain('anti_wrinkle_started');
  expect(keys).toContain('finishing_soon');
  expect(keys).not.toContain('pump_stuck');
  expect(keys).toHaveLength(18);
  await expect(page.locator('[data-trigger="still_tumbling"]')).toHaveText('Still tumbling after the cycle');

  await openTab(page, typeOptions('dryer'));
  await page.locator('[data-action="auto-toggle-triggers"]').click();
  keys = await triggerKeys(page);
  expect(keys).toContain('still_tumbling');
  expect(keys).not.toContain('pump_stuck');

  await openTab(page, typeOptions('pump'));
  await page.locator('[data-action="auto-toggle-triggers"]').click();
  keys = await triggerKeys(page);
  expect(keys).toContain('pump_stuck');
  expect(keys).toContain('program_recognised');
  expect(keys).not.toContain('anti_wrinkle_started');

  // A Threshold Device never recognises a program.
  await openTab(page, typeOptions('other'));
  await page.locator('[data-action="auto-toggle-triggers"]').click();
  keys = await triggerKeys(page);
  for (const k of ['program_recognised', 'phase_started', 'finishing_soon', 'cycle_overrun', 'program_mismatch', 'anti_wrinkle_started', 'still_tumbling', 'pump_stuck']) {
    expect(keys).not.toContain(k);
  }
  // The common ones first, then the rest in their usual order.
  expect(keys).toEqual(['cycle_finished', 'cycle_started', 'unload_pending', 'cycle_paused', 'cycle_resumed',
    'cycle_stalled', 'cycle_ended', 'unloaded', 'state_changed', 'maintenance_due', 'milestone_reached']);
});

test('a trigger with options is saved with their defaults', async ({ page }) => {
  await openTab(page, typeOptions('dryer'));
  await startFromTrigger(page, 'still_tumbling');
  await expect.poll(() => apiCalls(page).then((c) => c.length)).toBe(1);
  const [call] = await apiCalls(page);
  expect(call.body.triggers).toEqual([
    { trigger: 'ha_washdata.still_tumbling', target: { device_id: ['wd-device'] }, options: { minutes: 15 } },
  ]);
});

test('automations carrying the WashData label get a badge, and the list link filters by it', async ({ page }) => {
  const hass = {
    ...HASS,
    states: {
      'automation.wd': { entity_id: 'automation.wd', state: 'on', attributes: { id: 'a1', friendly_name: 'Dryer done' } },
      'automation.own': { entity_id: 'automation.own', state: 'on', attributes: { id: 'a2', friendly_name: 'My own' } },
    },
    entities: {
      'automation.wd': { entity_id: 'automation.wd', labels: ['wd_label'] },
      'automation.own': { entity_id: 'automation.own', labels: [] },
    },
  };
  await openTab(page, { 'config/label_registry/list': [{ label_id: 'wd_label', name: 'WashData' }] }, hass,
    { automation: ['automation.wd', 'automation.own'] });
  await expect(page.locator('.wd-auto-row[data-autoid="a1"] .wd-auto-badge')).toHaveText('WashData');
  await expect(page.locator('.wd-auto-row[data-autoid="a2"]')).toBeVisible();
  await expect(page.locator('.wd-auto-row[data-autoid="a2"] .wd-auto-badge')).toHaveCount(0);
  const link = page.locator('a.wd-auto-all');
  await expect(link).toHaveAttribute('href', '/config/automation/dashboard?historyBack=1&label=wd_label');
  await expect(link).toHaveAttribute('title', /WashData label/);
});

test('without the label the list link opens the unfiltered automation list', async ({ page }) => {
  await openTab(page);
  await expect(page.locator('a.wd-auto-all')).toHaveAttribute('href', '/config/automation/dashboard');
});

test('Automations is offered as the default tab and as a tab to hide', async ({ page }) => {
  await page.goto('/');
  await bootPanel(page, {
    'ha_washdata/blueprints/list': CATALOG,
    'ha_washdata/get_panel_config': { ...panelConfig, prefs: { ...(panelConfig as any).prefs, default_tab: 'automations' } },
  }, HASS);
  // The saved preference opens the panel on the tab.
  await expect(page.locator('button.wd-tab[data-tab="automations"]')).toHaveClass(/active/, { timeout: 8_000 });

  await page.locator('#wd-settings-btn').click();
  await expect(page.locator('#wd-pref-tab option[value="automations"]')).toHaveCount(1, { timeout: 8_000 });
  await expect(page.locator('#wd-pref-tab')).toHaveValue('automations');
  await page.locator('.wd-modal [data-gtab="panel"]').click();
  await expect(page.locator('#wd-ps-deftab option[value="automations"]')).toHaveCount(1, { timeout: 8_000 });
  await expect(page.locator('[data-hidetab="automations"]')).toHaveCount(1);
});

test.describe('phone', () => {
  test.skip(({ isMobile }) => !isMobile, 'mobile-only layout');

  test('template cards stack and their buttons stay inside the card', async ({ page }) => {
    await openTab(page, DRYER_OPTIONS);
    const a = await card(page, 'dryer_anti_crease_power_cut').boundingBox();
    const b = await card(page, 'cycle_running_indicator').boundingBox();
    expect(Math.abs(a!.x - b!.x)).toBeLessThan(1);
    expect(b!.y).toBeGreaterThanOrEqual(a!.y + a!.height);
    for (const btn of await card(page, 'dryer_anti_crease_power_cut').locator('.wd-btn').all()) {
      const r = await btn.boundingBox();
      expect(r!.x + r!.width).toBeLessThanOrEqual(a!.x + a!.width + 0.5);
    }
  });

  test('the review dialog fits the screen: YAML scrolls inside it, the buttons stay in view', async ({ page }) => {
    const hostile = { ...DRYER, yaml: HOSTILE_YAML };
    await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': { blueprints: [hostile, INDICATOR] } });
    await card(page, 'dryer_anti_crease_power_cut').locator('[data-action="auto-bp-use"]').click();
    const vp = page.viewportSize()!;
    const box = await review(page).boundingBox();
    expect(box!.y).toBeGreaterThanOrEqual(0);
    expect(box!.y + box!.height).toBeLessThanOrEqual(vp.height + 0.5);
    expect(box!.x + box!.width).toBeLessThanOrEqual(vp.width + 0.5);
    // The long lines scroll inside the block, not the dialog or the page.
    const pre = await review(page).locator('.wd-bp-yaml').evaluate((el) => {
      const r = el.getBoundingClientRect();
      return { right: r.right, wide: el.scrollWidth > el.clientWidth };
    });
    expect(pre.wide).toBe(true);
    expect(pre.right).toBeLessThanOrEqual(box!.x + box!.width + 0.5);
    for (const a of ['cancel', 'ok']) {
      const r = await review(page).locator(`[data-maction="${a}"]`).boundingBox();
      expect(r!.y + r!.height).toBeLessThanOrEqual(vp.height + 0.5);
      expect(r!.x + r!.width).toBeLessThanOrEqual(box!.x + box!.width + 0.5);
    }
  });

  test('a long labelled automation row stays inside the card', async ({ page }) => {
    const name = 'Test Washer: cycle finished, tell everyone in the house at once';
    const hass = {
      ...HASS,
      states: { 'automation.wd': { entity_id: 'automation.wd', state: 'on', attributes: { id: 'a1', friendly_name: name } } },
      entities: { 'automation.wd': { entity_id: 'automation.wd', labels: ['wd_label'] } },
    };
    await openTab(page, { 'config/label_registry/list': [{ label_id: 'wd_label', name: 'WashData' }] }, hass,
      { automation: ['automation.wd'] });
    const row = page.locator('.wd-auto-row[data-autoid="a1"]');
    await expect(row.locator('.wd-auto-badge')).toBeVisible();
    // The whole name shows, wrapped, and the actions stay inside the list.
    await expect(row.locator('.wd-auto-name')).toHaveText(name);
    const c = await page.locator('.wd-auto-list').boundingBox();
    for (const el of [row.locator('.wd-auto-name'), row.locator('.wd-auto-edit'), row.locator('.wd-auto-del')]) {
      const r = await el.boundingBox();
      expect(r!.x + r!.width).toBeLessThanOrEqual(c!.x + c!.width + 0.5);
    }
  });

  test('the trigger list stays inside the card', async ({ page }) => {
    await openTab(page, DRYER_OPTIONS);
    await page.locator('[data-action="auto-toggle-triggers"]').click();
    const c = await page.locator('.wd-auto-card').boundingBox();
    const btns = await page.locator('.wd-auto-trig').all();
    expect(btns.length).toBeGreaterThan(10);
    for (const btn of btns) {
      const r = await btn.boundingBox();
      expect(r!.x).toBeGreaterThanOrEqual(c!.x - 0.5);
      expect(r!.x + r!.width).toBeLessThanOrEqual(c!.x + c!.width + 0.5);
    }
  });
});

test('PR #558 review: a failed refresh forgets what was installed', async ({ page }) => {
  // The installed copy may have changed since the last answer: unknown, so Add
  // reviews the YAML again instead of skipping it as installed.
  await openTab(page, { ...DRYER_OPTIONS, 'ha_washdata/blueprints/list': withDryer('same') });
  const dryer = card(page, 'dryer_anti_crease_power_cut');
  await expect(dryer.locator('.wd-bp-status')).toHaveText('Installed');
  await page.evaluate(() => {
    (window as any).__ws_handlers['ha_washdata/blueprints/list'] = () => { throw { code: 'timeout', message: 'down' }; };
  });
  await clickTab(page, 'status');
  await clickTab(page, 'automations');
  await expect(dryer).toBeVisible();
  await expect(dryer.locator('.wd-bp-status')).toHaveCount(0, { timeout: 8_000 });
  await dryer.locator('[data-action="auto-bp-use"]').click();
  await expect(review(page)).toHaveCount(1);
});
