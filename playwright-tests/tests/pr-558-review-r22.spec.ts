import { test, expect } from '@playwright/test';
import { bootPanel } from '../helpers/panel';

test('Load more waits for a delete batch and reads from the stepped cursor', async ({ page }) => {
  // PR #558 review round 22: Load more during a bulk delete read from the old
  // cursor after the rows had already moved up server-side, so it skipped rows.
  await page.goto('/');
  await bootPanel(page, {});
  const got = await page.evaluate(async () => {
    const el: any = document.querySelector('ha-washdata-panel');
    const eid = el._devices[el._selIdx].entry_id;
    el._cycles = Array.from({ length: 25 }, (_, i) => ({ id: 'c' + (i + 1) }));
    el._refCycles = []; el._cycleOffset = 25; el._importedOffset = 0;
    let release: () => void = () => {};
    const gate = new Promise<void>(r => { release = r; });
    const reads: number[] = [];
    const orig = el._ws.bind(el);
    el._ws = async (msg: any) => {
      if (msg.type.endsWith('/delete_cycle')) { await gate; return { success: true }; }
      if (msg.type.endsWith('/get_device_cycles')) {
        reads.push(msg.offset);
        return { cycles: [], total: 48, has_more: true, reference_cycles: [], backfill_cycles: [], imported_has_more: false };
      }
      return orig(msg);
    };
    el._deleteCyclesWithUndo(eid, ['c1', 'c2']);
    const token = [...el._undoBuffer.keys()][0];
    const commit = el._commitDelete(token);
    const more = el._loadMoreCycles(eid);
    await new Promise(r => setTimeout(r, 50));
    const before = reads.length;
    release();
    await commit; await more;
    return { before, reads };
  });
  expect(got.before).toBe(0);
  expect(got.reads).toEqual([23]);
});
