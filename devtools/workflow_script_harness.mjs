/**
 * Run one github-script step of a workflow against an in-memory repository.
 *
 * GitHub Actions cannot run locally, so the caller (which has a YAML parser)
 * extracts the SHIPPED script text and passes it here with a repository state;
 * the script runs against a stubbed `github` / `context` / `core`, and every
 * write it makes is recorded. Used for validate_pr.yml and the template gate of
 * issue_validator.yml (devtools/issue_validator_harness.mjs covers the rest).
 *
 * Usage: node workflow_script_harness.mjs <spec.json>
 *   spec: { script, eventName, payload, owner, repo, now,
 *           items: [{ number, body, title, labels, state, user, author_association,
 *                     created_at, updated_at, pull_request, files, comments, events, after_list,
 *                     before_get, fail }] }
 *   after_list: applied right after a listing first returns the item (issues or PRs).
 *   before_get: applied right before the item is first read by number.
 *   after_files: applied right after the PR's files are first listed.
 *   head_sha / base_sha: the PR's head and base revisions (a push in a hook changes them).
 *   after_events: applied right after the item's events are listed for the
 *         ``after_events_at``-th time (default the first).
 *   after_read: { number, set }: ``set`` is applied to item ``number`` right after
 *         this item is first read by number (a PR edited while a linked issue is read).
 *   after_notice: applied right after the script's first comment on the item.
 *   after_comments: [{body, user?, author_association?}] posted right after the
 *         item's comments are listed for the ``after_comments_at``-th time (default
 *         the first): another run, or a maintainer, writing while this one runs.
 *         A ``github.paginate`` call is one listing: both comment hooks apply
 *         after its last page.
 *   after_comments_set: applied to the item at the same listing (the author edits
 *         the item while its comments are read).
 *   vanish_after_listing: the item's comments are deleted right after each listing
 *         (another run cleaning up): a later delete of one is a 404.
 *   fail: { method: status } makes that call on the item throw (a 503, say), before
 *         any side effect. Methods: get, pullsGet, listComments, listEvents, listFiles,
 *         addLabels, removeLabel, createComment, updateComment, deleteComment, update,
 *         pullsUpdate. Retry delays (setTimeout) fire at once.
 *   out : { writes: [...], items: {number: {state, labels, comments}}, logs, failed }
 */
import fs from 'node:fs';

const AsyncFn = Object.getPrototypeOf(async function () {}).constructor;

const spec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const owner = spec.owner || 'o';
const repo = spec.repo || 'r';
const items = new Map();
let nextComment = 1;
for (const it of spec.items || []) {
  items.set(it.number, {
    number: it.number,
    title: it.title || `item ${it.number}`,
    body: it.body ?? '',
    state: it.state || 'open',
    labels: [...(it.labels || [])],
    user: it.user || { login: 'contributor', type: 'User' },
    author_association: it.author_association || 'CONTRIBUTOR',
    created_at: it.created_at || spec.now || '2026-12-10T00:00:00Z',
    // GitHub's `since` filters on the last update, not the creation (PR #558 review).
    updated_at: it.updated_at || it.created_at || spec.now || '2026-12-10T00:00:00Z',
    pull_request: it.pull_request || null,
    // Kept, or a hook setting the same revision looks like a push (PR #558 review).
    head_sha: it.head_sha,
    base_sha: it.base_sha,
    files: it.files || [],
    events: (it.events || []).map(e => ({ ...e })),
    comments: (it.comments || []).map(c => ({
      id: nextComment++, body: c.body, user: c.user || { login: 'github-actions[bot]', type: 'Bot' },
      author_association: c.author_association || 'NONE',
      created_at: c.created_at || spec.now || '2026-12-10T00:00:00Z',
    })),
    // Applied right after the item is first listed: a change made while the
    // script runs (a maintainer adds a label after the sweep lists the issue).
    after_list: it.after_list || null,
    before_get: it.before_get || null,
    after_files: it.after_files || null,
    after_events: it.after_events || null,
    after_events_at: it.after_events_at || 1,
    events_reads: 0,
    after_read: it.after_read || null,
    after_comments: it.after_comments || null,
    after_comments_at: it.after_comments_at || 1,
    after_comments_set: it.after_comments_set || null,
    vanish_after_listing: !!it.vanish_after_listing,
    // Applied right after the script comments on the item: a maintainer labelling
    // the issue while the notice is posted.
    after_notice: it.after_notice || null,
    listings: 0,
    fail: it.fail || {},
  });
}
const writes = [];
const logs = [];
let failed = null;

const need = n => {
  const it = items.get(Number(n));
  if (!it) {
    const e = new Error(`Not Found: #${n}`);
    e.status = 404;
    throw e;
  }
  return it;
};
// A call the spec makes fail on this item (a 503 from GitHub, say).
const failIf = (it, method) => {
  const status = it.fail[method];
  if (status) {
    const e = new Error(`HTTP ${status}: ${method} #${it.number}`);
    e.status = status;
    throw e;
  }
  return it;
};
// Only the items the listing returned: a hook on another item waits for its own.
const applyAfterList = listed => {
  for (const it of listed) {
    if (it.after_list) {
      Object.assign(it, it.after_list);
      it.after_list = null;
    }
  }
};
const readByNumber = (n, method) => {
  const it = need(n);
  if (it.before_get) {
    Object.assign(it, it.before_get);
    it.before_get = null;
  }
  failIf(it, method);
  if (it.after_read) {
    const target = items.get(Number(it.after_read.number));
    if (target) Object.assign(target, it.after_read.set || {});
    it.after_read = null;
  }
  return it;
};
// A comment listing's page size (30 by default, at most 100) and one page of it.
const pageSize = perPage => Math.min(Math.max(1, perPage), 100);
const commentPage = (it, perPage, page) => {
  const size = pageSize(perPage);
  return it.comments.slice((page - 1) * size, page * size);
};
// What happens right after a whole listing of the item's comments; the hooks
// count listings, not pages.
const afterCommentListing = it => {
  it.listings += 1;
  // Another run deleted them right after this listing (PR #558 review).
  if (it.vanish_after_listing) it.comments = [];
  if (it.after_comments && it.listings >= it.after_comments_at) {
    for (const c of it.after_comments) {
      it.comments.push({
        id: nextComment++, body: c.body, user: c.user || { login: 'github-actions[bot]', type: 'Bot' },
        author_association: c.author_association || 'NONE',
        created_at: spec.now || '2026-12-10T00:00:00Z',
      });
    }
    it.after_comments = null;
  }
  if (it.after_comments_set && it.listings >= it.after_comments_at) {
    Object.assign(it, it.after_comments_set);
    it.after_comments_set = null;
  }
};
const issueView = it => ({
  number: it.number, title: it.title, body: it.body, state: it.state,
  user: it.user, author_association: it.author_association, created_at: it.created_at,
  updated_at: it.updated_at,
  labels: it.labels.map(name => ({ name })),
  ...(it.pull_request ? { pull_request: it.pull_request } : {}),
});
const prView = it => ({
  ...issueView(it),
  head: { sha: it.head_sha || `sha${it.number}` },
  base: { sha: it.base_sha || 'base0' },
});

const github = {
  rest: {
    issues: {
      get: async ({ issue_number }) => ({ data: issueView(readByNumber(issue_number, 'get')) }),
      listForRepo: async ({ state = 'open', since }) => {
        const listed = [...items.values()]
          .filter(it => state === 'all' || it.state === state)
          // As instants: as text, 12:00:00Z sorted after 12:00:00.500Z (PR #558 review).
          .filter(it => !since || Date.parse(it.updated_at) >= Date.parse(since));
        const data = listed.map(issueView);
        applyAfterList(listed);
        return { data };
      },
      addLabels: async ({ issue_number, labels }) => {
        const it = failIf(need(issue_number), 'addLabels');
        for (const l of labels) if (!it.labels.includes(l)) it.labels.push(l);
        writes.push({ op: 'addLabels', number: it.number, labels });
      },
      addAssignees: async ({ issue_number, assignees }) => {
        const it = failIf(need(issue_number), 'addAssignees');
        writes.push({ op: 'addAssignees', number: it.number, assignees });
      },
      removeLabel: async ({ issue_number, name }) => {
        const it = failIf(need(issue_number), 'removeLabel');
        if (!it.labels.includes(name)) {
          const e = new Error('Label does not exist');
          e.status = 404;
          throw e;
        }
        it.labels = it.labels.filter(l => l !== name);
        writes.push({ op: 'removeLabel', number: it.number, name });
      },
      // One page per call, as GitHub serves it (30 by default, at most 100):
      // ``github.paginate`` reads them all, a direct call only the first (PR #558
      // review). A direct call is one listing: its hooks apply after its page.
      listComments: async ({ issue_number, per_page = 30, page = 1 }) => {
        const it = failIf(need(issue_number), 'listComments');
        const data = commentPage(it, per_page, page);
        if (page === 1) afterCommentListing(it);
        return { data };
      },
      listEvents: async ({ issue_number }) => {
        const it = failIf(need(issue_number), 'listEvents');
        const data = [...it.events];
        it.events_reads += 1;
        if (it.after_events && it.events_reads >= it.after_events_at) {
          Object.assign(it, it.after_events);
          it.after_events = null;
        }
        return { data };
      },
      createComment: async ({ issue_number, body }) => {
        const it = failIf(need(issue_number), 'createComment');
        const id = nextComment++;
        it.comments.push({ id, body, user: { login: 'github-actions[bot]', type: 'Bot' }, created_at: spec.now || '2026-12-10T00:00:00Z' });
        writes.push({ op: 'createComment', number: it.number, body });
        if (it.after_notice) {
          Object.assign(it, it.after_notice);
          it.after_notice = null;
        }
        return { data: { id } };
      },
      updateComment: async ({ comment_id, body }) => {
        for (const it of items.values()) {
          const c = it.comments.find(x => x.id === comment_id);
          if (c) {
            failIf(it, 'updateComment');
            c.body = body;
            writes.push({ op: 'updateComment', number: it.number, body });
            return;
          }
        }
        throw new Error(`no comment ${comment_id}`);
      },
      deleteComment: async ({ comment_id }) => {
        for (const it of items.values()) {
          const i = it.comments.findIndex(x => x.id === comment_id);
          if (i >= 0) {
            failIf(it, 'deleteComment');
            it.comments.splice(i, 1);
            writes.push({ op: 'deleteComment', number: it.number });
            return;
          }
        }
        // Already gone (another run deleted it): GitHub answers 404, which the
        // workflows tolerate (PR #558 review).
        const e = new Error(`no comment ${comment_id}`);
        e.status = 404;
        throw e;
      },
      update: async ({ issue_number, state }) => {
        const it = failIf(need(issue_number), 'update');
        if (state) it.state = state;
        writes.push({ op: 'update', number: it.number, state });
      },
    },
    pulls: {
      list: async ({ state = 'open' }) => {
        const listed = [...items.values()]
          .filter(it => it.pull_request && (state === 'all' || it.state === state));
        const data = listed.map(prView);
        applyAfterList(listed);
        return { data };
      },
      get: async ({ pull_number }) => ({ data: prView(readByNumber(pull_number, 'pullsGet')) }),
      update: async ({ pull_number, state }) => {
        const it = failIf(need(pull_number), 'pullsUpdate');
        if (state) it.state = state;
        writes.push({ op: 'closePr', number: it.number, state });
      },
      listFiles: async ({ pull_number }) => {
        const it = failIf(need(pull_number), 'listFiles');
        // A name, or a record carrying a rename's previous_filename (PR #558 review).
        const data = it.files.map(f => (typeof f === 'string' ? { filename: f } : { ...f }));
        if (it.after_files) {
          Object.assign(it, it.after_files);
          it.after_files = null;
        }
        return { data };
      },
    },
    repos: {
      listReleases: async () => ({ data: spec.releases || [] }),
    },
  },
  // The whole paginated listing is one listing: its hooks apply after the last
  // page, so a comment posted meanwhile shows only in the next one (PR #558 review).
  paginate: async (fn, params) => {
    if (fn !== github.rest.issues.listComments) return (await fn(params)).data;
    const perPage = (params && params.per_page) || 30;
    const out = [];
    let it = null;
    for (let page = 1; ; page += 1) {
      it = failIf(need(params.issue_number), 'listComments');
      const data = commentPage(it, perPage, page);
      out.push(...data);
      if (data.length < pageSize(perPage)) break;
    }
    afterCommentListing(it);
    return out;
  },
};
const outputs = {};
const core = {
  setFailed: m => { failed = String(m); },
  setOutput: (k, v) => { outputs[k] = String(v); },
  warning: m => logs.push(`warning: ${m}`),
  info: m => logs.push(String(m)),
};
const context = {
  eventName: spec.eventName,
  repo: { owner, repo },
  payload: spec.payload || {},
};

const origLog = console.log;
const origWarn = console.warn;
console.log = (...a) => logs.push(a.map(String).join(' '));
console.warn = (...a) => logs.push(`warn: ${a.map(String).join(' ')}`);
const origSetTimeout = globalThis.setTimeout;
// A retry's back-off fires at once: the script's waits are not what is tested.
globalThis.setTimeout = (fn, _ms, ...args) => origSetTimeout(fn, 0, ...args);
// The step's `env:` (the workflow passes job outputs to a script this way).
for (const [k, v] of Object.entries(spec.env || {})) process.env[k] = String(v);
try {
  if (spec.now) {
    const fixed = new Date(spec.now).getTime();
    const RealDate = Date;
    globalThis.Date = class extends RealDate {
      constructor(...a) { super(...(a.length ? a : [fixed])); }
      static now() { return fixed; }
    };
  }
  await new AsyncFn('github', 'context', 'core', spec.script)(github, context, core);
} finally {
  console.log = origLog;
  console.warn = origWarn;
  globalThis.setTimeout = origSetTimeout;
}
const out = {};
for (const it of items.values()) {
  out[it.number] = { state: it.state, labels: it.labels, comments: it.comments.map(c => c.body) };
}
process.stdout.write(JSON.stringify({ writes, items: out, logs, failed, outputs }, null, 2));
