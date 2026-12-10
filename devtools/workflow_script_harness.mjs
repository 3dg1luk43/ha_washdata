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
 *                     created_at, pull_request, files, comments, events, after_list,
 *                     before_get, fail }] }
 *   after_list: applied right after the item is first listed (issues or PRs).
 *   before_get: applied right before the item is first read by number.
 *   fail: { method: status } makes that call on the item throw (a 503, say).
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
    pull_request: it.pull_request || null,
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
const applyAfterList = () => {
  for (const it of items.values()) {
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
  return failIf(it, method);
};
const issueView = it => ({
  number: it.number, title: it.title, body: it.body, state: it.state,
  user: it.user, author_association: it.author_association, created_at: it.created_at,
  labels: it.labels.map(name => ({ name })),
  ...(it.pull_request ? { pull_request: it.pull_request } : {}),
});
const prView = it => ({ ...issueView(it), head: { sha: `sha${it.number}` } });

const github = {
  rest: {
    issues: {
      get: async ({ issue_number }) => ({ data: issueView(readByNumber(issue_number, 'get')) }),
      listForRepo: async ({ state = 'open', since }) => {
        const data = [...items.values()]
          .filter(it => state === 'all' || it.state === state)
          .filter(it => !since || it.created_at >= since)
          .map(issueView);
        applyAfterList();
        return { data };
      },
      addLabels: async ({ issue_number, labels }) => {
        const it = need(issue_number);
        for (const l of labels) if (!it.labels.includes(l)) it.labels.push(l);
        writes.push({ op: 'addLabels', number: it.number, labels });
      },
      removeLabel: async ({ issue_number, name }) => {
        const it = need(issue_number);
        if (!it.labels.includes(name)) {
          const e = new Error('Label does not exist');
          e.status = 404;
          throw e;
        }
        it.labels = it.labels.filter(l => l !== name);
        writes.push({ op: 'removeLabel', number: it.number, name });
      },
      listComments: async ({ issue_number }) => ({ data: [...failIf(need(issue_number), 'listComments').comments] }),
      listEvents: async ({ issue_number }) => ({ data: [...failIf(need(issue_number), 'listEvents').events] }),
      createComment: async ({ issue_number, body }) => {
        const it = need(issue_number);
        it.comments.push({ id: nextComment++, body, user: { login: 'github-actions[bot]', type: 'Bot' }, created_at: spec.now || '2026-12-10T00:00:00Z' });
        writes.push({ op: 'createComment', number: it.number, body });
      },
      updateComment: async ({ comment_id, body }) => {
        for (const it of items.values()) {
          const c = it.comments.find(x => x.id === comment_id);
          if (c) {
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
            it.comments.splice(i, 1);
            writes.push({ op: 'deleteComment', number: it.number });
            return;
          }
        }
      },
      update: async ({ issue_number, state }) => {
        const it = need(issue_number);
        if (state) it.state = state;
        writes.push({ op: 'update', number: it.number, state });
      },
    },
    pulls: {
      list: async ({ state = 'open' }) => {
        const data = [...items.values()]
          .filter(it => it.pull_request && (state === 'all' || it.state === state))
          .map(prView);
        applyAfterList();
        return { data };
      },
      get: async ({ pull_number }) => ({ data: prView(readByNumber(pull_number, 'pullsGet')) }),
      update: async ({ pull_number, state }) => {
        const it = need(pull_number);
        if (state) it.state = state;
        writes.push({ op: 'closePr', number: it.number, state });
      },
      listFiles: async ({ pull_number }) => ({
        data: failIf(need(pull_number), 'listFiles').files.map(filename => ({ filename })),
      }),
    },
    repos: {
      listReleases: async () => ({ data: spec.releases || [] }),
    },
  },
  paginate: async (fn, params) => (await fn(params)).data,
};
const core = {
  setFailed: m => { failed = String(m); },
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
}
const out = {};
for (const it of items.values()) {
  out[it.number] = { state: it.state, labels: it.labels, comments: it.comments.map(c => c.body) };
}
process.stdout.write(JSON.stringify({ writes, items: out, logs, failed }, null, 2));
