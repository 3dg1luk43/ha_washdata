// WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
// Copyright (C) 2026 Lukas Bandura
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as published
// by the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
const CARD_TAG = "ha-washdata-card";
const EDITOR_TAG = "ha-washdata-card-editor";
const DOMAIN = "ha_washdata";

// Gesture timing (ms) and movement tolerance (px) for tap / hold / double-tap,
// chosen to match Home Assistant's own action handler conventions.
const HOLD_MS = 500;
const DOUBLE_TAP_MS = 250;
const TAP_MOVE_TOLERANCE = 10;

// Sibling entities of a WashData device are resolved from the device registry by
// their stable translation_key (which never changes even if the user renames the
// entity), so pointing the card at any one entity auto-wires all the rest.
const ROLE_TKEYS = {
  state: "washer_state",
  program: "washer_program",
  time: "time_remaining",
  progress: "cycle_progress",
  power: "current_power",
  energy: "energy_total",
  phase: "current_phase",
  // #544: the Detail layout's optional fields.
  elapsed: "elapsed_time",
  last_duration: "last_cycle_duration",
  last_energy: "last_cycle_energy",
  last_cost: "last_cycle_cost",
  cycles: "cycle_count",
};
const BUTTON_TKEYS = {
  pause: "pause_cycle",
  resume: "resume_cycle",
  terminate: "force_end_cycle",
  cancel: "cancel_cycle",
  unload: "mark_unloaded",
  record_start: "record_start",
  record_stop: "record_stop",
};
const BUTTON_ICONS = {
  pause: "mdi:pause",
  resume: "mdi:play",
  terminate: "mdi:flag-checkered",
  cancel: "mdi:cancel",
  unload: "mdi:basket-check-outline",
  record_start: "mdi:record-circle-outline",
  record_stop: "mdi:stop-circle-outline",
  open_panel: "mdi:open-in-new",
};
const BUTTON_ORDER = ["pause", "resume", "terminate", "cancel", "unload", "record_start", "record_stop", "program", "open_panel"];

const ACTIVE_STATES = ["running", "paused", "user_paused", "ending", "starting", "anti_wrinkle"];
// States where button.py's PauseCycleButton is available, so the card must not
// grey out Pause where the backend would accept it. An auto-detected "paused"
// is pausable: async_pause_cycle turns it into a user pause that survives the
// power drop.
const PAUSABLE_STATES = ["running", "starting", "paused", "ending"];
const INACTIVE_STATES = ["off", "unknown", "unavailable", "idle"];
const SPARK_MAX_POINTS = 60;

// ── Shared, module-level resource caches ────────────────────────────────────
// One WebSocket round-trip per HA connection for the shared display constants
// (STATE_COLORS is the single source of truth in const.py), and one fetch per
// language for the panel translation dictionaries the card reuses for its own
// chrome. Both are shared across every card instance on the page.
const _constantsCache = new WeakMap(); // hass.connection -> Promise<{stateColors}>
function loadConstants(hass) {
  const conn = hass && hass.connection;
  if (!conn) return Promise.resolve({ stateColors: {} });
  if (_constantsCache.has(conn)) return _constantsCache.get(conn);
  const p = hass
    .callWS({ type: DOMAIN + "/get_constants" })
    .then((c) => ({ stateColors: (c && c.state_colors) || {} }))
    .catch(() => ({ stateColors: {} }));
  _constantsCache.set(conn, p);
  return p;
}

const _panelTrans = {}; // lang -> dict
const _panelTransPending = {}; // lang -> Promise
// The card is loaded as ha-washdata-card.js?v=<cache buster>; reuse it for the
// translation files, as the panel does. Without it HA serves them with a 31-day
// cache, so an upgraded card kept last release's strings (audit UI-17).
const _CARD_VERSION = (() => {
  try { return new URL(import.meta.url).searchParams.get("v") || ""; }
  catch (_) { return ""; }
})();
function _panelTransUrl(lang) {
  const base = "/" + DOMAIN + "/panel-translations/" + encodeURIComponent(lang) + ".json";
  return _CARD_VERSION ? base + "?v=" + encodeURIComponent(_CARD_VERSION) : base;
}
async function _fetchPanelLang(lang) {
  if (!lang) return null;
  const candidates = [lang];
  const dash = lang.indexOf("-");
  if (dash > 0) candidates.push(lang.slice(0, dash));
  for (const cand of candidates) {
    try {
      const r = await fetch(_panelTransUrl(cand));
      if (r.ok) {
        const j = await r.json();
        if (j && typeof j === "object") return j;
      }
    } catch (_) {
      /* try next candidate */
    }
  }
  return null;
}
async function loadPanelLang(lang) {
  if (!lang || _panelTrans[lang]) return;
  if (_panelTransPending[lang]) {
    await _panelTransPending[lang];
    return;
  }
  const p = _fetchPanelLang(lang).then((d) => {
    if (d) _panelTrans[lang] = d;
  });
  _panelTransPending[lang] = p;
  await p;
}

class WashDataCard extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._cfg = null;
    this._hass = null;
    this._builtSig = null; // structure signature the current shell was built for
    this._constantsLoaded = false;
    this._langEnsured = "";
    this._constants = null;
    // Rolling in-memory buffer of {t, w} power samples for the live sparkline.
    this._spark = [];
    this._sparkState = null;
    // Gesture state for tap / hold / double-tap recognition.
    this._holdTimer = null;
    this._holdTriggered = false;
    this._tapTimer = null;
    this._lastTapTime = 0;
    this._pointerStart = null;
    this._pointerCanceled = false;
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onPointerCancel = this._onPointerCancel.bind(this);
  }

  static getStubConfig() {
    return {
      entity: "sensor.washing_machine_state",
      layout: "tile",
      tap_action: { action: "more-info" },
      hold_action: { action: "none" },
      double_tap_action: { action: "none" },
    };
  }

  static getConfigElement() {
    return document.createElement(EDITOR_TAG);
  }

  setConfig(config) {
    if (!config) throw new Error("Invalid configuration");
    const layout = config.layout || "tile";
    if (layout !== "glance" && !config.entity) {
      throw new Error("Please define an entity");
    }
    if (layout === "glance" && !(Array.isArray(config.entities) && config.entities.length) && !config.entity) {
      throw new Error("Please define entities for the glance layout");
    }
    // A resume stamp belongs to the appliance it was taken on (PR #558 review).
    if (!this._cfg || this._cfg.entity !== config.entity) { this._resumeAt = undefined; this._wasStill = false; }
    this._cfg = { ...config, layout };
    // An armed Mark done belongs to the appliance and config it was armed on; so
    // does a failed one's message (PR #558 review). A call still running stays
    // tracked by its appliance and task until it settles: a display edit must not
    // let the same task be logged twice (PR #558 review).
    if (this._maintArmTimer) clearTimeout(this._maintArmTimer);
    this._maintArmTimer = null;
    this._maintArmed = null;
    this._maintGen = (this._maintGen || 0) + 1;
    this._maintError = null;
    // Rebuild the shell when the structural signature changes - not only on a
    // layout switch, but also when the progress bar, sparkline, buttons, or the
    // glance entity count change (HA reuses the element and re-calls setConfig on
    // editor edits / Lovelace reloads). Otherwise the _update* helpers early-return
    // because their elements don't exist and the new options only appear after a
    // layout switch or page reload (removed entities also leave orphan glance rows).
    if (this._builtSig !== this._structureSig()) {
      this._builtSig = null;
      if (this.shadowRoot) this.shadowRoot.innerHTML = "";
    }
    this._render();
  }

  // Signature of every config field that changes which elements the shell emits
  // (see _buildTile/_buildDetail/_buildGlance). A change here forces a rebuild.
  _structureSig() {
    const c = this._cfg || {};
    const f = this._flags();
    const layout = c.layout || "tile";
    return [
      layout,
      f.showBar ? "bar" : "",
      f.showSparkline ? "spark" : "",
      f.buttons.join("+"),
      layout === "glance" ? String(this._glanceEntities().length) : "",
      f.maintenance !== "off" ? "maint:" + f.maintenance + (f.maintTop ? ":top" : ":bottom") + (f.markDone ? ":rw" : ":ro") : "",
      // _attachGestures makes the card focusable only when it has a tap action.
      c.tap_action && c.tap_action.action === "none" ? "notap" : "",
    ].join("|");
  }

  set hass(hass) {
    this._hass = hass;
    this._ensureResources();
    this._render();
  }

  // Reserve enough vertical space for whatever the detail layout is showing, so
  // the sections-view grid (which clips to the reserved rows) never cuts off the
  // action buttons or the sparkline at the bottom of the card.
  _detailRows() {
    const f = this._flags();
    let rows = 2; // header + progress bar + meta chips (content-hugging card)
    if (f.buttons.length) rows += 1;
    if (f.showSparkline) rows += 1;
    // #544: the optional chips wrap to a second line when several are on.
    if ([f.showElapsed, f.showFinish, f.showLastCycle, f.showUsage].filter(Boolean).length >= 2) rows += 1;
    if (f.maintenance !== "off") {
      // ~38 px a task row and ~16 px for the section's rule and padding, 64 px a
      // grid row. Before hass arrives, or "all" with nothing to list, one row.
      const n = this._hass ? this._maintTasks().length : 1;
      if (n) rows += Math.ceil((38 * n + 16) / 64);
      else if (f.maintenance === "all") rows += 1;
    }
    return rows;
  }

  getCardSize() {
    const layout = this._cfg && this._cfg.layout;
    if (layout === "detail") return this._detailRows();
    if (layout === "glance") return this._glanceEntities().length || 1;
    return 1;
  }

  getGridOptions() {
    const layout = this._cfg && this._cfg.layout;
    if (layout === "detail") {
      const rows = this._detailRows();
      return { rows, min_rows: rows, columns: 12, min_columns: 6 };
    }
    if (layout === "glance") {
      const n = Math.max(1, this._glanceEntities().length);
      return { rows: n, min_rows: 1, columns: 12, min_columns: 6 };
    }

    return { rows: 1, min_rows: 1, columns: 6, min_columns: 3 };
  }

  disconnectedCallback() {
    this._clearHoldTimer();
    if (this._tapTimer) {
      window.clearTimeout(this._tapTimer);
      this._tapTimer = null;
    }
  }

  // ── Localization ──────────────────────────────────────────────────────────
  _lang() {
    const raw =
      (this._hass && this._hass.locale && this._hass.locale.language) ||
      (this._hass && this._hass.language) ||
      "en";
    return typeof raw === "string" && raw ? raw : "en";
  }

  _tLookup(key, lang) {
    const dict = _panelTrans[lang];
    if (!dict) return null;
    const val = key.split(".").reduce((o, k) => (o && o[k] !== undefined ? o[k] : null), dict);
    return val && typeof val === "string" ? val : null;
  }

  _t(key, vars, fallback) {
    const lang = this._lang();
    // Plurals as the panel picks them: a numeric `count` (else `n`) selects
    // key_<category>, then key_other, then the plain key (PR #558 review).
    const c = vars && (typeof vars.count === "number" ? vars.count : vars.n);
    const plural = (l) => {
      if (typeof c !== "number" || !isFinite(c)) return null;
      let cat = "other";
      try { cat = new Intl.PluralRules(l).select(c); } catch (_e) { /* unknown locale */ }
      return this._tLookup(key + "_" + cat, l) || (cat !== "other" ? this._tLookup(key + "_other", l) : null);
    };
    let s = (lang && (plural(lang) || this._tLookup(key, lang)))
      || plural("en") || this._tLookup(key, "en") || fallback || key;
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        s = s.replace(new RegExp("\\{" + k + "\\}", "g"), () => String(v));
      }
    }
    return s;
  }

  _ensureResources() {
    if (!this._hass) return;
    const lang = this._lang();
    const needsConstants = !this._constantsLoaded;
    const needsLang = lang !== this._langEnsured;
    if (!needsConstants && !needsLang) return;
    const tasks = [];
    if (needsConstants) {
      this._constantsLoaded = true;
      tasks.push(
        loadConstants(this._hass).then((c) => { this._constants = c; }),
        loadPanelLang("en"),
      );
    }
    if (needsLang) {
      this._langEnsured = lang;
      if (lang && lang !== "en") tasks.push(loadPanelLang(lang));
    }
    Promise.all(tasks)
      .then(() => {
        // The maintenance section's signature already holds the language: without
        // this its English fallbacks stayed after the dictionary loaded.
        this._maintSig = null;
        this._update();
      })
      .catch(() => {
        /* card degrades gracefully to English fallbacks + theme colors */
      });
  }

  // ── Entity discovery ──────────────────────────────────────────────────────
  // Memoised per registry object: HA replaces `hass.entities` only when the entity
  // registry changes, but calls `set hass` on every state change in the house, and
  // each call walked the whole registry once per card (audit UI-16). Results from
  // the suffix fallback read live states, so only registry-resolved roles are kept.
  _resolveRoles(primaryEntity) {
    const reg = (this._hass && this._hass.entities) || null;
    const key = primaryEntity || (this._cfg && this._cfg.entity) || "";
    let c = this._rolesCache;
    if (!c || c.reg !== reg || c.cfg !== this._cfg) {
      c = this._rolesCache = { reg, cfg: this._cfg, map: new Map() };
    }
    if (c.map.has(key)) return c.map.get(key);
    const roles = this._computeRoles(primaryEntity);
    // A role the suffix fallback had to look for in live states may appear later
    // without a registry change, so such a result is recomputed, never cached.
    if (reg && roles._deviceId && !roles._fromStates) c.map.set(key, roles);
    return roles;
  }

  _computeRoles(primaryEntity) {
    const hass = this._hass;
    const cfg = this._cfg || {};
    const reg = (hass && hass.entities) || {};
    const primary = primaryEntity || cfg.entity;
    const primaryReg = reg[primary];
    const deviceId = cfg.device_id || (primaryReg && primaryReg.device_id) || null;

    const roles = { state: primary };
    const buttons = {};
    let selectEntity = null;

    if (deviceId) {
      for (const [eid, ent] of Object.entries(reg)) {
        if (!ent || ent.device_id !== deviceId) continue;
        if (ent.platform && ent.platform !== DOMAIN) continue;
        const tk = ent.translation_key;
        // Display roles are always sensors; restrict the match so a like-named
        // entity in another domain can never hijack a display role.
        if (eid.startsWith("sensor.")) {
          for (const [role, want] of Object.entries(ROLE_TKEYS)) {
            if (tk === want && !roles[role]) roles[role] = eid;
          }
        }
        for (const [btn, want] of Object.entries(BUTTON_TKEYS)) {
          if (tk === want && !buttons[btn]) buttons[btn] = eid;
        }
        if (!selectEntity && eid.startsWith("select.")) selectEntity = eid;
        // #544: the device's maintenance reminders, for the Maintenance layout.
        if (!roles.maintenance && eid.startsWith("binary_sensor.") && tk === "maintenance_due") {
          roles.maintenance = eid;
        }
      }
    }

    // Legacy explicit overrides always win over auto-discovery.
    if (cfg.program_entity) roles.program = cfg.program_entity;
    if (cfg.time_entity) roles.time = cfg.time_entity;
    if (cfg.pct_entity) roles.progress = cfg.pct_entity;
    if (cfg.power_entity) roles.power = cfg.power_entity;
    if (cfg.energy_entity) roles.energy = cfg.energy_entity;
    if (cfg.phase_entity) roles.phase = cfg.phase_entity;

    // Suffix fallback for the common case where the primary is the state sensor
    // but the registry lookup came up empty (e.g. template entity, no device).
    let fromStates = false;
    if (!roles.time || !roles.progress || !roles.program) {
      const m = /^sensor\.(.+)_state$/.exec(primary);
      if (m) {
        fromStates = true;
        const base = "sensor." + m[1] + "_";
        const st = hass && hass.states;
        const guess = (suffix) => (st && st[base + suffix] ? base + suffix : null);
        roles.time = roles.time || guess("time_remaining");
        roles.progress = roles.progress || guess("cycle_progress");
        roles.program = roles.program || guess("program");
      }
    }

    roles._buttons = buttons;
    roles._select = selectEntity;
    roles._deviceId = deviceId;
    roles._fromStates = fromStates;
    return roles;
  }

  // ── View model ────────────────────────────────────────────────────────────
  _fmtState(stateObj) {
    if (!stateObj) return "";
    const hass = this._hass;
    if (hass && typeof hass.formatEntityState === "function") {
      try {
        return hass.formatEntityState(stateObj);
      } catch (_) {
        /* fall through */
      }
    }
    const s = stateObj.state || "";
    return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  }

  _vm(roles) {
    const hass = this._hass;
    const cfg = this._cfg;
    const states = hass.states;
    const stateObj = states[roles.state];
    if (!stateObj) {
      return { missing: true, missingEntity: roles.state };
    }

    const sk = String(stateObj.state || "").toLowerCase();
    const isInactive = INACTIVE_STATES.includes(sk);
    const isActive = ACTIVE_STATES.includes(sk);
    const attr = stateObj.attributes || {};

    // Program: prefer the dedicated program entity, then the state sensor's guess.
    let program = "";
    const progObj = roles.program ? states[roles.program] : null;
    if (progObj) {
      const pv = String(progObj.state || "").toLowerCase();
      if (!["unknown", "none", "off", "unavailable", ""].includes(pv)) program = this._fmtState(progObj);
    }
    if (!program && attr.current_program_guess) {
      const pv = String(attr.current_program_guess).toLowerCase();
      if (!["unknown", "none", "off", "unavailable"].includes(pv)) program = attr.current_program_guess;
    }

    // Phase: dedicated phase entity, else the program sensor's active_phase attr.
    let phase = "";
    const phaseObj = roles.phase ? states[roles.phase] : null;
    if (phaseObj) {
      const pv = String(phaseObj.state || "").toLowerCase();
      if (!["unknown", "none", "off", "unavailable", ""].includes(pv)) phase = this._fmtState(phaseObj);
    }
    if (!phase && progObj && progObj.attributes && progObj.attributes.active_phase) {
      phase = progObj.attributes.active_phase;
    }

    // Sub-state (e.g. "Running (Rinsing)" -> "Rinsing"), shown instead of the state
    // only when it says more than the state: the detector's default sub_state is the
    // state name in English ("Running"), which hid the localized state (#526).
    let subState = "";
    if (sk === "running" && attr.sub_state) {
      const m = String(attr.sub_state).match(/Running \((.*)\)/);
      const s = String(m && m[1] ? m[1] : attr.sub_state).trim();
      if (s.toLowerCase() !== sk) subState = s;
    }

    // Progress percentage.
    let pct = null;
    const pctObj = roles.progress ? states[roles.progress] : null;
    if (pctObj && !isNaN(parseFloat(pctObj.state))) {
      pct = Math.max(0, Math.min(100, Math.round(parseFloat(pctObj.state))));
    }

    // Remaining time (respects the entity's Display Precision + unit, #354).
    let timeText = "";
    const timeObj = roles.time ? states[roles.time] : null;
    if (timeObj && !INACTIVE_STATES.includes(String(timeObj.state).toLowerCase())) {
      if (hass && typeof hass.formatEntityState === "function") {
        timeText = this._fmtState(timeObj);
      } else if (!isNaN(parseFloat(timeObj.state))) {
        timeText = timeObj.state + " " + this._t("card.min", null, "min");
      } else {
        timeText = timeObj.state;
      }
    }

    // Projected energy + cost (live on the progress entity while running).
    let energyText = "";
    let costText = "";
    if (pctObj && pctObj.attributes) {
      const kwh = pctObj.attributes.projected_energy_kwh;
      if (kwh !== undefined && kwh !== null) energyText = kwh + " kWh";
      const cost = pctObj.attributes.projected_cost;
      if (cost !== undefined && cost !== null) costText = this._fmtCost(cost);
    }

    // Current power.
    let powerW = null;
    const powerObj = roles.power ? states[roles.power] : null;
    if (powerObj && !isNaN(parseFloat(powerObj.state))) powerW = parseFloat(powerObj.state);

    // Overrun / anomaly (visible-only; never a notification).
    let anomaly = null;
    if (attr.cycle_anomaly && attr.cycle_anomaly !== "none") {
      anomaly = { kind: attr.cycle_anomaly, ratio: attr.overrun_ratio };
    }

    // #580: the door sensor the state sensor names (`door_entity`); null without
    // one, or while it is unavailable or unknown.
    let doorOpen = null;
    const doorObj = attr.door_entity ? states[attr.door_entity] : null;
    if (doorObj && (doorObj.state === "on" || doorObj.state === "off")) doorOpen = doorObj.state === "on";

    // #579: live water from the meter and flow sensor the state sensor names, with the
    // factors that turn their states into litres and L/min. Each part only with its
    // entity, factor and a numeric state in the unit the factor was made for; "so far"
    // also needs the cycle's start reading.
    const waterText = isActive ? this._waterLiveText(attr, states) : "";

    const color = this._stateColor(sk, isActive, cfg.active_color);

    return {
      missing: false,
      sk,
      stateObj,
      isInactive,
      isActive,
      isRunning: sk === "running",
      stateLabel: this._fmtState(stateObj),
      color,
      program,
      phase,
      subState,
      pct,
      timeText,
      energyText,
      costText,
      powerW,
      anomaly,
      doorOpen,
      waterText,
      buttons: roles._buttons || {},
      select: roles._select || null,
    };
  }

  _waterLiveText(attr, states) {
    const num = (id, unit) => {
      const o = id ? states[id] : null;
      if (!o || o.state == null || String(o.state).trim() === "") return null;
      const u = o.attributes && typeof o.attributes.unit_of_measurement === "string" ? o.attributes.unit_of_measurement : null;
      if (u !== (unit == null ? null : unit)) return null;
      const n = Number(o.state);
      return isFinite(n) ? n : null;
    };
    const parts = [];
    const flow = attr.water_flow_factor != null ? num(attr.water_flow_entity, attr.water_flow_unit) : null;
    if (flow !== null) parts.push(this._fmtWater(flow * attr.water_flow_factor, 1, true));
    const meter = attr.water_meter_factor != null && attr.water_start_l != null
      ? num(attr.water_meter_entity, attr.water_meter_unit) : null;
    // Negative: the meter was reset mid-cycle. No figure rather than a wrong one.
    const soFar = meter !== null ? Math.round((meter * attr.water_meter_factor - attr.water_start_l) * 10) / 10 : null;
    if (soFar !== null && soFar >= 0) {
      const v = this._fmtWater(Math.abs(soFar), 0);
      parts.push(this._t("card.water_so_far", { v }, v + " so far"));
    }
    return parts.join(" · ");
  }

  // Litres (L/min with `perMin`) in HA's volume unit: L, or gal on US customary units.
  _fmtWater(litres, digits, perMin) {
    const us = this._hass && this._hass.config && this._hass.config.unit_system;
    const gal = !!us && us.volume === "gal";
    const v = gal ? litres / 3.785411784 : litres;
    let txt;
    try {
      txt = new Intl.NumberFormat(this._lang(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v);
    } catch (_e) {
      txt = v.toFixed(digits);
    }
    return txt + " " + (gal ? "gal" : "L") + (perMin ? "/min" : "");
  }

  _fmtCost(cost) {
    const hass = this._hass;
    const currency = hass && hass.config && hass.config.currency;
    if (currency) {
      try {
        return new Intl.NumberFormat(this._lang(), { style: "currency", currency }).format(Number(cost));
      } catch (_) {
        /* fall through */
      }
    }
    return String(cost);
  }

  _stateColor(sk, isActive, override) {
    // Honour an explicit per-card override colour first (legacy active_color).
    if (isActive && override) {
      if (Array.isArray(override)) {
        const [r, g, b] = override;
        return { fg: "rgb(" + r + "," + g + "," + b + ")", bg: "rgba(" + r + "," + g + "," + b + ",0.2)" };
      }
      return { fg: override, bg: "rgba(128,128,128,0.15)" };
    }
    const colors = (this._constants && this._constants.stateColors) || {};
    const c = colors[sk];
    if (c) return { fg: c, bg: this._alpha(c, sk) };
    // Fallback to theme semantics when constants have not loaded yet.
    if (INACTIVE_STATES.includes(sk)) {
      return { fg: "var(--disabled-text-color, grey)", bg: "rgba(128,128,128,0.1)" };
    }
    return { fg: "var(--primary-color)", bg: "rgba(var(--rgb-primary-color, 33,150,243),0.2)" };
  }

  _alpha(cssColor, sk) {
    // The STATE_COLORS values are "var(--x, #hex)" strings; a translucent tint is
    // built from the hex fallback so the icon chip reads on any theme.
    const hex = /#([0-9a-fA-F]{6})/.exec(cssColor);
    if (hex) {
      const n = parseInt(hex[1], 16);
      const r = (n >> 16) & 255;
      const g = (n >> 8) & 255;
      const b = n & 255;
      return "rgba(" + r + "," + g + "," + b + ",0.18)";
    }
    return INACTIVE_STATES.includes(sk) ? "rgba(128,128,128,0.1)" : "rgba(128,128,128,0.15)";
  }

  _deviceTypeIcon() {
    const hass = this._hass;
    const cfg = this._cfg;
    if (cfg.icon) return cfg.icon;
    const stateObj = hass && hass.states[cfg.entity];
    if (stateObj && stateObj.attributes && stateObj.attributes.icon) return stateObj.attributes.icon;
    return "mdi:washing-machine";
  }

  _titleText() {
    const cfg = this._cfg;
    if (cfg.title) return cfg.title;
    const hass = this._hass;
    const reg = (hass && hass.entities) || {};
    const devices = (hass && hass.devices) || {};
    const ent = reg[cfg.entity];
    if (ent && ent.device_id && devices[ent.device_id]) {
      const dev = devices[ent.device_id];
      const name = dev.name_by_user || dev.name;
      if (name) return name;
    }
    const stateObj = hass && hass.states[cfg.entity];
    if (stateObj && stateObj.attributes && stateObj.attributes.friendly_name) {
      return String(stateObj.attributes.friendly_name).replace(/ (State|Status)$/i, "");
    }
    return "WashData";
  }

  _flags() {
    const c = this._cfg || {};
    return {
      showState: c.show_state !== false,
      showProgram: c.show_program !== false,
      showDetails: c.show_details !== false, // tile: show the time / percentage line
      showBar: c.show_progress_bar !== false,
      showPhase: c.show_phase !== false,
      showEnergy: c.show_energy !== false,
      showAnomaly: c.show_anomaly !== false,
      showDoor: c.show_door !== false, // #580
      showWater: c.show_water !== false, // #579
      showSparkline: !!c.show_sparkline,
      // #544: Detail's extra fields and its maintenance section.
      showPower: c.show_power !== false,
      showElapsed: !!c.show_elapsed,
      showFinish: !!c.show_finish_time,
      showLastCycle: !!c.show_last_cycle,
      showUsage: !!c.show_usage,
      maintenance: c.maintenance === "due" || c.maintenance === "all" ? c.maintenance : "off",
      maintTop: c.maintenance_position === "top",
      markDone: c.maintenance_mark_done !== false,
      displayMode: c.display_mode || "time",
      buttons: Array.isArray(c.buttons) ? c.buttons.filter((b) => BUTTON_ORDER.includes(b)) : [],
    };
  }

  // ── Rendering ─────────────────────────────────────────────────────────────
  _render() {
    if (!this.shadowRoot || !this._cfg) return;
    const sig = this._structureSig();
    if (this._builtSig !== sig) {
      this._build(this._cfg.layout || "tile");
      this._builtSig = sig;
    }
    this._update();
  }

  _baseStyle() {
    return (
      ":host{display:block;height:100%}" +
      "[role=button]:focus-visible{outline:2px solid var(--primary-color);outline-offset:2px}" +
      "ha-card{padding:0;background:var(--ha-card-background,var(--card-background-color,white));" +
      "border-radius:var(--ha-card-border-radius,12px);box-shadow:var(--ha-card-box-shadow,none);" +
      "overflow:hidden;cursor:pointer;height:100%;box-sizing:border-box;" +
      "border:var(--ha-card-border-width,1px) solid var(--ha-card-border-color,var(--divider-color))}" +
      ".icon-container{border-radius:12px;display:flex;align-items:center;justify-content:center;flex-shrink:0;" +
      "transition:background-color .3s,color .3s;position:relative}" +
      "ha-icon{--mdc-icon-size:24px}" +
      ".primary{font-weight:500;color:var(--primary-text-color);white-space:nowrap;text-overflow:ellipsis;overflow:hidden;line-height:1.2}" +
      ".secondary{color:var(--secondary-text-color);white-space:nowrap;text-overflow:ellipsis;overflow:hidden;line-height:1.2}" +
      ".bar{height:4px;border-radius:2px;background:var(--divider-color,rgba(128,128,128,.25));overflow:hidden}" +
      ".bar>i{display:block;height:100%;width:0;border-radius:2px;transition:width .5s ease,background-color .3s}" +
      ".chip{display:inline-flex;align-items:center;gap:4px;font-size:12px;padding:1px 8px;border-radius:10px;" +
      "background:rgba(128,128,128,.14);color:var(--secondary-text-color);white-space:nowrap}" +
      ".chip.warn{background:rgba(255,152,0,.16);color:var(--warning-color,#ff9800)}" +
      ".acts{display:flex;gap:4px;align-items:center}" +
      ".wd-act{border:none;background:rgba(128,128,128,.12);color:var(--primary-text-color);border-radius:10px;" +
      "width:34px;height:34px;display:flex;align-items:center;justify-content:center;cursor:pointer;padding:0}" +
      ".wd-act:hover{background:rgba(128,128,128,.22)}" +
      ".wd-act[disabled]{opacity:.35;pointer-events:none}" +
      ".wd-act ha-icon{--mdc-icon-size:20px}" +
      "select.wd-prog{max-width:150px;font:inherit;color:var(--primary-text-color);background:var(--secondary-background-color);" +
      "border:1px solid var(--divider-color);border-radius:8px;padding:4px 6px}"
    );
  }

  _build(layout) {
    if (layout === "detail") return this._buildDetail();
    if (layout === "glance") return this._buildGlance();
    return this._buildTile();
  }

  _attachGestures(cardEl, keyEl = cardEl) {
    // Keyboard: focusable with Enter / Space running the tap action, as HA's own
    // tile card does (audit UI-17: pointer-only until 0.5.8). `keyEl` carries the
    // button role: a card holding its own buttons or program selector passes a
    // part without them, since a role="button" may not contain interactive controls.
    const tapCfg = (this._cfg && this._cfg.tap_action) || { action: "more-info" };
    if (tapCfg.action !== "none") {
      keyEl.tabIndex = 0;
      keyEl.setAttribute("role", "button");
      keyEl.addEventListener("keydown", (ev) => {
        if (ev.target !== keyEl || (ev.key !== "Enter" && ev.key !== " ")) return;
        ev.preventDefault();
        this._executeAction((this._cfg && this._cfg.tap_action) || { action: "more-info" });
      });
    }
    cardEl.addEventListener("pointerdown", this._onPointerDown);
    cardEl.addEventListener("pointermove", this._onPointerMove);
    cardEl.addEventListener("pointerup", this._onPointerUp);
    cardEl.addEventListener("pointercancel", this._onPointerCancel);
    cardEl.addEventListener("pointerleave", this._onPointerCancel);
  }

  _buildTile() {
    const flags = this._flags();
    const style = this._baseStyle() + ".tile{display:flex;flex-direction:row;align-items:center;padding:8px 12px;gap:12px;width:100%;box-sizing:border-box}" +
      ".tile .icon-container{width:40px;height:40px}" +
      ".tile .info{display:flex;flex-direction:column;justify-content:center;overflow:hidden;flex:1;min-width:0}" +
      ".tile .primary{font-size:14px}.tile .secondary{font-size:12px;margin-top:2px}" +
      ".tile .bar{margin-top:6px}";
    this.shadowRoot.innerHTML =
      "<style>" + style + "</style>" +
      '<ha-card id="card"><div class="tile">' +
      '<div class="icon-container" id="iconc"><ha-icon id="icon"></ha-icon></div>' +
      '<div class="info"><div class="primary" id="title"></div>' +
      '<div class="secondary" id="state"></div>' +
      (flags.showBar ? '<div class="bar" id="bar"><i id="barfill"></i></div>' : "") +
      "</div></div></ha-card>";
    this._attachGestures(this.shadowRoot.getElementById("card"));
  }

  _buildDetail() {
    const flags = this._flags();
    const style = this._baseStyle() +
      // The detail card hugs its content (height:auto) so a short cycle does not
      // leave a large empty gap; the sections grid reserves rows via getGridOptions.
      "ha-card.wd-detail{height:auto}" +
      ".detail{display:flex;flex-direction:column;gap:8px;padding:12px 14px;width:100%;box-sizing:border-box}" +
      ".detail .top{display:flex;align-items:center;gap:12px}" +
      ".detail .icon-container{width:48px;height:48px}.detail .icon-container ha-icon{--mdc-icon-size:30px}" +
      ".detail .info{flex:1;min-width:0}" +
      ".detail .primary{font-size:16px}.detail .secondary{font-size:13px;margin-top:2px}" +
      ".detail .eta{text-align:right;flex-shrink:0}" +
      ".detail .eta .big{font-size:22px;font-weight:600;color:var(--primary-text-color);line-height:1.1}" +
      ".detail .eta .lbl{font-size:12px;color:var(--secondary-text-color);text-transform:uppercase;letter-spacing:.04em}" +
      ".detail .bar{height:6px}" +
      ".detail .meta{display:flex;flex-wrap:wrap;gap:6px;align-items:center}" +
      ".detail .meta:empty{display:none}" +
      ".detail canvas{width:100%;height:34px;display:block}" +
      (flags.maintenance !== "off" ? this._maintStyle() : "");
    const maint = flags.maintenance !== "off"
      ? '<div class="maint ' + (flags.maintTop ? "top" : "bottom") + '" id="maint" hidden></div>' : "";
    this.shadowRoot.innerHTML =
      "<style>" + style + "</style>" +
      '<ha-card id="card" class="wd-detail"><div class="detail">' +
      (flags.maintTop ? maint : "") +
      '<div class="top">' +
      '<div class="icon-container" id="iconc"><ha-icon id="icon"></ha-icon></div>' +
      '<div class="info"><div class="primary" id="title"></div><div class="secondary" id="state"></div></div>' +
      '<div class="eta" id="etawrap"><div class="big" id="eta"></div><div class="lbl" id="etalbl"></div></div>' +
      "</div>" +
      (flags.showBar ? '<div class="bar" id="bar"><i id="barfill"></i></div>' : "") +
      '<div class="meta" id="meta"></div>' +
      (flags.showSparkline ? '<canvas id="spark"></canvas>' : "") +
      (flags.buttons.length ? '<div class="acts" id="acts"></div>' : "") +
      (flags.maintTop ? "" : maint) +
      "</div></ha-card>";
    const card = this.shadowRoot.getElementById("card");
    this._attachGestures(card, flags.buttons.length || maint ? card.querySelector(".top") : card);
    this._attachMaint(this.shadowRoot.getElementById("maint"));
    if (flags.buttons.length) this._buildButtons(this.shadowRoot.getElementById("acts"), flags.buttons);
  }

  _buildButtons(container, buttons) {
    if (!container) return;
    container.innerHTML = "";
    for (const b of buttons) {
      if (b === "program") {
        const sel = document.createElement("select");
        sel.className = "wd-prog";
        sel.id = "prog-select";
        sel.addEventListener("click", (ev) => ev.stopPropagation());
        sel.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        // As the buttons below: a pointerup reaching the card ran tap_action, whose
        // more-info dialog closed the dropdown before a program could be picked (#468).
        sel.addEventListener("pointerup", (ev) => ev.stopPropagation());
        sel.addEventListener("change", (ev) => {
          ev.stopPropagation();
          this._onProgramChange(ev.target.value);
        });
        container.appendChild(sel);
        continue;
      }
      const btn = document.createElement("button");
      btn.className = "wd-act";
      btn.dataset.btn = b;
      btn.title = this._t("card.btn." + b, null, this._defaultBtnLabel(b));
      btn.addEventListener("pointerdown", (ev) => ev.stopPropagation());
      btn.addEventListener("pointerup", (ev) => ev.stopPropagation());
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this._onActionButton(b);
      });
      const ic = document.createElement("ha-icon");
      ic.setAttribute("icon", BUTTON_ICONS[b] || "mdi:gesture-tap-button");
      btn.appendChild(ic);
      container.appendChild(btn);
    }
  }

  _defaultBtnLabel(b) {
    const map = {
      pause: "Pause",
      resume: "Resume",
      terminate: "Finish",
      cancel: "Cancel",
      unload: "Mark unloaded",
      record_start: "Start recording",
      record_stop: "Stop recording",
      open_panel: "Open WashData",
    };
    return map[b] || b;
  }

  _buildGlance() {
    const style = this._baseStyle() +
      ".glance{display:flex;flex-direction:column;padding:6px 0}" +
      ".row{display:flex;align-items:center;gap:12px;padding:8px 14px;cursor:pointer}" +
      ".row:hover{background:rgba(128,128,128,.06)}" +
      ".dot{width:10px;height:10px;border-radius:50%;flex-shrink:0}" +
      ".row .info{flex:1;min-width:0}.row .primary{font-size:14px}.row .secondary{font-size:12px;margin-top:1px}" +
      ".row .rt{font-size:13px;color:var(--secondary-text-color);flex-shrink:0;text-align:right}";
    const rows = this._glanceEntities()
      .map(
        (_, i) =>
          '<div class="row" data-idx="' + i + '"><span class="dot" data-dot></span>' +
          '<div class="info"><div class="primary" data-title></div><div class="secondary" data-sub></div></div>' +
          '<div class="rt" data-rt></div></div>'
      )
      .join("");
    this.shadowRoot.innerHTML = "<style>" + style + "</style>" + '<ha-card><div class="glance">' + rows + "</div></ha-card>";
    this.shadowRoot.querySelectorAll(".row").forEach((rowEl) => {
      rowEl.addEventListener("click", () => {
        const idx = parseInt(rowEl.dataset.idx, 10);
        const ent = this._glanceEntities()[idx];
        if (ent) this._moreInfo(ent);
      });
    });
  }

  // ── Maintenance section (#544) ───────────────────────────────────────────
  // An optional part of the Detail layout, at its top or bottom: the device's
  // reminders from its maintenance-due binary sensor, the due ones or every task
  // with its progress, each with a "Mark done" that asks for a second tap before it
  // calls ha_washdata.mark_maintenance_done. "Due" shows nothing while nothing is due.
  _maintTasks() {
    const hass = this._hass;
    const mode = this._flags().maintenance;
    if (!hass || mode === "off") return [];
    const roles = this._resolveRoles();
    const st = roles.maintenance ? hass.states[roles.maintenance] : null;
    const a = (st && st.attributes) || {};
    const list = mode === "all" ? a.tasks : a.due_tasks;
    return Array.isArray(list) ? list.filter((t) => t && t.id) : [];
  }

  _maintStyle() {
    return ".maint{display:flex;flex-direction:column;gap:2px;cursor:default}" +
      ".maint.top{padding-bottom:6px;border-bottom:1px solid var(--divider-color)}" +
      ".maint.bottom{padding-top:6px;border-top:1px solid var(--divider-color)}" +
      ".maint:empty,.maint[hidden]{display:none}" +
      ".mrow{display:flex;align-items:center;gap:10px;padding:3px 0}" +
      ".mrow ha-icon{--mdc-icon-size:18px;color:var(--secondary-text-color);flex-shrink:0}" +
      ".mrow .minfo{flex:1;min-width:0}.mrow .primary{font-size:13px}.mrow .secondary{font-size:12px;margin-top:1px}" +
      ".mrow.due ha-icon,.mrow.due .primary{color:var(--warning-color,#ff9800)}" +
      ".mrow .merror{color:var(--error-color,#db4437);white-space:normal}" +
      ".mempty{color:var(--secondary-text-color);font-size:12px;padding:2px 0}" +
      ".mdone{border:none;border-radius:10px;padding:5px 10px;font:inherit;font-size:12px;cursor:pointer;flex-shrink:0;" +
      "background:rgba(128,128,128,.12);color:var(--primary-text-color)}" +
      ".mdone:hover{background:rgba(128,128,128,.22)}" +
      ".mdone.confirm{background:var(--warning-color,#ff9800);color:var(--text-primary-color,#fff)}" +
      ".mdone[aria-disabled=\"true\"]{opacity:.5;pointer-events:none}" +
      ".mlink{border:none;background:none;padding:0;color:var(--primary-color);font:inherit;cursor:pointer}";
  }

  _attachMaint(el) {
    if (!el) return;
    this._maintSig = null;
    this._maintArmed = null;
    el.addEventListener("click", (ev) => {
      const btn = ev.target && ev.target.closest ? ev.target.closest("button[data-task]") : null;
      if (btn) { ev.stopPropagation(); this._onMarkDone(btn.dataset.task); return; }
      if (ev.target && ev.target.closest && ev.target.closest("[data-open-panel]")) {
        ev.stopPropagation();
        this._navigate("/ha-washdata" + this._deepLinkQuery());
      }
    });
    // A tap on a task must not also run the card's tap / hold / double-tap action
    // (#468: pointerup alone reaches ha-card and runs more-info).
    for (const type of ["pointerdown", "pointerup", "pointermove", "pointercancel"]) {
      el.addEventListener(type, (ev) => ev.stopPropagation());
    }
  }

  _maintProgress(t) {
    const parts = [];
    if (t.cycles_interval) {
      parts.push(this._t("lbl.cycles_since_service", { since: t.cycles_since ?? 0, total: t.cycles_interval },
        `${t.cycles_since ?? 0} / ${t.cycles_interval} cycles`));
    }
    if (t.days_interval) {
      parts.push(this._t("lbl.days_since_service", { since: t.days_since ?? 0, total: t.days_interval },
        `${t.days_since ?? 0} / ${t.days_interval} days`));
    }
    return parts.join(" · ");
  }

  _updateMaint() {
    const el = this.shadowRoot.getElementById("maint");
    if (!el) return;
    const hass = this._hass;
    const flags = this._flags();
    const roles = this._resolveRoles();
    const st = roles.maintenance ? hass.states[roles.maintenance] : null;
    const tasks = this._maintTasks();
    const allTasks = (st && st.attributes && Array.isArray(st.attributes.tasks)) ? st.attributes.tasks : [];
    // The device too: a rebind to another appliance with the same tasks repaints,
    // so the first one's error is not left on it (PR #558 review).
    const sig = JSON.stringify([!!st, tasks, allTasks.length, flags.maintenance, flags.markDone,
      this._maintArmed, this._maintArmedDevice || null, this._maintBusyOn(roles._deviceId),
      this._maintError || null, this._lang(), roles._deviceId || null]);
    if (sig === this._maintSig) return;
    this._maintSig = sig;
    const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
    const active = this.shadowRoot.activeElement;
    const focusTask = active && active.dataset ? active.dataset.task : null;
    if (!tasks.length) {
      // "Due" with nothing due: no section at all. "All": say why there is nothing.
      if (flags.maintenance === "due") {
        el.hidden = true; el.innerHTML = "";
        if (focusTask) this._maintFocusFallback(el);
        return;
      }
      el.hidden = false;
      if (!st) {
        el.innerHTML = '<div class="mempty">' + esc(this._t("card.maintenance.not_found", null, "No maintenance reminders found for this appliance.")) + "</div>";
      } else {
        const admin = !!(hass.user && hass.user.is_admin);
        el.innerHTML = '<div class="mempty">' + esc(this._t("card.maintenance.no_reminders", null, "No reminders set.")) +
          (admin ? ' <button class="mlink" data-open-panel>' + esc(this._t("card.maintenance.setup", null, "Set them up in WashData")) + "</button>" : "") + "</div>";
      }
      if (focusTask) this._maintFocusFallback(el);
      return;
    }
    el.hidden = false;
    const onDevice = roles._deviceId;
    el.innerHTML = tasks.map((t, i) => {
      const due = t.due === undefined ? true : !!t.due;
      // Armed on this appliance only, as _onMarkDone checks: a rebind to another
      // with the same task id would ask to confirm a first tap (PR #558 review).
      const armed = this._maintArmed === t.id && this._maintArmedDevice === onDevice;
      const busy = this._maintBusyOn(onDevice).includes(t.id);
      // Busy is aria-disabled, not disabled: a disabled button drops keyboard focus,
      // and nothing gave it back after the call (PR #558 review). _onMarkDone ignores
      // a press while busy.
      // Named by its own text and its task's, so two tasks' buttons differ for a
      // screen reader, in the confirmation state too (PR #558 review).
      const btn = flags.markDone
        ? '<button id="mdone-' + i + '" aria-labelledby="mdone-' + i + " mname-" + i + '" class="mdone' + (armed ? " confirm" : "") + '" data-task="' + esc(t.id) + '" aria-live="polite"' + (busy ? ' aria-disabled="true"' : "") + ">" +
          esc(armed ? this._t("card.maintenance.confirm", null, "Tap again to confirm") : this._t("card.maintenance.mark_done", null, "Mark done")) + "</button>"
        : "";
      const err = this._maintError && this._maintError.task === t.id
        && this._maintError.device === this._resolveRoles()._deviceId
        ? '<div class="secondary merror" role="alert">' + esc(this._maintError.text) + "</div>" : "";
      return '<div class="mrow' + (due ? " due" : "") + '"><ha-icon icon="mdi:wrench-clock"></ha-icon><div class="minfo">' +
        // A built-in task in the viewer's language (its maint.* string); the name the
        // entity carries is the system language's. A custom task's id has no such
        // key, so its own name stays (PR #558 review).
        '<div class="primary" id="mname-' + i + '">' + esc(this._t("maint." + t.id, null, t.name || t.id)) + "</div>" +
        '<div class="secondary">' + esc(this._maintProgress(t)) + "</div>" + err + "</div>" + btn + "</div>";
    }).join("");
    if (focusTask) {
      const again = Array.from(el.querySelectorAll("button[data-task]")).find((b) => b.dataset.task === focusTask);
      if (again) again.focus();
      else this._maintFocusFallback(el);
    }
  }

  // The focused task left the list (marked done, so no longer due): focus goes to
  // the next task, else the card's title, rather than to the page (PR #558 review).
  _maintFocusFallback(el) {
    const next = el && !el.hidden ? el.querySelector("button[data-task]") : null;
    const target = next || this.shadowRoot.getElementById("title");
    if (!target) return;
    if (!next) target.setAttribute("tabindex", "-1");
    target.focus();
  }

  // The tasks of ``deviceId`` whose Mark done call has not settled yet.
  _maintBusyOn(deviceId) {
    const busy = this._maintBusy || [];
    return busy.filter((b) => b.device === deviceId).map((b) => b.task).sort();
  }

  _onMarkDone(taskId) {
    const armedOn = this._resolveRoles()._deviceId;
    if (!taskId || this._maintBusyOn(armedOn).includes(taskId)) return;
    this._maintError = null;
    if (this._maintArmed !== taskId || this._maintArmedDevice !== armedOn) {
      // First tap arms the button; a second within 4 s confirms (a stray tap resets
      // a counter, so it is never one tap). On the same appliance: a registry move
      // meanwhile is a first tap there (PR #558 review).
      this._maintArmed = taskId;
      this._maintArmedDevice = armedOn;
      if (this._maintArmTimer) clearTimeout(this._maintArmTimer);
      this._maintArmTimer = setTimeout(() => { this._maintArmed = null; this._render(); }, 4000);
      this._render();
      return;
    }
    if (this._maintArmTimer) clearTimeout(this._maintArmTimer);
    this._maintArmed = null;
    const deviceId = armedOn;
    if (!deviceId || !this._hass) return;
    const call = { device: deviceId, task: taskId };
    this._maintBusy = [...(this._maintBusy || []), call];
    this._render();
    const gen = this._maintGen;
    Promise.resolve(this._hass.callService("ha_washdata", "mark_maintenance_done", { device_id: deviceId, task_id: taskId }))
      // A rejection (a read-only user, PR #558 review) says why, inline; the
      // button stays usable for a retry once the cause is fixed. Only on the
      // config and appliance that made the call.
      .catch((e) => {
        if (gen !== this._maintGen) return;
        const why = (e && (e.message || e.code)) || String(e);
        this._maintError = { task: taskId, device: deviceId, text: this._t("msg.toast_failed", { error: why }, "Failed: " + why) };
      })
      .finally(() => {
        this._maintBusy = (this._maintBusy || []).filter((b) => b !== call);
        this._render();
      });
  }

  _glanceEntities() {
    const cfg = this._cfg || {};
    if (Array.isArray(cfg.entities) && cfg.entities.length) {
      return cfg.entities.map((e) => (typeof e === "string" ? e : e && e.entity)).filter(Boolean);
    }
    return cfg.entity ? [cfg.entity] : [];
  }

  _update() {
    if (!this.shadowRoot || !this._hass || !this._cfg) return;
    const layout = this._cfg.layout || "tile";
    if (layout === "glance") return this._updateGlance();
    const roles = this._resolveRoles();
    const vm = this._vm(roles);
    if (layout === "detail") return this._updateDetail(vm);
    return this._updateTile(vm);
  }

  _applyIcon(vm) {
    const iconEl = this.shadowRoot.getElementById("icon");
    const iconc = this.shadowRoot.getElementById("iconc");
    if (!iconEl || !iconc) return;
    iconEl.setAttribute("icon", this._deviceTypeIcon());
    iconc.style.color = vm.color.fg;
    iconc.style.background = vm.color.bg;
  }

  _applyBar(vm) {
    const fill = this.shadowRoot.getElementById("barfill");
    const bar = this.shadowRoot.getElementById("bar");
    if (!fill || !bar) return;
    if (!vm.isActive || vm.pct === null) {
      bar.style.visibility = "hidden";
      fill.style.width = "0%";
      return;
    }
    bar.style.visibility = "visible";
    fill.style.width = vm.pct + "%";
    fill.style.background = vm.color.fg;
  }

  _updateTile(vm) {
    const titleEl = this.shadowRoot.getElementById("title");
    const stateEl = this.shadowRoot.getElementById("state");
    if (vm.missing) {
      if (titleEl) titleEl.textContent = this._t("card.entity_not_found", null, "Entity not found");
      if (stateEl) stateEl.textContent = vm.missingEntity || "";
      return;
    }
    titleEl.textContent = this._titleText();
    this._applyIcon(vm);
    this._applyBar(vm);

    const flags = this._flags();
    const parts = [];
    if (flags.showState) parts.push(vm.isRunning && vm.subState ? vm.subState : vm.stateLabel);
    if (flags.showProgram && vm.program) parts.push(vm.program);
    if (!vm.isInactive && flags.showDetails) {
      if (flags.displayMode === "percentage" && vm.pct !== null) parts.push(vm.pct + "%");
      else if (vm.timeText) parts.push(vm.timeText);
      else if (vm.pct !== null) parts.push(vm.pct + "%");
    }
    if (flags.showAnomaly && vm.anomaly) {
      // #452: a stalled cycle (halted on its standby draw) is not one running long.
      parts.push(vm.anomaly.kind === "stalled"
        ? this._t("card.stalled", null, "Stalled")
        : this._t("card.running_long", null, "running long"));
    }
    stateEl.textContent = parts.join(" • ");
  }

  _updateDetail(vm) {
    const titleEl = this.shadowRoot.getElementById("title");
    const stateEl = this.shadowRoot.getElementById("state");
    const etaEl = this.shadowRoot.getElementById("eta");
    const etaLbl = this.shadowRoot.getElementById("etalbl");
    const etaWrap = this.shadowRoot.getElementById("etawrap");
    const meta = this.shadowRoot.getElementById("meta");
    if (vm.missing) {
      if (titleEl) titleEl.textContent = this._t("card.entity_not_found", null, "Entity not found");
      if (stateEl) stateEl.textContent = vm.missingEntity || "";
      // A kept shell must not keep another device's tasks (PR #558 review).
      const maint = this.shadowRoot.getElementById("maint");
      if (maint) { maint.hidden = true; maint.innerHTML = ""; }
      this._maintSig = null;
      // Nor its chips: an Elapsed chip stayed under the new heading (PR #558 review).
      if (meta) meta.innerHTML = "";
      // Nor its controls: a press would reach the new device's buttons (PR #558
      // review). The next update with a state enables them again.
      this.shadowRoot.querySelectorAll("#acts .wd-act").forEach((btn) => {
        if (btn.dataset.btn !== "open_panel") btn.setAttribute("disabled", "");
      });
      const sel = this.shadowRoot.getElementById("prog-select");
      if (sel) sel.setAttribute("disabled", "");
      return;
    }
    titleEl.textContent = this._titleText();
    this._applyIcon(vm);
    this._applyBar(vm);

    const flags = this._flags();
    // Header secondary line: state + program.
    const sub = [];
    if (flags.showState) sub.push(vm.isRunning && vm.subState ? vm.subState : vm.stateLabel);
    if (flags.showProgram && vm.program) sub.push(vm.program);
    stateEl.textContent = sub.join(" • ");

    // Big ETA (or percentage when running with no time).
    if (etaWrap && etaEl && etaLbl) {
      if (vm.isActive && vm.timeText) {
        etaEl.textContent = vm.timeText;
        etaLbl.textContent = this._t("card.remaining", null, "remaining");
        etaWrap.style.visibility = "visible";
      } else if (vm.isActive && vm.pct !== null) {
        etaEl.textContent = vm.pct + "%";
        etaLbl.textContent = this._t("card.progress", null, "progress");
        etaWrap.style.visibility = "visible";
      } else {
        etaWrap.style.visibility = "hidden";
      }
    }

    // Meta chips.
    if (meta) {
      meta.innerHTML = "";
      const addChip = (text, warn) => {
        if (!text) return;
        const c = document.createElement("span");
        c.className = "chip" + (warn ? " warn" : "");
        c.textContent = text;
        meta.appendChild(c);
      };
      if (flags.showPhase && vm.phase && vm.isActive) addChip(vm.phase);
      if (flags.showEnergy && vm.energyText) addChip(vm.energyText);
      if (flags.showEnergy && vm.costText) addChip(vm.costText);
      // #453: Math.round() printed "0 W" for an appliance drawing a fraction of a
      // watt. Below 100 W one decimal is the difference between a readable value
      // and a zero; above it the decimal is noise.
      if (flags.showPower && vm.isRunning && vm.powerW !== null)
        addChip((vm.powerW >= 100 ? Math.round(vm.powerW) : vm.powerW.toFixed(1)) + " W");
      if (flags.showDoor && vm.doorOpen !== null) {
        addChip(vm.doorOpen ? this._t("card.door_open", null, "Door open") : this._t("card.door_closed", null, "Door closed"));
      }
      if (flags.showWater && vm.waterText) addChip(vm.waterText);
      for (const extra of this._extraChips(vm, flags)) addChip(extra);
      if (flags.showAnomaly && vm.anomaly && vm.anomaly.kind === "stalled") {
        addChip(this._t("card.stalled", null, "Stalled"), true);  // #452
      } else if (flags.showAnomaly && vm.anomaly) {
        const ratio = vm.anomaly.ratio ? " (" + Math.round((vm.anomaly.ratio - 1) * 100) + "%)" : "";
        addChip(this._t("card.running_long", null, "Running long") + ratio, true);
      }
    }

    this._updateButtons(vm);
    if (flags.showSparkline) this._updateSparkline(vm);
    if (flags.maintenance !== "off") this._updateMaint();
  }

  // #544: Detail's optional fields. Running: elapsed and the clock time it should
  // be done; idle: the last cycle; either way the lifetime count and its pace.
  _extraChips(vm, flags) {
    const hass = this._hass;
    const roles = this._resolveRoles();
    const st = (r) => (r && hass.states[r]) || null;
    const ok = (o) => o && !INACTIVE_STATES.includes(String(o.state).toLowerCase()) && o.state !== "";
    const out = [];
    // A pause or resume seen before the cycle went idle is not the next run's: a
    // run that ended in a user pause read the next start as its resume (PR #558
    // review). As on a change of appliance.
    if (!vm.isActive) { this._resumeAt = undefined; this._wasStill = false; }
    if (vm.isActive) {
      const el = st(roles.elapsed);
      if (flags.showElapsed && ok(el)) out.push(this._t("card.elapsed", { time: this._fmtState(el) }, "Elapsed " + this._fmtState(el)));
      const tr = st(roles.time);
      // The built-in sensor floors its minutes; an override's reading is its own
      // (PR #558 review).
      const floored = !(this._cfg && this._cfg.time_entity);
      const finish = flags.showFinish ? this._finishTime(tr, st(roles.state), floored) : null;
      if (finish) {
        const at = this._fmtClock(finish);
        out.push(this._t("card.finish_at", { time: at }, "Done at " + at));
      }
    } else if (flags.showLastCycle) {
      const dur = st(roles.last_duration);
      if (ok(dur)) {
        const a = dur.attributes || {};
        out.push(a.program
          ? this._t("card.last_cycle", { program: a.program }, "Last cycle: " + a.program)
          : this._t("card.last_cycle_plain", null, "Last cycle"));
        out.push(this._fmtState(dur));
        const en = st(roles.last_energy);
        if (ok(en)) out.push(this._fmtState(en));
        const co = st(roles.last_cost);
        if (ok(co)) out.push(this._fmtState(co));
        const ago = this._fmtAgo(a.ended_at);
        if (ago) out.push(this._t("card.ended", { when: ago }, "Ended " + ago));
      }
    }
    if (flags.showUsage) {
      const cy = st(roles.cycles);
      if (ok(cy)) {
        out.push(this._t("card.cycles_total", { count: cy.state }, "Cycles: " + cy.state));
        const pw = cy.attributes && cy.attributes.cycles_per_week_90d;
        if (pw !== null && pw !== undefined && isFinite(Number(pw)) && Number(pw) > 0) {
          const n = this._fmtNumber(Number(pw), 1);
          // The plural form follows the number shown (one decimal).
          const count = Math.round(Number(pw) * 10) / 10;
          out.push(this._t("card.per_week", { per_week: n, count }, "About " + n + " cycles a week"));
        }
      }
    }
    return out;
  }

  _fmtNumber(v, digits) {
    try {
      return new Intl.NumberFormat(this._lang(), { maximumFractionDigits: digits }).format(v);
    } catch (_e) {
      return String(Math.round(v * 10 ** digits) / 10 ** digits);
    }
  }

  // When the running cycle should be done: the remaining time read from when it
  // last changed (whole minutes floor, so +0.5 min), not from now, so the clock
  // time does not creep through each minute. Null when remaining is unknown and
  // in a user pause, where the remaining time stands still; the countdown runs
  // from the run's start or its latest resume when that is later than its last
  // change.
  _finishTime(tr, stateObj, floored = true) {
    if (!tr) return null;
    // A shown stall leaves the time out, so the countdown stands still (PR #558).
    const still = stateObj && (String(stateObj.state).toLowerCase() === "user_paused"
      || (stateObj.attributes && stateObj.attributes.cycle_anomaly === "stalled"));
    if (still) { this._wasStill = true; return null; }
    if (this._wasStill && stateObj) {
      // The first render after a stand-still is its end, whatever state it resumed
      // to: a pause taken in ending resumes to ending (PR #558 review).
      this._wasStill = false;
      this._resumeAt = Date.parse(stateObj.last_updated || stateObj.last_changed || "");
    }
    // The whole value, as a decimal number: parseFloat read "1.2.3" as 1.2, and
    // the digits-only guard refused "1e2" (PR #558 review). 0 stays valid.
    const raw = String(tr.state).trim();
    if (!/^\+?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(raw)) return null;
    const v = Number(raw);
    if (!isFinite(v) || v < 0) return null;
    const unit = (tr.attributes && tr.attributes.unit_of_measurement) || "min";
    const per = { ms: 1, s: 1000, min: 60000, h: 3600000, d: 86400000 }[unit];
    if (!per) return null;
    const changed = Date.parse(tr.last_changed || "");
    // The countdown restarts only where the backend says it did: the run's start
    // and the end of its latest user pause or shown stall (resumed_at, PR #558
    // review), plus a stand-still this card saw end.
    // A return to running is no restart: a card that missed an ordinary pause read
    // it as one, and showed a later time than a card that saw the pause (PR #558
    // review).
    const attrs = (stateObj && stateObj.attributes) || {};
    const started = Date.parse(attrs.started_at || "");
    const said = Date.parse(attrs.resumed_at || "");
    const resumed = Math.max(isFinite(started) ? started : -Infinity,
      isFinite(this._resumeAt) ? this._resumeAt : -Infinity, isFinite(said) ? said : -Infinity);
    const base = isFinite(resumed) && (!isFinite(changed) || resumed > changed) ? resumed : changed;
    const from = isFinite(base) ? base : Date.now();
    const t = from + (unit === "min" && floored ? v + 0.5 : v) * per;
    return t > Date.now() ? new Date(t) : null;  // an overrun shows no past time
  }

  // A clock time in Home Assistant's own 12 / 24 h and time-zone settings.
  _fmtClock(date) {
    const loc = (this._hass && this._hass.locale) || {};
    const opts = { hour: "numeric", minute: "2-digit" };
    if (loc.time_format === "12") opts.hour12 = true;
    else if (loc.time_format === "24") opts.hour12 = false;
    const tz = this._hass && this._hass.config && this._hass.config.time_zone;
    if (loc.time_zone === "server" && tz) opts.timeZone = tz;
    const lang = loc.time_format === "system" ? undefined : this._lang();
    try {
      return new Intl.DateTimeFormat(lang, opts).format(date);
    } catch (_e) {
      return date.toTimeString().slice(0, 5);
    }
  }

  // "2 hours ago" in the user's language (Intl), "" for an unknown time.
  _fmtAgo(iso) {
    const t = iso ? Date.parse(iso) : NaN;
    if (!isFinite(t)) return "";
    // Never "in 3 seconds" from a little clock skew; rounded before the unit is
    // chosen, so 59.6 min reads "1 hour ago", not "60 minutes ago".
    const sec = Math.min(0, Math.round((t - Date.now()) / 1000));
    const steps = [["second", 60], ["minute", 60], ["hour", 24], ["day", 7], ["week", 4.35], ["month", 12], ["year", Infinity]];
    let v = sec;
    let unit = "second";
    for (const [u, n] of steps) {
      unit = u;
      if (Math.abs(Math.round(v)) < n) break;
      v = v / n;
    }
    try {
      return new Intl.RelativeTimeFormat(this._lang(), { numeric: "auto" }).format(Math.round(v), unit);
    } catch (_e) {
      return "";
    }
  }

  _entityAvailable(entityId) {
    const st = entityId && this._hass && this._hass.states[entityId];
    return !!st && st.state !== "unavailable";
  }

  _updateButtons(vm) {
    const acts = this.shadowRoot.getElementById("acts");
    if (!acts) return;
    const sk = vm.sk;
    // The ending shown while the run that ended waits for its final label (item
    // 725): Finish and Cancel act on nothing there (PR #558 review).
    const labelPending = !!(vm.stateObj && vm.stateObj.attributes && vm.stateObj.attributes.end_label_pending);
    const enabled = {
      // Nor Pause: the ended run's Pause entity is unavailable (PR #558 review).
      pause: PAUSABLE_STATES.includes(sk) && !labelPending,
      resume: sk === "user_paused",
      terminate: vm.isActive && !labelPending,
      // Cancel never ends an anti-crease watch (the backend ignores it there, item 753).
      cancel: vm.isActive && sk !== "anti_wrinkle" && !labelPending,
      // Available only while a finished load waits to be taken out (item 752).
      unload: this._entityAvailable(vm.buttons.unload),
      record_start: !vm.isActive,
      record_stop: true,
      open_panel: true,
    };
    acts.querySelectorAll(".wd-act").forEach((btn) => {
      const b = btn.dataset.btn;
      // Titles follow the catalogue once it loads or the language changes (PR
      // #558 review): the shell is not rebuilt for that.
      btn.title = this._t("card.btn." + b, null, this._defaultBtnLabel(b));
      const target = b === "open_panel" ? true : b === "program" ? true : vm.buttons[b];
      const ok = enabled[b] !== false && (b === "open_panel" || target);
      if (ok) btn.removeAttribute("disabled");
      else btn.setAttribute("disabled", "");
    });
    const sel = this.shadowRoot.getElementById("prog-select");
    if (sel && vm.select) {
      // The missing-entity branch disabled it; back with a state, it works again
      // (PR #558 review).
      sel.removeAttribute("disabled");
      const selObj = this._hass.states[vm.select];
      const opts = (selObj && selObj.attributes && selObj.attributes.options) || [];
      const cur = selObj && selObj.state;
      const sig = opts.join("|");
      if (sel._sig !== sig) {
        sel._sig = sig;
        sel.innerHTML = "";
        for (const o of opts) {
          const opt = document.createElement("option");
          opt.value = o;
          opt.textContent = o;
          sel.appendChild(opt);
        }
      }
      if (cur !== undefined) sel.value = cur;
    } else if (sel) {
      sel.setAttribute("disabled", "");
    }
  }

  _updateSparkline(vm) {
    const canvas = this.shadowRoot.getElementById("spark");
    if (!canvas) return;
    // Reset the buffer when a new cycle starts / the machine goes idle.
    if (vm.sk !== this._sparkState) {
      if (!vm.isActive) this._spark = [];
      this._sparkState = vm.sk;
    }
    if (vm.isActive && vm.powerW !== null) {
      const last = this._spark[this._spark.length - 1];
      const now = Date.now();
      if (!last || now - last.t > 2000) {
        this._spark.push({ t: now, w: vm.powerW });
        if (this._spark.length > SPARK_MAX_POINTS) this._spark.shift();
      }
    }
    const pts = this._spark;
    // Hide the canvas until there is a line to draw, so an early / idle cycle
    // does not leave a blank 34px band above the buttons.
    if (pts.length < 2) {
      canvas.style.display = "none";
      return;
    }
    canvas.style.display = "block";
    const w = canvas.clientWidth || 300;
    const h = 34;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    const max = Math.max.apply(null, pts.map((p) => p.w)) || 1;
    const pad = 3;
    const dx = (w - pad * 2) / (pts.length - 1);
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = pad + i * dx;
      const y = h - pad - (p.w / max) * (h - pad * 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = vm.color.fg;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  _updateGlance() {
    const entities = this._glanceEntities();
    const rows = this.shadowRoot.querySelectorAll(".row");
    entities.forEach((ent, i) => {
      const rowEl = rows[i];
      if (!rowEl) return;
      const roles = this._resolveRoles(ent);
      const vm = this._vm(roles);
      const dot = rowEl.querySelector("[data-dot]");
      const title = rowEl.querySelector("[data-title]");
      const sub = rowEl.querySelector("[data-sub]");
      const rt = rowEl.querySelector("[data-rt]");
      if (vm.missing) {
        if (title) title.textContent = ent;
        if (sub) sub.textContent = this._t("card.entity_not_found", null, "Entity not found");
        if (dot) dot.style.background = "var(--disabled-text-color, grey)";
        if (rt) rt.textContent = "";
        return;
      }
      if (dot) dot.style.background = vm.color.fg;
      if (title) title.textContent = this._deviceNameFor(ent);
      const parts = [];
      if (vm.isRunning && vm.subState) parts.push(vm.subState);
      else parts.push(vm.stateLabel);
      if (vm.program) parts.push(vm.program);
      if (sub) sub.textContent = parts.join(" • ");
      if (rt) {
        if (vm.isActive && vm.timeText) rt.textContent = vm.timeText;
        else if (vm.isActive && vm.pct !== null) rt.textContent = vm.pct + "%";
        else rt.textContent = "";
      }
    });
  }

  _deviceNameFor(entityId) {
    const hass = this._hass;
    const reg = (hass && hass.entities) || {};
    const devices = (hass && hass.devices) || {};
    const ent = reg[entityId];
    if (ent && ent.device_id && devices[ent.device_id]) {
      const dev = devices[ent.device_id];
      const name = dev.name_by_user || dev.name;
      if (name) return name;
    }
    const stateObj = hass && hass.states[entityId];
    if (stateObj && stateObj.attributes && stateObj.attributes.friendly_name) {
      return String(stateObj.attributes.friendly_name).replace(/ (State|Status)$/i, "");
    }
    return entityId;
  }

  // ── Actions ───────────────────────────────────────────────────────────────
  _onActionButton(b) {
    const hass = this._hass;
    if (!hass) return;
    if (b === "open_panel") {
      this._navigate("/" + "ha-washdata" + this._deepLinkQuery());
      return;
    }
    const roles = this._resolveRoles();
    const entityId = roles._buttons && roles._buttons[b];
    if (!entityId) return;
    this._fireHaptic("light");
    hass.callService("button", "press", { entity_id: entityId });
  }

  _onProgramChange(value) {
    const hass = this._hass;
    if (!hass || !value) return;
    const roles = this._resolveRoles();
    const sel = roles._select;
    if (!sel) return;
    hass.callService("select", "select_option", { entity_id: sel, option: value });
  }

  _moreInfo(entityId) {
    if (!entityId) return;
    this.dispatchEvent(new CustomEvent("hass-more-info", { detail: { entityId }, bubbles: true, composed: true }));
  }

  // ── Panel deep link (#438) ─────────────────────────────────────────────────
  // "Open WashData" used to land on whichever appliance the panel showed last, so
  // the dryer's card opened the washer. Carry this card's own appliance as
  // ?device=. The config entry id is preferred because it is the only token that
  // survives a rename; the device name is the documented fallback and the panel
  // resolves it case- and accent-insensitively. Returns "" when neither is
  // knowable, which simply restores the old behaviour for that card.
  _deepLinkQuery() {
    const hass = this._hass;
    const cfg = this._cfg || {};
    const reg = (hass && hass.entities) || {};
    const primary = cfg.entity;
    const primaryReg = reg[primary];
    const deviceId = cfg.device_id || (primaryReg && primaryReg.device_id) || null;
    const dev = (deviceId && hass && hass.devices) ? hass.devices[deviceId] : null;
    let token = "";
    // Only read an entry id off a device we actually own: a card pointed at a
    // template or third-party entity would otherwise hand the panel the wrong
    // integration's entry id, which resolves to nothing.
    if (dev && primaryReg && primaryReg.platform === DOMAIN) {
      const entries = Array.isArray(dev.config_entries) ? dev.config_entries : [];
      token = dev.primary_config_entry || (entries.length === 1 ? entries[0] : "");
    }
    if (!token && dev) token = dev.name_by_user || dev.name || "";
    if (!token && primary) token = this._deviceNameFor(primary);
    return token ? "?device=" + encodeURIComponent(token) : "";
  }

  _navigate(path) {
    window.history.pushState(null, "", path);
    window.dispatchEvent(new CustomEvent("location-changed", { detail: { replace: false } }));
  }

  // ── Gesture handling (tap / hold / double-tap) ──────────────────────────────
  _clearHoldTimer() {
    if (this._holdTimer) {
      window.clearTimeout(this._holdTimer);
      this._holdTimer = null;
    }
  }

  _onPointerDown(ev) {
    if (ev.button !== undefined && ev.button !== 0) return;
    this._holdTriggered = false;
    this._pointerCanceled = false;
    this._pointerStart = { x: ev.clientX, y: ev.clientY };
    const holdCfg = this._cfg && this._cfg.hold_action;
    if (holdCfg && holdCfg.action && holdCfg.action !== "none") {
      this._clearHoldTimer();
      this._holdTimer = window.setTimeout(() => {
        this._holdTimer = null;
        this._holdTriggered = true;
        this._fireHaptic("success");
        this._executeAction(holdCfg);
      }, HOLD_MS);
    }
  }

  _onPointerMove(ev) {
    if (!this._pointerStart) return;
    const dx = ev.clientX - this._pointerStart.x;
    const dy = ev.clientY - this._pointerStart.y;
    if (dx * dx + dy * dy > TAP_MOVE_TOLERANCE * TAP_MOVE_TOLERANCE) {
      this._clearHoldTimer();
      this._pointerStart = null;
      this._pointerCanceled = true;
    }
  }

  _onPointerCancel() {
    this._clearHoldTimer();
  }

  _onPointerUp() {
    this._clearHoldTimer();
    if (this._pointerCanceled) {
      this._pointerCanceled = false;
      return;
    }
    if (this._holdTriggered) {
      this._holdTriggered = false;
      return;
    }
    const tapCfg = (this._cfg && this._cfg.tap_action) || { action: "more-info" };
    const doubleCfg = this._cfg && this._cfg.double_tap_action;
    const hasDouble = doubleCfg && doubleCfg.action && doubleCfg.action !== "none";
    if (!hasDouble) {
      this._executeAction(tapCfg);
      return;
    }
    const now = Date.now();
    if (this._tapTimer && now - this._lastTapTime < DOUBLE_TAP_MS) {
      window.clearTimeout(this._tapTimer);
      this._tapTimer = null;
      this._lastTapTime = 0;
      this._executeAction(doubleCfg);
      return;
    }
    this._lastTapTime = now;
    this._tapTimer = window.setTimeout(() => {
      this._tapTimer = null;
      this._executeAction(tapCfg);
    }, DOUBLE_TAP_MS);
  }

  _fireHaptic(type) {
    this.dispatchEvent(new CustomEvent("haptic", { detail: type, bubbles: true, composed: true }));
  }

  _executeAction(actionCfg) {
    if (!actionCfg) return;
    const action = actionCfg.action || "more-info";
    const entityId = actionCfg.entity || (this._cfg && this._cfg.entity);
    switch (action) {
      case "none":
        return;
      case "more-info":
        this._moreInfo(entityId);
        return;
      case "toggle":
        if (!this._hass || !entityId) return;
        this._hass.callService("homeassistant", "toggle", { entity_id: entityId });
        return;
      case "call-service":
      case "perform-action": {
        const svc = actionCfg.perform_action || actionCfg.service;
        if (!svc || !this._hass) return;
        const [svcDomain, svcName] = svc.split(".");
        if (!svcDomain || !svcName) return;
        const data = { ...(actionCfg.data || actionCfg.service_data || {}) };
        this._hass.callService(svcDomain, svcName, data, actionCfg.target);
        return;
      }
      case "navigate": {
        const path = actionCfg.navigation_path;
        if (!path) return;
        if (actionCfg.navigation_replace) {
          window.history.replaceState(window.history.state, "", path);
          window.dispatchEvent(new CustomEvent("location-changed", { detail: { replace: true } }));
        } else {
          this._navigate(path);
        }
        return;
      }
      case "url": {
        const url = actionCfg.url_path;
        if (!url) return;
        window.open(url, "_blank", "noopener,noreferrer");
        return;
      }
      default:
        return;
    }
  }
}

class WashDataCardEditor extends HTMLElement {
  _lang() {
    const raw =
      (this._hass && this._hass.locale && this._hass.locale.language) ||
      (this._hass && this._hass.language) ||
      "en";
    return typeof raw === "string" && raw ? raw : "en";
  }

  _t(key, fallback) {
    const lang = this._lang();
    const dict = _panelTrans[lang] || _panelTrans["en"];
    if (dict) {
      const val = key.split(".").reduce((o, k) => (o && o[k] !== undefined ? o[k] : null), dict);
      if (val && typeof val === "string") return val;
    }
    return fallback || key;
  }

  setConfig(config) {
    this._cfg = { layout: "tile", ...config };
    this._render();
  }

  set hass(hass) {
    this._hass = hass;
    const lang = this._lang();
    const jobs = [];
    if (!_panelTrans["en"]) jobs.push(loadPanelLang("en"));
    if (lang && lang !== "en" && !_panelTrans[lang]) jobs.push(loadPanelLang(lang));
    if (jobs.length) Promise.all(jobs).then(() => this._render());
    if (this._form) this._form.hass = hass;
  }

  _render() {
    if (!this.shadowRoot) this.attachShadow({ mode: "open" });
    if (!this._form) {
      this.shadowRoot.innerHTML =
        "<style>.editor-container{padding:8px 4px}ha-form{display:block}</style>" +
        '<div class="editor-container" id="editor-container"></div>';
      this._form = document.createElement("ha-form");
      this.shadowRoot.getElementById("editor-container").appendChild(this._form);
      this._form.addEventListener("value-changed", (ev) => this._valueChanged(ev));
      this._form.computeLabel = (schema) => this._t("card.editor." + schema.name, this._humanize(schema.name));
    }
    this._form.schema = this._schema();
    // #544: show Detail's defaults instead of blank fields.
    this._form.data = (this._cfg && this._cfg.layout === "detail")
      ? {
        show_state: true, show_program: true, show_progress_bar: true, show_phase: true,
        show_energy: true, show_anomaly: true, show_door: true, show_water: true, show_power: true,
        maintenance: "off", maintenance_position: "bottom", maintenance_mark_done: true, ...this._cfg,
      }
      : this._cfg;
    if (this._hass) this._form.hass = this._hass;
  }

  _humanize(name) {
    return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  _schema() {
    // Flat schema (no nested/expandable groups) so config keys always stay at the
    // top level regardless of the running Home Assistant version.
    const layout = (this._cfg && this._cfg.layout) || "tile";
    const layoutSel = {
      name: "layout",
      selector: {
        select: {
          mode: "dropdown",
          options: [
            { value: "tile", label: this._t("card.layout.tile", "Tile (compact)") },
            { value: "detail", label: this._t("card.layout.detail", "Detail (rich)") },
            { value: "glance", label: this._t("card.layout.glance", "Glance (multiple devices)") },
          ],
        },
      },
    };
    if (layout === "glance") {
      return [
        layoutSel,
        { name: "entities", selector: { entity: { domain: "sensor", multiple: true } } },
        { name: "title", selector: { text: {} } },
      ];
    }
    const schema = [
      layoutSel,
      { name: "entity", selector: { entity: { domain: "sensor" } } },
      { name: "title", selector: { text: {} } },
      { name: "icon", selector: { icon: {} } },
      { name: "show_state", selector: { boolean: {} } },
      { name: "show_program", selector: { boolean: {} } },
      { name: "show_progress_bar", selector: { boolean: {} } },
      {
        name: "display_mode",
        selector: {
          select: {
            mode: "dropdown",
            options: [
              { value: "time", label: this._t("card.show_time_remaining", "Show Time Remaining") },
              { value: "percentage", label: this._t("card.show_percentage", "Show Percentage") },
            ],
          },
        },
      },
      { name: "active_color", selector: { color_rgb: {} } },
    ];
    if (layout === "detail") {
      schema.push(
        { name: "show_phase", selector: { boolean: {} } },
        { name: "show_energy", selector: { boolean: {} } },
        { name: "show_anomaly", selector: { boolean: {} } },
        { name: "show_door", selector: { boolean: {} } },
        { name: "show_water", selector: { boolean: {} } },
        { name: "show_sparkline", selector: { boolean: {} } },
        // #544: the full card's fields and its maintenance section.
        { name: "show_power", selector: { boolean: {} } },
        { name: "show_elapsed", selector: { boolean: {} } },
        { name: "show_finish_time", selector: { boolean: {} } },
        { name: "show_last_cycle", selector: { boolean: {} } },
        { name: "show_usage", selector: { boolean: {} } },
        {
          name: "maintenance",
          selector: {
            select: {
              mode: "dropdown",
              options: [
                { value: "off", label: this._t("card.maintenance.off", "Off") },
                { value: "due", label: this._t("card.maintenance.show_due", "Due tasks only") },
                { value: "all", label: this._t("card.maintenance.show_all", "All tasks with progress") },
              ],
            },
          },
        },
        {
          name: "maintenance_position",
          selector: {
            select: {
              mode: "dropdown",
              options: [
                { value: "bottom", label: this._t("card.maintenance.position_bottom", "Bottom") },
                { value: "top", label: this._t("card.maintenance.position_top", "Top") },
              ],
            },
          },
        },
        { name: "maintenance_mark_done", selector: { boolean: {} } },
        {
          name: "buttons",
          selector: {
            select: {
              multiple: true,
              mode: "list",
              options: BUTTON_ORDER.map((b) => ({ value: b, label: this._t("card.btn." + b, this._humanize(b)) })),
            },
          },
        }
      );
    }
    schema.push(
      { name: "program_entity", selector: { entity: { domain: ["sensor", "select", "input_select", "input_text"] } } },
      { name: "time_entity", selector: { entity: { domain: "sensor" } } },
      { name: "pct_entity", selector: { entity: { domain: "sensor" } } },
      { name: "power_entity", selector: { entity: { domain: "sensor" } } },
      { name: "tap_action", selector: { ui_action: {} } },
      { name: "hold_action", selector: { ui_action: {} } },
      { name: "double_tap_action", selector: { ui_action: {} } }
    );
    return schema;
  }

  _valueChanged(ev) {
    if (!this._cfg) return;
    const val = ev.detail.value;
    const layoutChanged = val.layout && val.layout !== this._cfg.layout;
    this._cfg = { ...this._cfg, ...val };
    this.dispatchEvent(
      new CustomEvent("config-changed", { detail: { config: this._cfg }, bubbles: true, composed: true })
    );
    // Re-render the schema when the layout changes so its layout-specific fields appear.
    if (layoutChanged) this._render();
  }
}

// Element registration, made resilient against the scoped-registry race (#384).
//
// Home Assistant starts this module in one of two ways. A dashboard whose
// resources live in the UI registry imports it from inside app.js, so it always
// runs AFTER the frontend installed @webcomponents/scoped-custom-element-registry.
// With `lovelace: resource_mode: yaml` that collection is read-only, so the
// integration falls back to add_extra_js_url() (see frontend.py::_init_resource)
// and the browser starts this module as its own <script type="module"> import,
// in parallel with the multi-megabyte app bundle - no ordering guarantee.
//
// When this module wins that race, the polyfill afterwards REPLACES
// window.customElements with a shim that answers get()/whenDefined() from its
// own map, so a definition made into the native registry beforehand becomes
// invisible: the dashboard waits out create-element-base.ts's 2 s timeout and
// reports "Custom element not found: ha-washdata-card". Nothing throws, and
// window.customCards still lists the card, so the card picker shows a spinning
// placeholder and neither the console nor the HA log says anything. Upstream:
// home-assistant/frontend#53890.
//
// The fix is to define defensively and to repeat the definition for as long as
// it could still be lost. Re-defining costs nothing and cannot conflict: the
// shim reuses an already-native definition as its own stand-in class instead of
// registering the tag twice.
const wdDefineElements = () => {
  for (const [tag, cls] of [[CARD_TAG, WashDataCard], [EDITOR_TAG, WashDataCardEditor]]) {
    try {
      // `customElements` is looked up on every call, so this always sees the
      // registry that is current - the shim, once the polyfill swapped it in.
      if (!customElements.get(tag)) customElements.define(tag, cls);
    } catch (err) {
      console.error(`WashData: could not define <${tag}>`, err);
    }
  }
};

wdDefineElements();

(async () => {
  // Watch until the app has booted and our tags are visible to it. `home-assistant`
  // can only be defined once the app bundle evaluated, i.e. after the polyfill
  // installed, so that pair of conditions is the terminal healthy state. The
  // deadline keeps a page that never boots an app (the card editor preview in
  // isolation, tests) from polling forever.
  const deadline = Date.now() + 30000;
  while (Date.now() < deadline) {
    // Both tags, not just the card: wdDefineElements catches per tag, so an
    // editor define that threw while the card succeeded would otherwise never be
    // retried and never block the exit - leaving Lovelace with no visual editor
    // for the rest of the session.
    if (!customElements.get(CARD_TAG) || !customElements.get(EDITOR_TAG)) {
      wdDefineElements();
    }
    if (
      customElements.get("home-assistant") &&
      customElements.get(CARD_TAG) &&
      customElements.get(EDITOR_TAG)
    ) return;
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
})();

window.customCards = window.customCards || [];
// Guarded so a document that ends up loading this module twice (two Lovelace
// resources pointing at different ?v= cache busters, for instance) lists the
// card once instead of twice in the picker.
if (!window.customCards.some((entry) => entry && entry.type === CARD_TAG)) {
  window.customCards.push({
    type: CARD_TAG,
    name: "WashData Card",
    preview: true,
    description: "Adaptive card for WashData appliances: compact tile, rich detail, or multi-device glance.",
    documentationURL: "https://github.com/3dg1luk43/ha_washdata",
  });
}
