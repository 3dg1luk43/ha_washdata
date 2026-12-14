#!/usr/bin/env bash
# Prove the item 720 suggestion wiring on a real Home Assistant (~1 min).
#
# The end-setting optimisers are retired; the #458 / #527 corrections stay and
# cannot be muted or dismissed. What only a real HA can show: the WS commands pass
# their real schemas, an import through `import_config` purges the entries of a
# retired pass from a real `Store`, and the replies carry the `correction` flag.
# On a Threshold Device and a pump, the two types the recorded corpus lacks.
# Detection behaviour (when a correction fires, the split check) is unit-tested.
#
#   ./check_safety_fix.sh          rebuild the box first (default)
#   ./check_safety_fix.sh --reuse  reuse a running box
#
# Seeded through an import (13 synthetic runs): on the Threshold Device the last
# eight were stopped by the watchdog while the plug read a 1.0 W standby above the
# 0.5 W Stop, so the real #458 pass proposes Stop 1.25 W.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/.venv/bin/python3"
# An array: a checkout path with a space stays one word (PR #558 review).
HACTL=("$PY" "$HERE/hactl.py")
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

REUSE=0
[ "${1:-}" = "--reuse" ] && REUSE=1
cd "$HERE"
if [ "$REUSE" = 0 ]; then
  ./up.sh --fresh
elif ! curl -fsS -o /dev/null "http://127.0.0.1:8321/manifest.json" 2>/dev/null; then
  ./up.sh
fi

FAIL=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAIL=1; }

# The log check reads only this run: an old rejection in a --reuse box's log is
# not this run's (PR #558 review).
SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)
echo "== a Threshold Device and a pump, Stop under the standby draw"
ENTRY_T=$("${HACTL[@]}" setup-device --name "Fix Threshold" --type other --power-sensor sensor.fix_threshold_power | tail -1)
ENTRY_P=$("${HACTL[@]}" setup-device --name "Fix Pump" --type pump --power-sensor sensor.fix_pump_power | tail -1)
for E in "$ENTRY_T" "$ENTRY_P"; do
  "${HACTL[@]}" set-options "$E" stop_threshold_w=0.5 start_threshold_w=5 off_delay=180 > /dev/null
done

# Seed a history through `import_config`: the device's own export with its cycles
# (and, on the pump, the stored suggestions an older build left) replaced. The
# import purges what is not live and refreshes the suggestions on the real store.
seed() {  # seed <entry> <history: fault|plain> <python dict literal of suggestions>
  "${HACTL[@]}" ws ha_washdata/export_config entry_id="$1" > "$TMP/export.json"
  "$PY" - "$TMP/export.json" "$2" "$3" > "$TMP/import.json" <<'PYS'
import ast, json, sys
reply = json.load(open(sys.argv[1]))
doc = json.loads(reply["json_data"])
fault, sugg = sys.argv[2] == "fault", ast.literal_eval(sys.argv[3])

def cycle(i, *, stuck):
    # Five clean runs, then eight the watchdog stopped while the plug read the 1.0 W
    # standby above the 0.5 W Stop (the #458 fault): only those show the standby.
    pts = [[0.0, 1.0]] + [[60.0 * k, 400.0] for k in range(1, 61)]
    if stuck:
        pts += [[3600.0 + 300 * k, 1.0] for k in range(1, 61)]
    else:
        pts += [[3660.0, 0.0]]
    return {
        "id": f"seed{i:02d}", "profile_name": None, "status": "force_stopped" if stuck else "completed",
        "termination_reason": "force_stopped" if stuck else "timeout",
        "duration": pts[-1][0], "start_time": f"2026-11-{i + 1:02d}T08:00:00+00:00",
        "power_data": pts,
    }

data = doc.setdefault("data", {})
data["past_cycles"] = [cycle(i, stuck=fault and i >= 5) for i in range(13)]
data["suggestions"] = sugg
print(json.dumps(doc))
PYS
  "${HACTL[@]}" import "$1" "$TMP/import.json" > "$TMP/import_reply.json"
}
seed "$ENTRY_T" fault "{}"
seed "$ENTRY_P" plain "{
  'stop_threshold_w': {'value': 1.2, 'owner': 'batch', 'reason': 'seed'},
  'start_threshold_w': {'value': 1.5, 'cascade': True, 'reason': 'seed'},
  'min_power': {'value': 1.4, 'owner': 'detection', 'reason': 'seed'},
}"
keys() {  # keys <entry> -> the visible suggestion keys, sorted
  "${HACTL[@]}" ws ha_washdata/get_suggestions entry_id="$1" \
    | "$PY" -c 'import json,sys; r=json.load(sys.stdin); print(" ".join(sorted(s["key"] for s in r["suggestions"])))'
}

# The import's refresh runs detached on the executor: wait for the #458
# correction, up to 60 s, rather than read once after a fixed sleep (PR #558
# review). The assertions below still read and judge it.
for _ in $(seq 1 60); do
  case " $(keys "$ENTRY_T" 2>/dev/null) " in *" stop_threshold_w "*) break ;; esac
  sleep 1
done
sleep 2

echo
echo "== the import purged the retired entries (pump)"
GOT=$(keys "$ENTRY_P")
case " $GOT " in
  *" stop_threshold_w "*|*" start_threshold_w "*|*" min_power "*) fail "pump still shows: $GOT" ;;
  *) pass "no retired entry is shown (${GOT:-none})" ;;
esac
# The visible list filters retired entries on its own: the store itself must have
# dropped them too (PR #558 review).
# The reply carries the export as a JSON string in `json_data`, as seed() reads it;
# a missing store or suggestions map fails rather than reading as empty (PR #558
# review: `.get("data")` on the reply was always empty, so this could not fail).
STORED=$("${HACTL[@]}" ws ha_washdata/export_config entry_id="$ENTRY_P" | "$PY" -c '
import json, sys
s = json.loads(json.load(sys.stdin)["json_data"])["data"]["suggestions"]
assert isinstance(s, dict), type(s)
print("stored:", " ".join(sorted(s)) or "-", "| retired:", " ".join(k for k in ("stop_threshold_w", "start_threshold_w", "min_power") if k in s) or "-")
' 2>&1 || echo "unreadable export")
case "$STORED" in
  "stored:"*"| retired: -") pass "no retired entry is stored ($STORED)" ;;
  *) fail "pump store: $STORED" ;;
esac

echo
echo "== the #458 pass fired on the Threshold Device, flagged as a correction"
FLAG=$("${HACTL[@]}" ws ha_washdata/get_suggestions entry_id="$ENTRY_T" \
  | "$PY" -c 'import json,sys; r=json.load(sys.stdin); print({s["key"]: (s.get("correction"), s.get("suggested")) for s in r["suggestions"]}.get("stop_threshold_w"))')
[ "$FLAG" = "(True, 1.25)" ] && pass "Stop 1.25 W offered as a correction" || fail "stop_threshold_w: $FLAG"

echo
echo "== the correction keys cannot be muted"
LOCK=$("${HACTL[@]}" ws ha_washdata/set_suggestion_lock entry_id="$ENTRY_T" key=stop_threshold_w locked=true 2>&1 || true)
if grep -q not_mutable <<< "$LOCK"; then
  pass "a lock on Stop is refused (not_mutable)"
else
  fail "a lock on Stop was not refused"
fi

echo
echo "== Dismiss keeps the correction"
"${HACTL[@]}" ws ha_washdata/clear_suggestions entry_id="$ENTRY_T" > /dev/null
GOT=$(keys "$ENTRY_T")
case " $GOT " in *" stop_threshold_w "*) pass "the fix is still offered" ;; *) fail "after Dismiss: $GOT" ;; esac

echo
echo "== Apply fix writes it, after the pass confirms it again"
"${HACTL[@]}" ws ha_washdata/apply_suggestions entry_id="$ENTRY_T" \
  keys='["stop_threshold_w"]' values='{"stop_threshold_w": 1.25}' > "$TMP/apply.json" || true
APPLIED=$("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r.get("success"), r.get("applied"))' "$TMP/apply.json")
[ "$APPLIED" = "True ['stop_threshold_w']" ] && pass "written" || fail "apply: $APPLIED"
sleep 3
SRC=$("${HACTL[@]}" ws ha_washdata/get_settings_changelog entry_id="$ENTRY_T" \
  | "$PY" -c 'import json,sys; r=json.load(sys.stdin); print(next((c.get("source") for c in r["changelog"] if c.get("key") == "stop_threshold_w"), None))')
[ "$SRC" = "apply_suggestions" ] && pass "the history row says apply_suggestions" || fail "history source: $SRC"

echo
echo "== no schema rejection in the log (item 316 class)"
ERRS=$("${HACTL[@]}" errors --since "$SINCE") || { fail "the log could not be read"; ERRS=""; }
if [[ "$ERRS" == "no log at "* ]]; then
  fail "no log to check ($ERRS)"
elif grep -iE "set_suggestion_lock|apply_suggestions|clear_suggestions|import_config|MultipleInvalid" <<< "$ERRS"; then
  fail "a command was rejected or logged an error"
else
  pass "no rejection in the log"
fi

echo
[ "$FAIL" = 0 ] && echo "ALL CHECKS PASSED" || { echo "CHECKS FAILED"; exit 1; }
