#!/usr/bin/env bash
# The manual recording card and long-recording warning (#563), on a real Home
# Assistant: the card reaches the mobile target with its tag, running clock and
# Stop button, the warning posts a sidebar card, and tapping Stop (the
# `mobile_app_notification_action` event the companion app sends) stops and keeps
# the recording and clears both. The unit tests mock the bus; this proves the
# payload passes HA's notify schema and the action listener is wired. About 2 min.
#
#   ./check_recording.sh          reuses the running box
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/.venv/bin/python3"
# An array: a checkout path with a space stays one word (PR #558 review).
HACTL=("$PY" "$HERE/hactl.py")
SENSOR="sensor.washdata_power"

cd "$HERE"
if ! curl -fsS -o /dev/null "http://127.0.0.1:8321/manifest.json" 2>/dev/null; then
  ./up.sh
fi

ENTRY=$("${HACTL[@]}" setup-device --name "Test Washer" --type washing_machine | tail -1)
DEVICE=$("${HACTL[@]}" device-id --entry "$ENTRY" | tail -1)
echo "entry_id: $ENTRY  device_id: $DEVICE"
SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)
TMP=$(mktemp -d)  # private: a fixed /tmp name can be a planted symlink

# A reused "Test Washer" (smoke.sh's) may be recording already: record_start would
# return without a session of this check's, and the cleanup would stop that one.
# Refuse before changing anything (PR #558 review).
REC_STATE=$("${HACTL[@]}" ws ha_washdata/get_recording_state entry_id="$ENTRY" \
  | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("state"))')
if [ "$REC_STATE" = "recording" ]; then
  rmdir "$TMP"
  echo "FAIL: Test Washer is already recording; stop it (or use a fresh box) and re-run"
  exit 1
fi
# The options this check changes and the sensor's state, put back at the end: on a
# box that has run smoke.sh they are that run's (PR #558 review). The card's
# template is the shipped one for the run: the check reads its text, and a reused
# device keeps its own (PR #558 review).
CHANGED_KEYS="power_sensor notify_live_services notify_finish_services notify_recording_enabled notify_recording_warn_hours notify_recording_message"
"${HACTL[@]}" ws ha_washdata/get_options entry_id="$ENTRY" > "$TMP/orig_options.json"
ORIG_POWER=$("${HACTL[@]}" state "$SENSOR" 2>/dev/null \
  | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("state", "0"))' 2>/dev/null || echo 0)
STARTED=0

restore_args() {
  # shellcheck disable=SC2086  # the keys are separate arguments
  "$PY" - "$TMP/orig_options.json" $CHANGED_KEYS <<'EOF'
import json, sys
reply = json.load(open(sys.argv[1]))
opts = reply.get("options")
if not isinstance(opts, dict):
    sys.exit(0)  # no reading of the originals: change nothing
# A key that was not set goes back to unset (null drops it, its default applies
# again), not to the default written in (PR #558 review).
for key in sys.argv[2:]:
    print(f"{key}={json.dumps(opts.get(key))}")
EOF
}

cleanup() {  # on any exit: this check's recording stopped, options and sensor restored
  local rc=$?
  if [ "$STARTED" = 1 ]; then
    "${HACTL[@]}" call ha_washdata.record_stop device_id="$DEVICE" > /dev/null 2>&1 || true
  fi
  mapfile -t RESTORE < <(restore_args 2>/dev/null || true)
  if [ "${#RESTORE[@]}" -gt 0 ]; then
    "${HACTL[@]}" set-options "$ENTRY" "${RESTORE[@]}" > /dev/null 2>&1 || true
  fi
  "${HACTL[@]}" set "$SENSOR" "$ORIG_POWER" > /dev/null 2>&1 || true
  rm -rf "$TMP"
  exit "$rc"
}
trap cleanup EXIT

# Poll a readiness check until it passes or the deadline (s) runs out; the
# assertions run after it either way, so a miss fails with its reason.
poll() {
  local deadline=$((SECONDS + $1)); shift
  until "$@"; do
    [ "$SECONDS" -ge "$deadline" ] && return 0
    sleep 3
  done
}

echo
echo "== the card on, the warning after 0.01 h (36 s)"
"${HACTL[@]}" set-options "$ENTRY" \
  power_sensor="$SENSOR" \
  notify_live_services='["notify.mobile_app_testbox"]' \
  notify_finish_services='["notify.mobile_app_testbox"]' \
  notify_recording_enabled=true \
  notify_recording_warn_hours=0.01 \
  notify_recording_message='{device} is recording: {activity}, {power} W.' > /dev/null
sleep 3

echo
echo "== start a recording, the appliance drawing 300 W"
"${HACTL[@]}" set "$SENSOR" 300 > /dev/null
sleep 2
REC_T0=$(date +%s)
# Armed before the request: a Start whose reply is lost still started, and the
# cleanup's Stop is a no-op on an idle recorder (PR #558 review).
STARTED=1
"${HACTL[@]}" call ha_washdata.record_start device_id="$DEVICE" > /dev/null
for w in 310 305 300; do "${HACTL[@]}" set "$SENSOR" "$w" > /dev/null; sleep 2; done

snap_warning() {
  "${HACTL[@]}" notifications --json --since "$SINCE" > "$TMP/capture.json" 2>/dev/null \
    && "${HACTL[@]}" ws persistent_notification/get > "$TMP/pn.json" 2>/dev/null
}
warning_seen() {
  snap_warning || return 1
  "$PY" - "$ENTRY" "$TMP" <<'EOF'
import json, sys
entry, tmp = sys.argv[1], sys.argv[2]
recs = json.load(open(f"{tmp}/capture.json"))
pns = json.load(open(f"{tmp}/pn.json"))
card = any("has been recording for" in r["message"] for r in recs
           if (r.get("data") or {}).get("tag") == f"ha_washdata_{entry}_recording")
side = any(p.get("notification_id") == f"ha_washdata_{entry}_recording_warning" for p in pns)
sys.exit(0 if card and side else 1)
EOF
}
echo "waiting for the warning (up to 120 s)"
poll 120 warning_seen
snap_warning

echo
echo "== the card and the warning"
# PASS lines go to stderr; stdout carries the Stop action id.
STOP_ID=$("$PY" - "$ENTRY" "$TMP" "$REC_T0" <<'EOF'
import json, sys
entry, tmp, t0 = sys.argv[1], sys.argv[2], int(sys.argv[3])
tag = f"ha_washdata_{entry}_recording"
recs = json.load(open(f"{tmp}/capture.json"))
cards = [r for r in recs if (r.get("data") or {}).get("tag") == tag and r["message"] != "clear_notification"]
fail = []
if not cards:
    sys.exit("FAIL: no recording card reached notify.mobile_app_testbox")
first = cards[0]["data"]
print(f"  {len(cards)} card send(s); first: {cards[0]['message']!r}", file=sys.stderr)
for key, want in (("chronometer", True), ("sticky", "true"), ("ttl", 0)):
    if first.get(key) != want:
        fail.append(f"{key}={first.get(key)!r}, wanted {want!r}")
# The recording's own start, not just an int: `when: 0` passed (PR #558 review).
when = first.get("when")
if not isinstance(when, int) or not t0 - 5 <= when <= t0 + 30:
    fail.append(f"when={when!r}, wanted the start epoch (~{t0})")
if "timeout" in first:
    fail.append("the card carries a timeout")
if "is recording: running, 300 W" not in cards[0]["message"]:
    fail.append(f"the first card does not say running at 300 W: {cards[0]['message']!r}")
actions = first.get("actions") or []
if not actions or not str(actions[0].get("action", "")).startswith("REC_STOP_WD_"):
    fail.append(f"no Stop action: {actions!r}")
warn = [r for r in cards if "has been recording for" in r["message"]]
if not warn:
    fail.append("no warning on the card")
# The warning re-sends the card: its clock must not reset (PR #558 review).
moved = [r["data"].get("when") for r in warn if r["data"].get("when") != when]
if moved:
    fail.append(f"the warning card moved the clock: when={moved[0]!r}, wanted {when!r}")
pns = json.load(open(f"{tmp}/pn.json"))
if not any(p.get("notification_id") == f"ha_washdata_{entry}_recording_warning" for p in pns):
    fail.append("no sidebar warning")
if fail:
    sys.exit("FAIL: " + "; ".join(fail))
print("  PASS  card: tag, chronometer, when, sticky, no timeout, Stop action", file=sys.stderr)
print("  PASS  warning on the card and in the sidebar", file=sys.stderr)
print(actions[0]["action"])
EOF
)
STOP_ID=$(echo "$STOP_ID" | tail -1)
echo "  stop action: $STOP_ID"

echo
echo "== tap Stop"
SINCE2=$(date -u +%Y-%m-%dT%H:%M:%S)
"${HACTL[@]}" ws fire_event event_type=mobile_app_notification_action event_data="{\"action\": \"$STOP_ID\"}" > /dev/null
snap_stop() {
  "${HACTL[@]}" ws ha_washdata/get_recording_state entry_id="$ENTRY" > "$TMP/state.json" 2>/dev/null \
    && "${HACTL[@]}" notifications --json --since "$SINCE2" > "$TMP/capture2.json" 2>/dev/null \
    && "${HACTL[@]}" ws persistent_notification/get > "$TMP/pn2.json" 2>/dev/null
}
check_stop() {
  "$PY" - "$ENTRY" "$TMP" "$1" <<'EOF'
import json, sys
entry, tmp, final = sys.argv[1], sys.argv[2], sys.argv[3] == "final"
fail = []
state = json.load(open(f"{tmp}/state.json"))
if state.get("state") != "stopped" or not state.get("sample_count"):
    fail.append(f"not stopped with its samples kept: {state!r}")
recs = json.load(open(f"{tmp}/capture2.json"))
tag = f"ha_washdata_{entry}_recording"
if not any(r["message"] == "clear_notification" and (r.get("data") or {}).get("tag") == tag for r in recs):
    fail.append("the card was not cleared")
pns = json.load(open(f"{tmp}/pn2.json"))
if any(p.get("notification_id") == f"ha_washdata_{entry}_recording_warning" for p in pns):
    fail.append("the sidebar warning stayed")
if fail:
    sys.exit(("FAIL: " + "; ".join(fail)) if final else 1)
if final:
    print("  PASS  Stop stopped the recording, cleared the card and the sidebar warning")
EOF
}
stop_done() { snap_stop && check_stop probe; }
# The save is awaited before the clears (manager): poll, never a fixed sleep.
poll 60 stop_done
snap_stop
check_stop final

echo
echo "== nothing rejected or raised"
# A log that cannot be read fails the check: it proves nothing.
if ! LOG=$("${HACTL[@]}" errors --since "$SINCE" 2>&1); then
  echo "$LOG"
  echo "FAIL: the HA log could not be checked"
  exit 1
fi
if grep -q "^no log at" <<< "$LOG"; then
  echo "$LOG"
  echo "FAIL: no HA log to check"
  exit 1
fi
ERR=$(grep -i -E "ha_washdata|Traceback|MultipleInvalid" <<< "$LOG" || true)
if [ -n "$ERR" ]; then
  echo "$ERR"
  echo "FAIL: errors logged during the check"
  exit 1
fi
echo "  PASS  no ha_washdata error, traceback or schema rejection"
echo "ALL CHECKS PASSED"
