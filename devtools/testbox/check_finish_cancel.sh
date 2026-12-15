#!/usr/bin/env bash
# Prove Finish and Cancel (register item 753), end to end.
#
# What needs a real Home Assistant: the new `button.*_cancel_cycle` entity and the
# renamed Finish button have to be wired into the platform under their translated
# names, the finish notification has to pass the real notify schema (register
# item 316), and a Cancel has to send none.
#
# One power sensor, two devices. The run starts on both; Cancel is pressed on the
# second while the drum still turns (stored interrupted / user_cancel, nothing
# sent); the power drops, and once both have been quiet past the Off Delay (the
# Min Off Gap keeps either from ending on its own) Finish is pressed on the first:
# a trusted Finish, stored completed / user_finish, finish notification sent.
# Then an automation that presses the first's Force End Cycle button: after a
# restart Repairs names it for that device only (item 757).
#
#   ./check_finish_cancel.sh          rebuild the box first (default)
#   ./check_finish_cancel.sh --reuse  reuse a running box
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/.venv/bin/python3"
# An array: a checkout path with a space stays one word (PR #558 review).
HACTL=("$PY" "$HERE/hactl.py")
SENSOR="sensor.washdata_power"

REUSE=0
[ "${1:-}" = "--reuse" ] && REUSE=1

cd "$HERE"
if [ "$REUSE" = 0 ]; then
  ./up.sh --fresh
elif ! curl -fsS -o /dev/null "http://127.0.0.1:8321/manifest.json" 2>/dev/null; then
  ./up.sh
fi
SINCE=$(date -u +%Y-%m-%dT%H:%M:%S+00:00)

# A short cycle needs the gates brought down with it (README, "Time
# compression"). Off Delay 10 s makes a Finish trusted after 10 s of quiet;
# Min Off Gap 600 s keeps the quiet wait from ending the cycle first. Milestones
# off: a lifetime-count milestone names the device too (PR #558 review).
options() {
  "${HACTL[@]}" set-options "$1" \
    power_sensor="$SENSOR" \
    start_duration_threshold=1 \
    watchdog_interval=5 \
    off_delay=10 \
    min_off_gap=600 \
    interrupted_min_seconds=5 \
    completion_min_seconds=5 \
    notify_start_services='[]' \
    notify_live_services='[]' \
    notify_milestones='[]' \
    notify_finish_services='["notify.mobile_app_testbox"]' > /dev/null
}

echo "== two devices on one power sensor"
ENTRY_F=$("${HACTL[@]}" setup-device --name "Finish Box" --type washing_machine | tail -1)
ENTRY_C=$("${HACTL[@]}" setup-device --name "Cancel Box" --type washing_machine | tail -1)
options "$ENTRY_F"
options "$ENTRY_C"

FAIL=0
state() { "${HACTL[@]}" state "$1" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["state"])'; }
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAIL=1; }

echo
echo "== the buttons exist under their new names"
for e in button.finish_box_finish_cycle button.finish_box_cancel_cycle \
         button.cancel_box_finish_cycle button.cancel_box_cancel_cycle; do
  got=$(state "$e" 2>/dev/null || echo missing)
  if [ "$got" = "missing" ] || [ "$got" = "unavailable" ]; then fail "$e ($got)"; else pass "$e ($got)"; fi
done

cycle_head() {  # cycle_head <entry>: "id status reason gate" of the newest stored cycle
  "${HACTL[@]}" ws ha_washdata/get_device_cycles entry_id="$1" | "$PY" -c '
import json, sys
cycles = json.load(sys.stdin).get("cycles") or []
c = cycles[0] if cycles else {}
print(c.get("id"), c.get("status"), c.get("termination_reason"), c.get("end_gate"))'
}
# On --reuse an earlier run's records are still there: the new ones must differ
# (PR #558 review), so a press that did nothing cannot pass on an old record.
PREV_F=$(cycle_head "$ENTRY_F" | cut -d' ' -f1)
PREV_C=$(cycle_head "$ENTRY_C" | cut -d' ' -f1)

echo
echo "== a run starts on both"
"${HACTL[@]}" set "$SENSOR" 0
sleep 2
for w in 250 300 320 310 300 280; do "${HACTL[@]}" set "$SENSOR" "$w"; sleep 3; done
SF=$(state sensor.finish_box_state); SC=$(state sensor.cancel_box_state)
echo "  $SF / $SC"

echo
echo "== Cancel on the second while the drum still turns"
"${HACTL[@]}" call button.press entity_id=button.cancel_box_cancel_cycle > /dev/null
sleep 3
"${HACTL[@]}" set "$SENSOR" 290
sleep 3

echo
echo "== the power drops; Finish on the first after 20 s of quiet"
"${HACTL[@]}" set "$SENSOR" 0
sleep 20
"${HACTL[@]}" call button.press entity_id=button.finish_box_finish_cycle > /dev/null
sleep 5

read -r IDF LF_REST <<< "$(cycle_head "$ENTRY_F")"
read -r IDC LC_REST <<< "$(cycle_head "$ENTRY_C")"
LF="$LF_REST"; LC="$LC_REST"
echo
echo "== stored"
if [ "$IDF" != "$PREV_F" ] && [ "$LF" = "completed user_finish user_finish" ]; then
  pass "Finish: $LF (new record $IDF)"
else
  fail "Finish: $IDF $LF (expected a new completed user_finish user_finish record)"
fi
if [ "$IDC" != "$PREV_C" ] && [ "$LC" = "interrupted user_cancel user_cancel" ]; then
  pass "Cancel: $LC (new record $IDC)"
else
  fail "Cancel: $IDC $LC (expected a new interrupted user_cancel user_cancel record)"
fi
SC_AFTER=$(state sensor.cancel_box_state)
case "$SC_AFTER" in
  running|paused|ending|starting|Running|Paused|Ending|Starting)
    fail "Cancel left a live cycle ($SC_AFTER)" ;;
  *) pass "Cancel left no live cycle ($SC_AFTER)" ;;
esac

echo
echo "== notifications"
COUNTS=$("${HACTL[@]}" notifications --json --since "$SINCE" | "$PY" -c '
import json, sys
recs = json.load(sys.stdin)
def finished(name):
    return sum(1 for r in recs if name in (r.get("title") or "") + (r.get("message") or "")
               and "clear_notification" not in (r.get("message") or ""))
print(finished("Finish Box"), finished("Cancel Box"))')
read -r NF NC <<< "$COUNTS"
[ "$NF" -ge 1 ] && pass "Finish sent the finish notification ($NF)" || fail "Finish sent no finish notification"
[ "$NC" = 0 ] && pass "Cancel sent nothing" || fail "Cancel sent $NC notification(s)"

echo
echo "== Repairs names an automation that presses Force End Cycle (item 757)"
# The box loads no automations; this throwaway config does (up.sh --fresh resets it).
# On --reuse the box's own automations stay loaded beside this run's two, and both
# files are put back when the check exits (PR #558 review). Once the box has loaded
# them it is restarted on the restored files: Repairs reads the loaded automations,
# so the two and their warning outlived the check (PR #558 review).
AUTOMATIONS="$HERE/config/automations.yaml"
LOADED=0
CONF_BACKUP=$(mktemp)
cp "$HERE/config/configuration.yaml" "$CONF_BACKUP"
AUTO_BACKUP=""
if [ -f "$AUTOMATIONS" ]; then
  AUTO_BACKUP=$(mktemp)
  cp "$AUTOMATIONS" "$AUTO_BACKUP"
fi
restore_config() {
  cp "$CONF_BACKUP" "$HERE/config/configuration.yaml"
  if [ -n "$AUTO_BACKUP" ]; then
    cp "$AUTO_BACKUP" "$AUTOMATIONS"
    rm -f "$AUTO_BACKUP"
  else
    rm -f "$AUTOMATIONS"
  fi
  rm -f "$CONF_BACKUP"
  if [ "$LOADED" = 1 ]; then
    # Reported, not failed: under set -e a failing command here sets the run's exit status.
    "${HACTL[@]}" restart > /dev/null \
      || echo "  note: the box did not restart; restart it before the next Repairs check"
  fi
}
trap restore_config EXIT
grep -q '^automation:' "$HERE/config/configuration.yaml" \
  || printf '\nautomation: !include automations.yaml\n' >> "$HERE/config/configuration.yaml"
# A device action, as the automation editor writes it: the device and the button's
# registry id, no entity id (PR #558 review).
REG=$("${HACTL[@]}" ws config/entity_registry/get entity_id=button.finish_box_finish_cycle)
DEV_F=$(printf '%s' "$REG" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["device_id"])')
REG_F=$(printf '%s' "$REG" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["id"])')
: > "$AUTOMATIONS"
# The box's own list first (an empty file or "[]" holds none).
if [ -n "$AUTO_BACKUP" ] && "$PY" -c 'import sys; t = open(sys.argv[1]).read().strip(); sys.exit(0 if t and t != "[]" else 1)' "$AUTO_BACKUP"; then
  cat "$AUTO_BACKUP" > "$AUTOMATIONS"
  printf '\n' >> "$AUTOMATIONS"
fi
cat >> "$AUTOMATIONS" <<YAML
- id: abort_the_wash
  alias: Abort the wash
  triggers:
    - trigger: event
      event_type: abort_wash
  actions:
    - action: button.press
      target:
        entity_id: button.finish_box_finish_cycle
- id: abort_by_device
  alias: Abort by device
  triggers:
    - trigger: event
      event_type: abort_wash_device
  actions:
    - device_id: $DEV_F
      domain: button
      entity_id: $REG_F
      type: press
YAML
LOADED=1
"${HACTL[@]}" restart > /dev/null
# HA rotated the log at the restart: the Finish and Cancel boot is now .log.1.
"$HERE/log_check.sh" --previous || FAIL=1
ID_F="force_stop_is_finish_$ENTRY_F"; ID_C="force_stop_is_finish_$ENTRY_C"
for _ in $(seq 1 20); do  # the check runs once Home Assistant has started
  ISSUES=$("${HACTL[@]}" ws repairs/list_issues | "$PY" -c '
import json, sys
mine = [i for i in json.load(sys.stdin)["issues"] if i["domain"] == "ha_washdata"]
print(json.dumps({i["issue_id"]: i.get("translation_placeholders") for i in mine}))')
  case "$ISSUES" in *"$ID_F"*) break ;; esac
  sleep 3
done
"$PY" -c 'import json,sys; d=json.loads(sys.argv[1]); p=d.get(sys.argv[2]) or {}; sys.exit(0 if p.get("users")=="Abort by device, Abort the wash" and p.get("finish")=="button.finish_box_finish_cycle" else 1)' "$ISSUES" "$ID_F" \
  && pass "Finish Box: Repairs lists both automations (entity and device action)" || fail "Finish Box: Repairs entry wrong ($ISSUES)"
"$PY" -c 'import json,sys; sys.exit(1 if sys.argv[2] in json.loads(sys.argv[1]) else 0)' "$ISSUES" "$ID_C" \
  && pass "Cancel Box: no Repairs entry (nothing presses its button)" || fail "Cancel Box has a Repairs entry"
# Every language's issue strings load with their placeholders (HA logs a failed one).
for f in "$REPO"/custom_components/ha_washdata/translations/*.json; do
  lang=$(basename "$f" .json)
  "${HACTL[@]}" ws frontend/get_translations language="$lang" category=issues integration='["ha_washdata"]' > /dev/null
done
pass "issue strings requested in every language"

echo
echo "== nothing rejected by the bus (item 316 class)"
"$HERE/log_check.sh" || FAIL=1
if ! LOG_ERRORS="$("${HACTL[@]}" errors --since "$SINCE")"; then
  fail "the HA log could not be read"
elif printf '%s\n' "$LOG_ERRORS" | grep -iE "ha_washdata.*(error|invalid)|MultipleInvalid|translation placeholders"; then
  fail "an error was logged"
else
  pass "no error in the log"
fi

"${HACTL[@]}" set "$SENSOR" 0 > /dev/null
echo
[ "$FAIL" = 0 ] && echo "ALL CHECKS PASSED" || { echo "CHECKS FAILED"; exit 1; }
