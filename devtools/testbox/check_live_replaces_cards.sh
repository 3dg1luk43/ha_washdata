#!/usr/bin/env bash
# #555 on a real Home Assistant: with Live Progress Replaces Start/Finish Cards on,
# a phone on both lists gets no start card, its first live update alerts, and the
# finish arrives as one alerting update on the live tag that is not cleared after;
# a non-phone target keeps its start and finished cards. About two minutes.
#
# Needs a device with programs (live updates wait for one): run smoke.sh first, or
# point --name at a seeded device.
#
#   ./check_live_replaces_cards.sh            reuses the running box
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/.venv/bin/python3"
HACTL=("$PY" "$HERE/hactl.py")
SENSOR="sensor.washdata_power"
NAME="Test Washer"
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

cd "$HERE"
if ! curl -fsS -o /dev/null "http://127.0.0.1:8321/manifest.json" 2>/dev/null; then
  ./up.sh
fi

ENTRY=$("${HACTL[@]}" setup-device --name "$NAME" --type washing_machine | tail -1)
echo "entry_id: $ENTRY"
# This run's notification title. A plain target's record carries no tag, so the
# title is what scopes it to this device: another seeded device can share the
# sensor and both targets (PR #558 review).
TITLE="WashData #555 check $ENTRY"
TMP=$(mktemp -d)

# The options this check changes and the sensor's state, put back at the end. The
# start and finish templates are the shipped ones for the run: the checks below
# read "started" and "finished", and a reused device keeps its own (PR #558 review).
CHANGED_KEYS="power_sensor notify_title notify_start_message notify_finish_message notify_start_services notify_finish_services notify_live_services notify_live_replaces_cards notify_live_interval_seconds start_duration_threshold watchdog_interval off_delay min_off_gap completion_min_seconds interrupted_min_seconds"
"${HACTL[@]}" ws ha_washdata/get_options entry_id="$ENTRY" > "$TMP/orig_options.json"
ORIG_POWER=$("${HACTL[@]}" state "$SENSOR" 2>/dev/null \
  | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("state", "0"))' 2>/dev/null || echo 0)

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

cleanup() {
  local rc=$?
  "${HACTL[@]}" set "$SENSOR" 0 > /dev/null 2>&1 || true
  mapfile -t RESTORE < <(restore_args 2>/dev/null || true)
  if [ "${#RESTORE[@]}" -gt 0 ]; then
    "${HACTL[@]}" set-options "$ENTRY" "${RESTORE[@]}" > /dev/null 2>&1 || true
  fi
  "${HACTL[@]}" set "$SENSOR" "$ORIG_POWER" > /dev/null 2>&1 || true
  rm -rf "$TMP"
  exit "$rc"
}
trap cleanup EXIT

HAS=$("${HACTL[@]}" ws ha_washdata/get_profiles entry_id="$ENTRY" \
  | "$PY" -c 'import json,sys; d=json.load(sys.stdin); p=d.get("profiles", d); print(len(p) if isinstance(p, (list, dict)) else 0)')
if [ "${HAS:-0}" = "0" ]; then
  echo "FAIL: $NAME has no programs; run smoke.sh first (live updates wait for one)"
  exit 1
fi

echo
echo "== options: both targets on every list, the option on, timings compressed"
"${HACTL[@]}" set "$SENSOR" 0 > /dev/null
"${HACTL[@]}" set-options "$ENTRY" \
  power_sensor="$SENSOR" \
  notify_title="$TITLE" \
  notify_start_message='{device} started.' \
  notify_finish_message='{device} finished. Duration: {duration} min.' \
  notify_start_services='["notify.mobile_app_testbox","notify.plain_testbox"]' \
  notify_finish_services='["notify.mobile_app_testbox","notify.plain_testbox"]' \
  notify_live_services='["notify.mobile_app_testbox","notify.plain_testbox"]' \
  notify_live_replaces_cards=true \
  notify_live_interval_seconds=30 \
  start_duration_threshold=1 \
  watchdog_interval=5 \
  off_delay=10 \
  min_off_gap=10 \
  completion_min_seconds=5 \
  interrupted_min_seconds=5 > /dev/null
sleep 3
BEFORE=$(wc -l < config/notify_capture.jsonl)

echo
echo "== a short cycle"
for w in 250 300 320 310 305 300 310 300 305 300 310 300; do
  "${HACTL[@]}" set "$SENSOR" "$w" > /dev/null; sleep 3
done
for _ in 1 2 3 4 5 6; do "${HACTL[@]}" set "$SENSOR" 0 > /dev/null; sleep 5; done

# The capture since BEFORE, this device's records only (PR #558 review): a phone
# record by this entry's tags (lifecycle, live, their milestones; a clear carries
# no title) or by this run's title, a plain-target record by the title. `wait`
# exits 0 once both targets have this device's finish; `check` asserts.
scoped_check() {
  "$PY" - "$BEFORE" "$ENTRY" "$TITLE" "$1" <<'EOF'
import json, sys
from pathlib import Path

before, entry, title, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
live = f"ha_washdata_{entry}_live"
lines = Path("config/notify_capture.jsonl").read_text().splitlines()[before:]
recs = [json.loads(line) for line in lines if line.strip()]


def own_tag(r):
    return str((r.get("data") or {}).get("tag") or "").startswith(f"ha_washdata_{entry}_")


# The lifecycle tag stays in scope: a start card wrongly sent to the phone still fails.
phone = [r for r in recs if r["service"] == "mobile_app_testbox"
         and (own_tag(r) or r.get("title") == title)]
plain = [r for r in recs if r["service"] == "plain_testbox" and r.get("title") == title]
if mode == "wait":
    done = all(any("finished" in r["message"] for r in rs) for rs in (phone, plain))
    sys.exit(0 if done else 1)
mine = {id(r) for r in phone + plain}
for r in recs:
    if id(r) not in mine:
        continue
    d = r.get("data") or {}
    extras = " ".join(f"{k}={d[k]}" for k in ("tag", "live_update", "alert_once") if k in d)
    print(f"  {r['service']:<20} {r['message'][:60]!r} {extras}")
print(f"  ({len(recs) - len(mine)} record(s) of other devices left out)")
fail = []
if any("started" in r["message"] for r in phone):
    fail.append("the phone got a start card")
fin = [r for r in phone if "finished" in r["message"]]
# The finish is on the live tag too and alerts: it cannot stand in for the live
# update that replaces the start card, so only updates before it count (PR #558
# review). With no program matched in this short cycle that is the one-off
# "No profile matched yet" update.
before_fin = phone[:phone.index(fin[0])] if fin else phone
live_updates = [r for r in before_fin if (r.get("data") or {}).get("tag") == live
                and r["message"] != "clear_notification" and "finished" not in r["message"]]
if not live_updates:
    fail.append("no live update reached the phone before the finish")
elif "alert_once" in (live_updates[0].get("data") or {}):
    fail.append("the first live update carries alert_once")
if len(fin) != 1:
    fail.append(f"{len(fin)} finished messages on the phone, expected 1")
else:
    d = fin[0].get("data") or {}
    if d.get("tag") != live or d.get("live_update") is not True:
        fail.append(f"the phone's finish is not on the live tag: {d.get('tag')}, live_update={d.get('live_update')}")
    if "alert_once" in d or d.get("silent"):
        fail.append("the phone's finish is silent")
    after = phone[phone.index(fin[0]) + 1:]
    if any(r["message"] == "clear_notification" and (r.get("data") or {}).get("tag") == live for r in after):
        fail.append("the live tag was cleared after the finish")
if not any("started" in r["message"] for r in plain):
    fail.append("the plain target lost its start card")
if not any("finished" in r["message"] for r in plain):
    fail.append("the plain target lost its finished card")
if fail:
    print("\nFAIL: " + "; ".join(fail))
    sys.exit(1)
print("\nPASS: no start card on the phone, the first live update alerts, the finish "
      "is one alerting update on the live tag and stays; the plain target keeps both cards")
EOF
}

echo
echo "== wait for the finish"
for _ in $(seq 1 24); do
  if scoped_check wait > /dev/null 2>&1; then break; fi
  sleep 5
done
sleep 10  # anything sent after the finish (a clear) lands too

scoped_check check
