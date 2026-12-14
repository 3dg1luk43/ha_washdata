#!/usr/bin/env bash
# Prove #547 and #548 on a real Home Assistant (~2 min).
#
# #547: "Show WashData in the sidebar" through the real options flow, the panel
# list it changes (no sidebar title when hidden, the route still served), the
# device page's link to the panel, and the same option bringing it back.
# #548: the 0.4.x SVG charts under www/ha_washdata are deleted at startup, a
# user's own file next to them is kept.
#
#   ./check_sidebar_toggle.sh          rebuild the box first (default)
#   ./check_sidebar_toggle.sh --reuse  reuse a running box
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/.venv/bin/python3"
# An array: a checkout path with a space stays one word (PR #558 review).
HACTL=("$PY" "$HERE/hactl.py")
API="http://127.0.0.1:8321"

REUSE=0
[ "${1:-}" = "--reuse" ] && REUSE=1
cd "$HERE"
if [ "$REUSE" = 0 ]; then
  ./up.sh --fresh
elif ! curl -fsS -o /dev/null "$API/manifest.json" 2>/dev/null; then
  ./up.sh
fi
TOKEN="$(cat "$HERE/config/.testbox_token")"

FAIL=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAIL=1; }

panel_title() {  # the WashData panel's sidebar title, "None" when it has none
  "${HACTL[@]}" ws get_panels | "$PY" -c 'import json,sys; p=json.load(sys.stdin)["ha-washdata"]; print(p.get("title"))'
}
options() {  # options <entry> <true|false>: the real options flow, every other field as shown
  local flow
  flow=$(curl -fsS -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -d "{\"handler\": \"$1\"}" "$API/api/config/config_entries/options/flow")
  "$PY" - "$flow" "$2" "$1" "$TOKEN" "$API" <<'PYS'
import json, sys, urllib.request
flow, shown, entry, token, api = json.loads(sys.argv[1]), sys.argv[2] == "true", *sys.argv[3:]
data = {f["name"]: f.get("default") for f in flow["data_schema"] if "default" in f}
data["show_in_sidebar"] = shown
req = urllib.request.Request(
    f"{api}/api/config/config_entries/options/flow/{flow['flow_id']}",
    data=json.dumps(data).encode(), method="POST",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
)
print(json.load(urllib.request.urlopen(req)).get("type"))
PYS
}

echo "== #548: old charts left by 0.4.x are deleted at startup"
mkdir -p config/www/ha_washdata/feedback config/www/ha_washdata/profiles
echo "<svg/>" > config/www/ha_washdata/feedback/comparison_abc123.svg
echo "<svg/>" > config/www/ha_washdata/profiles/profile_auto_wash.svg
# A file of this run's own, its content checked after the restart: a reused box's
# notes.txt is neither overwritten nor taken as proof (PR #558 review).
KEEP_NAME="wd_check_keep_$$.txt"
KEEP_TEXT="mine $$ $RANDOM"
printf '%s\n' "$KEEP_TEXT" > "config/www/ha_washdata/profiles/$KEEP_NAME"
CODE=$(curl -s -o /dev/null -w '%{http_code}' "$API/local/ha_washdata/profiles/profile_auto_wash.svg")
[ "$CODE" = 200 ] && pass "served without a login before (HTTP $CODE)" || echo "  note  served as HTTP $CODE before"
ENTRY=$("${HACTL[@]}" setup-device --name "Sidebar Check" --type washing_machine --power-sensor sensor.sidebar_check_power | tail -1)
# Each on its own line: before `&&`, set -e ignored a failed restart and the
# checks below read the boot before it (PR #558 review).
"${HACTL[@]}" restart > /dev/null
"${HACTL[@]}" wait > /dev/null
"$HERE/log_check.sh" --previous || FAIL=1  # the boot before the restart
sleep 5
if [ ! -e config/www/ha_washdata/feedback/comparison_abc123.svg ] && [ ! -e config/www/ha_washdata/profiles/profile_auto_wash.svg ]; then
  pass "the charts are gone"
else
  fail "a chart is still there: $(find config/www/ha_washdata -name '*.svg' | tr '\n' ' ')"
fi
if [ "$(cat "config/www/ha_washdata/profiles/$KEEP_NAME" 2>/dev/null)" = "$KEEP_TEXT" ]; then
  pass "a user's own file is kept"
else
  fail "$KEEP_NAME was deleted or changed"
fi
rm -f "config/www/ha_washdata/profiles/$KEEP_NAME"
CODE=$(curl -s -o /dev/null -w '%{http_code}' "$API/local/ha_washdata/profiles/profile_auto_wash.svg")
[ "$CODE" = 404 ] && pass "no longer served (HTTP 404)" || fail "still served: HTTP $CODE"

echo
echo "== #547: the sidebar entry"
if [ "$REUSE" = 1 ]; then
  # The setting is global and outlives a run stopped between hide and show: a
  # reused box starts from shown (PR #558 review).
  options "$ENTRY" true > /dev/null
  sleep 2
fi
[ "$(panel_title)" = "WashData" ] && pass "shown by default" || fail "default title: $(panel_title)"
DEV_URL=$("${HACTL[@]}" ws config/device_registry/list | "$PY" -c "import json,sys; print(next((d.get('configuration_url') for d in json.load(sys.stdin) if any('$ENTRY' in str(i) for i in d.get('identifiers', []))), None))")
[ "$DEV_URL" = "homeassistant://ha-washdata?device=$ENTRY" ] && pass "the device page links to the panel" || fail "configuration_url: $DEV_URL"

R=$(options "$ENTRY" false)
[ "$R" = "create_entry" ] && pass "options flow saved (hide)" || fail "options flow: $R"
sleep 2
[ "$(panel_title)" = "None" ] && pass "hidden: no sidebar title" || fail "title after hiding: $(panel_title)"
URL_PATH=$("${HACTL[@]}" ws get_panels | "$PY" -c 'import json,sys; p=json.load(sys.stdin).get("ha-washdata"); print(p and p.get("url_path"))')
[ "$URL_PATH" = "ha-washdata" ] && pass "still registered at /ha-washdata (routable)" || fail "panel url_path: $URL_PATH"
# Each on its own line: before `&&`, set -e ignored a failed restart and the
# checks below read the boot before it (PR #558 review).
"${HACTL[@]}" restart > /dev/null
"${HACTL[@]}" wait > /dev/null
"$HERE/log_check.sh" --previous || FAIL=1  # the boot before the restart
sleep 5
[ "$(panel_title)" = "None" ] && pass "still hidden after a restart" || fail "title after restart: $(panel_title)"

R=$(options "$ENTRY" true)
[ "$R" = "create_entry" ] && pass "options flow saved (show)" || fail "options flow: $R"
sleep 2
[ "$(panel_title)" = "WashData" ] && pass "shown again" || fail "title after showing: $(panel_title)"

echo
echo "== no error in the log (translations, options flow, panel)"
if ! LOG_ERRORS="$("${HACTL[@]}" errors)"; then
  fail "the HA log could not be read"
elif [[ "$LOG_ERRORS" == "no log at "* ]]; then
  # hactl exits 0 there: no log is no evidence of a clean boot (PR #558 review).
  fail "no log to check ($LOG_ERRORS)"
elif printf '%s\n' "$LOG_ERRORS" | grep -v "has not been tested by Home Assistant" | grep -iE "ha_washdata|translation|placeholder"; then
  fail "the log has WashData or translation errors"
else
  pass "no WashData or translation error in the log"
fi

echo
[ "$FAIL" = 0 ] && echo "ALL CHECKS PASSED" || { echo "CHECKS FAILED"; exit 1; }
