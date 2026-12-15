# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
"""PR #558 review round 43 reproducers: the devtools harnesses (item 813)."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TESTBOX = REPO / "devtools" / "testbox"
sys.path.insert(0, str(REPO / "devtools"))


def _eg():
    import end_gate_eval  # noqa: PLC0415

    end_gate_eval._integration()  # noqa: SLF001
    return end_gate_eval


def _row(**kw) -> dict:
    base = {"export": "cycle_data/e", "id": "c1", "device_type": "washing_machine",
            "label": "Cotton", "prog_end_s": 1000.0, "prog_span_s": 1000.0,
            "first_end_s": 1100.0, "end_offset_s": 1100.0, "detected_count": 1,
            "final_duration_s": 1100.0, "termination_reason": "timeout",
            "finish_reasons": ["timeout"], "finishes_s": [1100.0], "detected": True,
            "active_span_s": 1000.0, "active_end_s": 1000.0, "matched_profile": "Cotton",
            "confidence": 0.9, "ac_final_s": None, "aw_entry": None}
    base.update(kw)
    return base


# ── end_gate_eval --compare: a missing close has no lag ─────────────────────────


def test_a_missing_close_prints_no_lag(tmp_path, capsys) -> None:
    """r43 end_gate_eval 2305: a replay that reached the deadline stores no close,
    and the moved-cycle line read it as offset 0: a lag of -16.67 min on a
    1,000 s span. It prints ``-``; a measured offset of 0 keeps its number and
    still counts as moved against a missing close."""
    eg = _eg()
    before = [_row(), _row(id="c2", end_offset_s=0.0, first_end_s=0.0, finishes_s=[0.0])]
    after = [_row(end_offset_s=None), _row(id="c2", end_offset_s=None, first_end_s=0.0,
                                         finishes_s=[0.0])]
    b, a = tmp_path / "b.json", tmp_path / "a.json"
    b.write_text(json.dumps(before))
    a.write_text(json.dumps(after))
    eg._compare(str(b), str(a))  # noqa: SLF001
    out = capsys.readouterr().out
    assert "cycles whose end moved at all: 2 / 2" in out, out
    c1 = next(ln for ln in out.splitlines() if " c1 " in ln and "lag" in ln)
    assert re.search(r"lag\s+1\.67 ->\s+- min$", c1), c1
    c2 = next(ln for ln in out.splitlines() if " c2 " in ln and "lag" in ln)
    assert re.search(r"lag\s+-16\.67 ->\s+- min$", c2), c2


# ── end_gate_eval --json: the --export selector stays out of the rows ───────────


def test_the_export_selector_is_not_written_to_the_rows(tmp_path) -> None:
    """r43 end_gate_eval 2650: ``--export alice`` wrote ``alice`` (a corpus path
    can hold a contributor's name) into every row's ``arm.export``, beside the
    public ``export`` key. The stamp is a marker; ``--check --rows`` still refuses
    it."""
    eg = _eg()
    ns = argparse.Namespace(new_entry=False, no_programs=False, as_type=None,
                            export=["alice_private"], cadence=None)
    arm = eg._arm_stamp(ns, {})  # noqa: SLF001
    assert arm == {"export": True}, arm
    assert "alice" not in json.dumps(arm)
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"summary": {}, "flags": {}}))
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"id": "c1", "arm": arm}]))
    with pytest.raises(SystemExit):
        eg.main(["--check", str(base), "--rows", str(rows)])


# ── end_gate_row_trace: --loo is the run's own choice ───────────────────────────


@pytest.mark.parametrize(("extra", "loo"), [([], False), (["--loo"], True)])
def test_the_row_trace_holds_the_cycle_out_only_with_loo(monkeypatch, extra, loo) -> None:
    """r43 end_gate_row_trace 169: the trace always replayed leave-one-out, so a row
    of a default (in-sample) run was traced against profiles without its cycle.
    The replay takes ``--loo`` as given, the evaluator's default when absent."""
    import end_gate_row_trace as rt  # noqa: PLC0415

    monkeypatch.setattr(rt, "_install_fire_probe", lambda: None)
    monkeypatch.setattr(rt, "_FIRES", [])
    seen: list = []

    def _replay(_path, _no_shortening, loo_arg, **_k):
        seen.append(loo_arg)
        harness._simulate(None, None, None, None, None)  # the trace's capture hook
        return [(None, {"row": 0})]

    harness = types.SimpleNamespace(
        REPO=Path("/nonexistent"),
        _setup_replay=lambda *_a: None,
        _parse_cadence=lambda v: v,
        _corpus_module=lambda: types.SimpleNamespace(
            load_corpus=lambda _p: ([types.SimpleNamespace(path="w/export.json")], ())),
        _export_key=str,
        _export_doc=lambda *_a: ({}, "washing_machine", [{"id": "a1"}]),
        _simulate=lambda *_a: None,
        _replay_export=_replay,
    )
    monkeypatch.setattr(rt, "_harness", lambda: harness)
    monkeypatch.setattr(rt, "_print_row", lambda *_a: None)
    assert rt.main(["w/export", "a1", *extra]) == 0
    assert seen == [loo]


# ── end_gate_rowdiff: an older row keeps its final reason ───────────────────────


def _two_pieces(**kw) -> dict:
    # First piece closed by the anti-crease finalise at 600 s, the last at 1,100 s;
    # an older row: no finish_reasons / finishes_s.
    row = _row(**{"detected_count": 2, "first_end_s": 600.0, "ac_final_s": 600.0,
                  "final_duration_s": 500.0, **kw})
    row.pop("finish_reasons")
    row.pop("finishes_s")
    return row


def test_a_legacy_rows_final_reason_is_not_replaced_by_the_first_closer() -> None:
    """r43 end_gate_rowdiff 88: both first pieces closed by anti-crease, the last
    piece timeout -> smart. The legacy comparison put ``anticrease`` in place of
    both final reasons, so the pair read "pieces changed"."""
    import end_gate_rowdiff as rd  # noqa: PLC0415

    b = _two_pieces(termination_reason="timeout")
    a = _two_pieces(termination_reason="smart")
    assert rd.verdict(b, a) == "reason changed"
    assert rd.verdict(b, dict(b)) is None
    # The first piece's closer still counts on its own.
    assert rd.verdict(b, _two_pieces(termination_reason="timeout", ac_final_s=None)) == (
        "reason changed")
    # One side upgraded to the lists: compared as the older row records it.
    newer = {**b, "finish_reasons": ["timeout", "timeout"], "finishes_s": [600.0, 1100.0]}
    assert rd.verdict(b, newer) is None


# ── testbox scripts: the message templates the assertions read ─────────────────


def _set_options_block(text: str, marker: str) -> str:
    start = text.index(marker)
    end = text.index("> /dev/null", start)
    return text[start:end]


def _changed_keys(text: str) -> list[str]:
    m = re.search(r'^CHANGED_KEYS="([^"]*)"', text, re.M)
    assert m, "CHANGED_KEYS not found"
    return m.group(1).split()


def _restore(text: str, tmp_path: Path, options: dict) -> list[str]:
    """The ``key=value`` lines the script's cleanup writes back for ``options``."""
    m = re.search(r"restore_args\(\) \{\n.*?<<'EOF'\n(.*?)\nEOF\n", text, re.S)
    assert m, "restore_args heredoc not found"
    orig = tmp_path / "orig_options.json"
    orig.write_text(json.dumps({"options": options}))
    done = subprocess.run(
        [sys.executable, "-", str(orig), *_changed_keys(text)], input=m.group(1),
        capture_output=True, text=True, timeout=30, check=True,
    )
    return done.stdout.splitlines()


def _template(block: str, key: str) -> str | None:
    m = re.search(rf"\b{key}='([^']*)'", block)
    return m.group(1) if m else None


def test_the_live_replaces_check_sets_and_restores_its_templates(tmp_path) -> None:
    """r43 check_live_replaces_cards.sh 83: a reused device with its own start /
    finish templates ("Begin {device}", "Done {device}") failed a correct run, the
    assertions read "started" and "finished". The run sets the shipped templates
    and the cleanup puts the device's own back."""
    from custom_components.ha_washdata import const  # noqa: PLC0415

    script = TESTBOX / "check_live_replaces_cards.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    block = _set_options_block(text, '"${HACTL[@]}" set-options "$ENTRY" \\\n  power_sensor')
    assert _template(block, "notify_start_message") == const.DEFAULT_NOTIFY_START_MESSAGE
    assert _template(block, "notify_finish_message") == const.DEFAULT_NOTIFY_FINISH_MESSAGE
    assert "started" in const.DEFAULT_NOTIFY_START_MESSAGE
    assert "finished" in const.DEFAULT_NOTIFY_FINISH_MESSAGE
    lines = _restore(text, tmp_path, {"notify_start_message": "Begin {device}",
                                      "notify_finish_message": "Done {device}"})
    assert 'notify_start_message="Begin {device}"' in lines, lines
    assert 'notify_finish_message="Done {device}"' in lines, lines


def test_the_recording_check_sets_and_restores_its_template(tmp_path) -> None:
    """r43 check_recording.sh 90: a reused Test Washer with its own recording
    template failed a correct run (the check reads "is recording: running, 300 W").
    The run sets the shipped template; the cleanup puts the device's own back, and
    an unset one back to unset."""
    from custom_components.ha_washdata import const  # noqa: PLC0415

    script = TESTBOX / "check_recording.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    block = _set_options_block(text, '"${HACTL[@]}" set-options "$ENTRY" \\\n  power_sensor')
    assert _template(block, "notify_recording_message") == const.DEFAULT_NOTIFY_RECORDING_MESSAGE
    assert "is recording: {activity}, {power} W" in const.DEFAULT_NOTIFY_RECORDING_MESSAGE
    lines = _restore(text, tmp_path, {"notify_recording_message": "Recording {device}"})
    assert 'notify_recording_message="Recording {device}"' in lines, lines
    assert "notify_recording_message=null" in _restore(text, tmp_path, {})


# ── testbox check_finish_cancel.sh: the check's automations always load ────────


_FAKE_HACTL = """\
import json, sys
from pathlib import Path
if sys.argv[1:3] == ["ws", "config/entity_registry/get"]:
    print(json.dumps({"device_id": "dev_f", "id": "reg_f"}))
else:
    with open(Path(__file__).with_name("calls.txt"), "a") as fh:
        fh.write(" ".join(sys.argv[1:]) + "\\n")
"""

_BOX_OWN = """\
- id: box_own
  alias: Box own
  triggers:
    - trigger: event
      event_type: x
  actions: []
"""


def _automation_ids(config_dir: Path) -> set[str]:
    """The automation ids Home Assistant loads from ``config_dir``: every
    ``automation`` key, labelled or not, as its own config loader reads them."""
    from homeassistant.config import config_per_platform  # noqa: PLC0415
    from homeassistant.util.yaml import load_yaml  # noqa: PLC0415

    conf = load_yaml(config_dir / "configuration.yaml") or {}
    return {str(item.get("id")) for _p, item in config_per_platform(conf, "automation")}


@pytest.mark.parametrize("automation", [
    None,                                            # a fresh box
    "automation: !include automations.yaml\n",       # the UI's include
    "automation: []\n",                              # an empty inline list
    "automation:\n" + "".join("  " + ln + "\n" for ln in _BOX_OWN.splitlines()),
])
def test_the_finish_cancel_automations_load_beside_any_box_config(tmp_path, automation) -> None:
    """r43 check_finish_cancel.sh 178: with ``automation: []`` or an inline list
    the include of automations.yaml was skipped, so the two test automations
    were written where Home Assistant does not read them. They load whatever the
    box configures, beside its own, and both files are put back afterwards."""
    script = TESTBOX / "check_finish_cancel.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    start = text.index('echo "== Repairs names an automation that presses Force End Cycle')
    end = text.index("LOADED=1\n", start) + len("LOADED=1\n")
    box = tmp_path / "box"
    (box / "config").mkdir(parents=True)
    conf = "homeassistant:\n  name: Box\n" + (automation or "")
    (box / "config" / "configuration.yaml").write_text(conf)
    own = _BOX_OWN if automation and "!include automations.yaml" in automation else ""
    if own:
        (box / "config" / "automations.yaml").write_text(own)
    before = {p.name: p.read_text() for p in (box / "config").iterdir()}
    (box / "fake_hactl.py").write_text(_FAKE_HACTL)
    snap = tmp_path / "loaded"
    driver = (
        "set -euo pipefail\n"
        f'HERE="{box}"\nPY="{sys.executable}"\nHACTL=("$PY" "{box}/fake_hactl.py")\n'
        + text[start:end]
        + f'cp -r "$HERE/config" "{snap}"\n'
    )
    subprocess.run(["bash", "-c", driver], check=True, capture_output=True, text=True,
                   timeout=60)
    loaded = _automation_ids(snap)
    assert {"abort_the_wash", "abort_by_device"} <= loaded, loaded
    if own or (automation and "box_own" in automation):
        assert "box_own" in loaded, loaded
    # Put back as they were; the box restarted on them (it had loaded the two).
    after = {p.name: p.read_text() for p in (box / "config").iterdir()}
    assert after == before
    assert "restart" in (box / "calls.txt").read_text()


# ── verify.py: up.sh is a box run ──────────────────────────────────────────────


@pytest.mark.parametrize("argv", [
    ["bash", "./up.sh", "--fresh"],
    ["/usr/bin/bash", "/root/x/devtools/testbox/up.sh", "--fresh"],
    ["./up.sh", "--fresh"],
])
def test_a_running_up_sh_is_a_box_run(argv) -> None:
    """r43 verify.py 276: while ``up.sh --fresh`` (of ``bash -c 'cd devtools/testbox
    && ./up.sh --fresh && ./smoke.sh'``, or the box stage's own) was still running,
    another ``verify.sh full --box`` saw no box run and could reset the box under
    it. A shell running up.sh is one; a command string naming it is not."""
    import verify  # noqa: PLC0415

    assert verify._box_script_of(argv) == "up.sh"  # noqa: SLF001
    assert verify._box_script_of(  # noqa: SLF001
        ["bash", "-c", "cd devtools/testbox && ./up.sh --fresh && ./smoke.sh"]) is None
    assert verify._box_script_of(["bash", "./setup.sh"]) is None  # noqa: SLF001
