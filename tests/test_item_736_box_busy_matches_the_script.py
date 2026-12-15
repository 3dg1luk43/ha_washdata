"""Register item 736: ``verify.py`` skipped the box stage with no box running.

``_box_busy`` ran ``pgrep -af`` on the box script names, which matches every
process whose command line merely CONTAINS one: on 2026-12-02 a shell whose
command string mentioned ``smoke.sh`` made ``verify.sh full --box`` report
"another test box run is active" and skip the box. The check now reads each
process's argv and counts only a shell running a box script (or the script
under its own name).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "devtools"))

import verify  # noqa: E402


@pytest.mark.parametrize("argv", [
    ["bash", "-c", "cd devtools/testbox && grep -n x smoke.sh"],
    ["/bin/bash", "-lc", "echo ./check_notify_actions.sh"],
    ["bash", "--login", "-c", "./smoke.sh"],   # the child running it is the hit
    ["bash", "-s", "smoke.sh"],                # stdin: smoke.sh is $1, not a script
    ["grep", "-r", "smoke.sh", "devtools"],
    ["vim", "devtools/testbox/check_clean_restart.sh"],
    ["tail", "-f", "/tmp/smoke.sh.log"],
    ["claude", "--print", "run devtools/testbox/smoke.sh and report"],
    ["bash", "./run.sh", "--fresh"],
    ["bash", "./smoke.sh.orig"],
    ["bash", "-o", "smoke.sh", "./run.sh"],    # an option value is not the script
    [],
])
def test_a_process_that_only_mentions_a_box_script_is_not_a_box_run(argv):
    assert verify._box_script_of(argv) is None


@pytest.mark.parametrize(("argv", "script"), [
    (["bash", "./smoke.sh"], "smoke.sh"),
    (["/usr/bin/bash", "/root/x/devtools/testbox/smoke.sh", "--fresh"], "smoke.sh"),
    (["-bash", "check_review_actions.sh"], "check_review_actions.sh"),
    (["bash", "-x", "-o", "pipefail", "./check_unload_confirm.sh", "--reuse"],
     "check_unload_confirm.sh"),
    (["bash", "-eo", "pipefail", "--", "check_safety_fix.sh"], "check_safety_fix.sh"),
    (["sh", "--norc", "--rcfile", "/dev/null", "./check_notify_actions.sh"],
     "check_notify_actions.sh"),
    (["./smoke.sh"], "smoke.sh"),
])
def test_a_shell_running_a_box_script_is_a_box_run(argv, script):
    assert verify._box_script_of(argv) == script


def _argv(pid: int) -> list[str] | None:
    return next((a for p, a in verify._process_argvs() if p == pid), None)


def _wait_exec(proc: subprocess.Popen, shell: str = "bash") -> None:
    """Until the child has exec'd (a fresh fork still shows the parent's argv)."""
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        argv = _argv(proc.pid)
        if argv and Path(argv[0]).name == shell:
            return
        time.sleep(0.02)
    pytest.fail(f"pid {proc.pid} never showed a {shell} argv")


def test_a_real_shell_mentioning_smoke_sh_does_not_block_the_box(tmp_path):
    """The 2026-12-02 shape, as a real process: a shell whose command line holds
    the script name but runs something else. The old ``pgrep -af`` check called
    the box busy for it."""
    decoy = subprocess.Popen(["bash", "-c", "sleep 30; : devtools/testbox/smoke.sh"])
    real = None
    try:
        _wait_exec(decoy)
        script = tmp_path / "smoke.sh"
        script.write_text("sleep 30\nexit 0\n", encoding="utf-8")
        real = subprocess.Popen(["bash", str(script)])
        _wait_exec(real)
        hits = dict(verify._box_scripts_running())
        assert decoy.pid not in hits
        assert hits.get(real.pid) == "smoke.sh"
        # Another box run blocks the stage, naming the script.
        busy = verify._box_busy()
        assert busy is not None and "smoke.sh" in busy
    finally:
        for p in (decoy, real):
            if p is not None:
                p.kill()
                p.wait(timeout=10)


def test_a_ps_listing_keeps_a_script_path_with_a_space(tmp_path) -> None:
    """PR #558 review: without /proc, ``ps`` output split the path at its space."""
    script = tmp_path / "wash data" / "smoke.sh"
    script.parent.mkdir()
    script.write_text("#!/bin/bash\n")
    argv = verify._ps_argv(f"bash -o pipefail {script} --reuse")  # noqa: SLF001
    assert argv == ["bash", "-o", "pipefail", str(script), "--reuse"]
    assert verify._box_script_of(argv) == "smoke.sh"  # noqa: SLF001
    assert verify._ps_argv("grep smoke.sh") == ["grep", "smoke.sh"]  # noqa: SLF001
    assert verify._box_script_of(verify._ps_argv(f'bash -c "cd {tmp_path} && ./smoke.sh"')) is None  # noqa: SLF001


def test_a_ps_listing_keeps_a_relative_script_path_that_is_not_on_disk_here() -> None:
    """PR #558 review: a relative path with a space, launched from another
    directory, does not exist from the verifier's directory; it still reads as the
    box script, while a script that only takes a box script's name as its argument
    does not."""
    argv = verify._ps_argv("bash -o pipefail work tree/devtools/testbox/smoke.sh --reuse")  # noqa: SLF001
    assert argv == ["bash", "-o", "pipefail", "work tree/devtools/testbox/smoke.sh", "--reuse"]
    assert verify._box_script_of(argv) == "smoke.sh"  # noqa: SLF001
    assert verify._box_script_of(verify._ps_argv("bash ./run.sh smoke.sh")) is None  # noqa: SLF001
    assert verify._box_script_of(verify._ps_argv('bash -c cd work tree/x/smoke.sh')) is None  # noqa: SLF001
