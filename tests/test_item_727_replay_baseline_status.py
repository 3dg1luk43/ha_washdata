"""Item 727a / PR #558 review round 9: the Playground's terminal-drop baseline is
cached per stored-cycle list, and a label removed from a promoted run changes its
status in place (``status_generation``), not the list. The cache key missed it, so
a replay after the edit still read the baseline built with the run counted."""
from __future__ import annotations

from typing import Any

from custom_components.ha_washdata import playground


class _Store:
    def __init__(self) -> None:
        self.cycles: list[dict[str, Any]] = [{"id": "a", "status": "completed"}]
        self.status_generation = 0

    def get_past_cycles(self) -> list[dict[str, Any]]:
        return self.cycles


def test_a_status_edit_rebuilds_the_replay_baseline(monkeypatch) -> None:
    built: list[int] = []

    def fake_baseline(cycles: list[dict[str, Any]], stop: float) -> Any:
        built.append(sum(c["status"] == "completed" for c in cycles))
        return (float(built[-1]), None)

    monkeypatch.setattr(playground, "terminal_drop_baseline_for", fake_baseline)
    playground._TERMINAL_DROP_BASELINES.clear()  # noqa: SLF001
    store = _Store()
    assert playground._sim_terminal_drop_baseline(store, 4.0) == (1.0, None)  # noqa: SLF001
    assert playground._sim_terminal_drop_baseline(store, 4.0) == (1.0, None)  # noqa: SLF001
    assert built == [1]  # cached
    store.cycles[0]["status"] = "interrupted"
    store.status_generation += 1
    assert playground._sim_terminal_drop_baseline(store, 4.0) == (0.0, None)  # noqa: SLF001
