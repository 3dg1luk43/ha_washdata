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
"""Pure notification DECISION predicates.

Single source of truth for the "should this notification fire now?" logic that
carries real thresholds (quiet hours, milestone crossings, the pre-completion
window). Both the live integration (``manager.WashDataManager`` - which keeps all
DELIVERY: hass services, notify entities, quiet-hours queueing, presence) and the
Playground simulation (which surfaces "a notification would fire here" markers)
call these, so the panel's what-if timeline matches the running integration.

Nothing here touches Home Assistant; every function is pure given plain config
values + a timestamp, so it is executor-safe. Trivial "is a start/finish service
configured" checks stay inline in the manager (they are config presence checks,
not duplicated logic).

Extracted verbatim from ``manager.py``; guarded by the notification test suite.
"""
from __future__ import annotations

import math
import string
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

from .const import (
    CONF_NOTIFY_QUIET_END_HOUR,
    CONF_NOTIFY_QUIET_START_HOUR,
    STATE_INTERRUPTED,
)


def cycle_end_is_finish(status: Any) -> bool:
    """Whether a cycle that ended with ``status`` counts as a finished run.

    Decides both the "finished" notification and entry into the Clean state (and
    so the unload reminder) - audit MANAGER-10. An ``interrupted`` cycle is a
    false start, a Cancel, a cancelled programme or a plug pulled early (the
    terminal-drop finalize files those as interrupted too): nothing finished,
    nothing to unload. A Finish is stored ``completed`` (item 753) unless it is
    shorter than the Interrupted or Completion Minimum; then it stays
    ``interrupted``, and only a trusted Finish (``user_finish``, pressed on a
    quiet appliance) can be promoted by its programme label (item 725): an
    untrusted one (``user``) stays interrupted. A ``force_stopped``
    cycle (a watchdog or safety stop) ran a programme the user may still want to
    hear about, so it keeps both; the finish template's ``{status}`` tells it
    apart. A missing/unknown status keeps today's behaviour.
    """
    return status != STATE_INTERRUPTED


def notify_key(service: str) -> str:
    """One phone's notify service under either spelling the panel accepts:
    ``notify.mobile_app_phone`` and ``mobile_app_phone`` name the same one
    (PR #558 review). Anything else is kept as given."""
    text = str(service)
    return text.split(".", 1)[1] if text.startswith("notify.") else text


def is_mobile_notify_service(service: str | None) -> bool:
    """Whether a notify target is a companion-app phone: ``mobile_app_<phone>``,
    bare or as ``notify.``. Not ``notify.mobile_application`` or another domain's
    service: neither carries a tag or live controls (PR #558 review)."""
    if not service or not isinstance(service, str):
        return False
    name = notify_key(service)
    return "." not in name and name.startswith("mobile_app_")


def live_replaced_services(
    services: Iterable[str],
    live_services: Iterable[str],
    *,
    enabled: bool,
    live_card: bool,
) -> list[str]:
    """The ``services`` whose start or finished card the live notification
    replaces (#555): companion-app phones that are also Live Progress targets
    (live updates reach no other kind), with the option on and a live card on
    them to stand in for the card (``live_card``). Empty otherwise, so every card
    goes out as before."""
    if not (enabled and live_card):
        return []
    live = {notify_key(s) for s in live_services if is_mobile_notify_service(s)}
    return [
        s for s in services if is_mobile_notify_service(s) and notify_key(s) in live
    ]


def quiet_hours_bounds(options: Any) -> tuple[int, int] | None:
    """Return validated ``(start_hour, end_hour)`` or ``None`` when off.

    Off when either hour is unset/None/non-int/out-of-range, or ``start == end``.
    """
    raw_start = options.get(CONF_NOTIFY_QUIET_START_HOUR)
    raw_end = options.get(CONF_NOTIFY_QUIET_END_HOUR)
    if raw_start is None or raw_end is None:
        return None
    try:
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            return None
        start = int(raw_start)
        end = int(raw_end)
        if start != raw_start or end != raw_end:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= start <= 23) or not (0 <= end <= 23):
        return None
    if start == end:
        # Zero-length window -> feature off (avoids "always quiet" ambiguity).
        return None
    return start, end


def in_quiet_hours(bounds: tuple[int, int] | None, when: datetime) -> bool:
    """Return True when ``when`` falls inside the quiet window ``bounds``.

    Supports windows that wrap midnight (start > end, e.g. 22 -> 7 means
    22:00-06:59). The end hour is exclusive at hour granularity. ``when`` is
    supplied by the caller (the manager passes ``dt_util.now()``; the Playground
    passes the replay timestamp), so this never reads the wall clock.
    """
    if bounds is None:
        return False
    start, end = bounds
    hour = when.hour
    if start < end:
        # Same-day window, e.g. 1 -> 6 covers hours 1..5.
        return start <= hour < end
    # Wrap-around window, e.g. 22 -> 7 covers 22,23,0..6.
    return hour >= start or hour < end


def seconds_until_quiet_end(
    bounds: tuple[int, int] | None, when: datetime
) -> float:
    """Seconds from ``when`` until the next end-of-quiet boundary (end:00).

    Returns 0.0 when the feature is off or ``when`` is not in quiet hours.
    """
    if bounds is None:
        return 0.0
    if not in_quiet_hours(bounds, when):
        return 0.0
    _start, end = bounds
    target = when.replace(hour=end, minute=0, second=0, microsecond=0)
    if target <= when:
        # End hour is earlier today (wrap-around window) -> it lands tomorrow.
        target = target + timedelta(days=1)
    # The target is a local wall-clock time, but the wait is real seconds:
    # subtracting two datetimes that share one ZoneInfo uses their wall-clock
    # fields, so on a DST night the hold ended an hour early (autumn) or late
    # (spring). `timestamp()` honours each side's own UTC offset.
    return max(0.0, target.timestamp() - when.timestamp())


def milestone_crossed(prev_count: int, cur_count: int, milestones: Any) -> int | None:
    """Return the milestone just crossed, or None.

    A milestone ``m`` is crossed when ``prev_count < m <= cur_count``. Empty or
    malformed ``milestones`` is a no-op. If several are crossed in one step the
    largest is returned so a single, most-significant notification fires.
    """
    if not milestones or isinstance(milestones, (str, bytes)):
        return None
    try:
        iterator = list(milestones)
    except TypeError:
        return None
    crossed: int | None = None
    for raw in iterator:
        # Accept genuine positive integers only: reject bool (True/False), fractional
        # floats (50.5 -> 50), and int-like strings ("50") so a milestone the user
        # never configured can't fire.
        if isinstance(raw, bool):
            continue
        try:
            m = int(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if m != raw or m <= 0:
            continue
        if prev_count < m <= cur_count and (crossed is None or m > crossed):
            crossed = m
    return crossed


def should_notify_pre_completion(
    notify_before_end_minutes: float,
    already_notified: bool,
    time_remaining: float | None,
    cycle_progress: float,
    match_ambiguous: bool,
) -> bool:
    """The one-time "almost done" pre-completion gate.

    Fires when the configured lead time is set, we have not already fired, the
    model-estimated remaining time has dropped within the lead window, the cycle
    is not yet complete, and the match is not ambiguous.
    """
    return (
        notify_before_end_minutes > 0
        and not already_notified
        and time_remaining is not None
        and time_remaining <= (notify_before_end_minutes * 60)
        and cycle_progress < 100
        and not match_ambiguous
    )


# ---------------------------------------------------------------------------
# Phases in the live notification (#578)
# ---------------------------------------------------------------------------

#: The panel's phase colours by index (``_PALETTE`` in www/ha-washdata-panel.js,
#: which the Status phase timeline and the phase editor use), so a phone's
#: segmented bar shows each phase in the colour the panel gives it. A test keeps
#: the two lists equal.
PHASE_PALETTE: tuple[str, ...] = (
    "#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
    "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9A6324",
    "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
)

#: The segment for a stretch no phase range covers (a gap, the tail).
PHASE_GAP_COLOR = "#9E9E9E"

#: Separators dropped with an empty placeholder: ``{phase} · 20 min left``
#: reads ``20 min left`` while no phase is known.
PLACEHOLDER_SEPARATORS: tuple[str, ...] = (" · ", " - ", " | ", ", ", ": ")
_SEPARATOR_MARKS = tuple(sep.strip() for sep in PLACEHOLDER_SEPARATORS)


def _strip_edge(text: str, *, lead: bool) -> str:
    """``text`` without whitespace and separator marks at one end."""
    while True:
        new = text.lstrip() if lead else text.rstrip()
        for mark in _SEPARATOR_MARKS:
            if lead and new.startswith(mark):
                new = new[len(mark):]
                break
            if not lead and new.endswith(mark):
                new = new[: -len(mark)]
                break
        if new == text:
            return text
        text = new


def drop_empty_placeholder(template: Any, name: str) -> Any:
    """``template`` with its ``{name}`` fields taken out, for a value that is
    empty (#578: no phase known), so the text reads naturally rather than with a
    hole or the default text.

    Each field goes with one adjacent separator from
    :data:`PLACEHOLDER_SEPARATORS` (the one after it, else the one before it);
    the whitespace left on both sides of the hole collapses to one, and the text
    never starts or ends with a separator. ``{{`` and ``}}`` stay literal braces.
    Anything else (no such field, not a string, a template ``str.format`` cannot
    read) is returned unchanged, so the caller's usual fallback applies.
    """
    if not isinstance(template, str) or "{" + name not in template:
        return template
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError:
        return template
    # [kind, text, touched]: "lit" (unescaped text), "field" (its raw source),
    # "drop" (a field to take out). `touched` marks text next to a dropped field.
    tokens: list[list[Any]] = []
    for literal, field, spec, conversion in parsed:
        if literal:
            if tokens and tokens[-1][0] == "lit":
                tokens[-1][1] += literal
            else:
                tokens.append(["lit", literal, False])
        if field is None:
            continue
        root = field.split(".", 1)[0].split("[", 1)[0]
        if root == name:
            tokens.append(["drop", "", False])
            continue
        raw = "{" + field
        raw += f"!{conversion}" if conversion else ""
        raw += f":{spec}" if spec else ""
        tokens.append(["field", raw + "}", False])
    if not any(t[0] == "drop" for t in tokens):
        return template

    out: list[list[Any]] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token[0] != "drop":
            out.append(token)
            i += 1
            continue
        left = out[-1] if out and out[-1][0] == "lit" else None
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        right = nxt if nxt is not None and nxt[0] == "lit" else None
        if right is None:
            right = ["lit", "", False]
            tokens.insert(i + 1, right)
        for sep in PLACEHOLDER_SEPARATORS:
            if right[1].startswith(sep):
                right[1] = right[1][len(sep):]
                break
        else:
            for sep in PLACEHOLDER_SEPARATORS:
                if left is not None and left[1].endswith(sep):
                    left[1] = left[1][: -len(sep)]
                    break
        if left is not None and left[1][-1:].isspace():
            right[1] = right[1].lstrip()
        if left is not None:
            left[2] = True
        right[2] = True
        i += 1

    kept = [t for t in out if t[0] == "field" or t[1]]
    if kept and kept[0][0] == "lit" and kept[0][2]:
        kept[0][1] = _strip_edge(kept[0][1], lead=True)
    if kept and kept[-1][0] == "lit" and kept[-1][2]:
        kept[-1][1] = _strip_edge(kept[-1][1], lead=False)
    return "".join(
        t[1] if t[0] == "field" else t[1].replace("{", "{{").replace("}", "}}")
        for t in kept
    )


def phase_progress_segments(
    ranges: Any, span_s: Any, total_s: Any
) -> list[dict[str, Any]] | None:
    """The live bar's ``progress_segments`` (#578): the matched program's phase
    ranges laid over a bar of ``total_s`` units.

    The live phase reads range seconds on a timeline of ``span_s``
    (``progress.phase_timeline_span``) at the progress fraction, and the bar is
    that same fraction of ``total_s``, so a range maps to ``total_s / span_s``
    units per second. One segment per range in the panel's colour for its index
    (:data:`PHASE_PALETTE`), a grey segment for each gap and the tail; ranges
    are taken in start order and an overlap is clipped to the earlier range's
    end. Integer lengths by largest remainder sum to exactly ``total_s``, since
    the companion app sets the bar's maximum to that sum. None without a usable
    range, span or total. Never raises.
    """
    try:
        total = int(total_s)
        span = float(span_s)
    except (TypeError, ValueError, OverflowError):
        return None
    if total <= 0 or not math.isfinite(span) or span <= 0.0:
        return None
    if not isinstance(ranges, list):
        return None
    rows: list[tuple[float, float, str]] = []
    for r in ranges:
        if not isinstance(r, dict):
            continue
        try:
            start = float(r.get("start") or 0.0)
            end = float(r.get("end") or 0.0)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(start) and math.isfinite(end) and end > start:
            rows.append((start, end, str(r.get("name") or "")))
    rows.sort()  # the store's own order, so the index is the panel's

    pieces: list[tuple[float, str]] = []
    cursor = 0.0
    for index, (start, end, _name) in enumerate(rows):
        start = max(start, cursor)
        end = min(end, span)
        if end <= start:
            continue
        if start > cursor:
            pieces.append((start - cursor, PHASE_GAP_COLOR))
        pieces.append((end - start, PHASE_PALETTE[index % len(PHASE_PALETTE)]))
        cursor = end
    if not pieces:
        return None
    if cursor < span:
        pieces.append((span - cursor, PHASE_GAP_COLOR))

    scale = total / span
    raw = [length * scale for length, _ in pieces]
    lengths = [math.floor(x) for x in raw]
    order = sorted(range(len(raw)), key=lambda k: (lengths[k] - raw[k], k))
    for k in order[: max(0, total - sum(lengths))]:
        lengths[k] += 1
    # Float noise cannot leave the sum off by more than one unit; settle it on
    # the longest piece so the bar's maximum is exact.
    longest = max(range(len(lengths)), key=lambda k: lengths[k])
    lengths[longest] += total - sum(lengths)

    segments: list[dict[str, Any]] = []
    for length, (_, color) in zip(lengths, pieces, strict=True):
        if length <= 0:
            continue
        if segments and color == PHASE_GAP_COLOR and segments[-1]["color"] == color:
            segments[-1]["length"] += length
            continue
        segments.append({"length": length, "color": color})
    return segments


def phase_update_due(
    announced: tuple[str | None, float | None],
    current: tuple[str | None, float | None],
    shown: tuple[str | None, float | None] | None,
) -> bool:
    """Whether a phase change sends the live update before its interval (#578).

    ``announced`` is the phase the ``phase_started`` trigger last announced
    (``trigger_rules.LiveTriggerTracker.marks``: forward only, a new program
    starts afresh), ``current`` the phase this update would show and ``shown``
    the one the last update showed, each as ``(name, range start)``. Due once the
    announced phase is the one on screen now and the phone shows another: an
    estimate that steps back over a boundary is not a change, and a phase is
    sent once.
    """
    if not announced[0]:
        return False
    return current == announced and shown != announced
