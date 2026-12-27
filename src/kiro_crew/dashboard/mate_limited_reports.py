"""Worker reports and a spent usage limit, for :mod:`kiro_crew.dashboard.mate_thread_wakes`.

A limit holds a Bot's reports until its reset (:func:`_limit_holds`). A report wake it
refused leaves them owed (:func:`_owe_again`), sent again after a delay when no reset is
ahead (:func:`_reports_wait`).
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from typing import Any

from kiro_crew.dashboard import mate_pending_writer

logger = logging.getLogger(__name__)

#: Seconds before reports a usage limit refused are sent again when no reset is ahead: the
#: first wait, doubled for each refusal in a row, and the longest.
_RESEND_FLOOR_SECS = 60.0
_RESEND_MAX_SECS = 900.0


def _carried(
    state: Any,
) -> weakref.WeakKeyDictionary[Any, tuple[dict[str, dict[str, Any]], Any, set[str]]]:
    """The reports each slot's last wake turn carried, with the thread's newest
    row when it started and the servers it was the first to name as waiting for a
    sign-in, until that turn ends. By slot, not key: a chat closed and opened again
    keeps its key while the closed one's turn may still run."""
    return vars(state).setdefault("_crewmate_carried_reports", weakref.WeakKeyDictionary())


def _rows(slot: Any) -> list[dict[str, Any]]:
    messages = getattr(slot, "messages", None)
    return messages if isinstance(messages, list) else []


def _rows_since(
    rows: list[dict[str, Any]], last: dict[str, Any] | None
) -> list[dict[str, Any]] | None:
    """*rows* after *last*, or ``None`` once *last* is gone. By identity: a count would
    be off once the in-memory window is full and drops its oldest rows."""
    if last is None:
        return rows
    at = next((n for n, m in enumerate(rows) if m is last), None)
    return None if at is None else rows[at + 1 :]


def _is_answer(row: dict[str, Any]) -> bool:
    """Whether *row* is a tool call or a reply the chat draws, not a row the gateway wrote.
    A reply worded like a completion is a reply, though ``is_speech_row`` says it is none."""
    from kiro_crew.dashboard import system_notices as notices

    role, content, meta = row.get("role"), row.get("content"), row.get("meta")
    if role != "assistant" or notices.is_gateway_completion_row(row):
        return role == "tool"
    return (
        notices.is_speech_row(role, content, meta)
        or notices.is_subagent_completion_row(content, meta)
        or notices.is_workflow_completion_row(role, content)
    )


def _without_completions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*rows* less the completions the gateway wrote among them: one that lands after a
    limit row is no turn, so the thread still ends on that limit."""
    from kiro_crew.dashboard.system_notices import is_gateway_completion_row

    return [m for m in rows if not is_gateway_completion_row(m)]


def _end_rows(slot: Any) -> list[dict[str, Any]]:
    """The rows that say whether *slot*'s thread ends on a limit (:func:`_without_completions`):
    none when a tool ran after its newest error, since that turn got past the limit."""
    rows = _without_completions(_rows(slot))
    newest = next((m for m in reversed(rows) if m.get("role") in ("error", "tool")), {})
    return [] if newest.get("role") == "tool" else rows


def _same_session_retry_queued(slot: Any, since: list[dict[str, Any]]) -> bool:
    """Whether the turn that wrote *since* met a server error and queued itself again on
    the same live session. A retry on a new session is not one: that session is sent the
    chat's history, and the reports are in it."""
    from kiro_crew.dashboard.chat_utils import (
        TRANSIENT_NOTICE_META_KEY,
        TRANSIENT_NOTICE_RETRYING,
        TRANSIENT_NOTICE_THROTTLE_RETRYING,
        is_synthetic_recovery_item,
    )

    if not any(is_synthetic_recovery_item(item) for item in getattr(slot, "_queue", None) or ()):
        return False
    error = next((m for m in reversed(since) if m.get("role") == "error"), {})
    return (error.get("meta") or {}).get(TRANSIENT_NOTICE_META_KEY) in (
        TRANSIENT_NOTICE_RETRYING,
        TRANSIENT_NOTICE_THROTTLE_RETRYING,
    )


def _limit_holds(slot: Any) -> bool:
    """Whether a report wake in *slot* would meet a spent usage limit: the thread ends
    on a limit that has not reset, or on one that names no reset and is still recent.
    ``usage_limit_pause.hold_in_force`` is not asked: a chat on another harness can set
    it, and it outlasts a limit lifted before its reset."""
    from kiro_crew.dashboard.limit_continue import limit_hold_left

    return limit_hold_left(_end_rows(slot)) > 0


def _look_after_hold(state: Any, key: str, slot: Any) -> None:
    """An app's or the owner's program's wake waits behind reports that a limit holds: flush
    again when that hold ends, so it does not wait for a turn nobody starts."""
    from kiro_crew.dashboard import mate_thread_wakes as wakes
    from kiro_crew.dashboard.limit_continue import limit_hold_left

    looks = vars(state).setdefault("_crewmate_hold_looks", {})
    if key in looks:
        looks.pop(key).cancel()
    if left := limit_hold_left(_end_rows(slot)):
        delay = min(left, _RESEND_MAX_SECS)  # looks again meanwhile: the clock may be set
        looks[key] = asyncio.get_running_loop().call_later(delay, wakes.schedule_flush, state, key)


def _reset_ahead(slot: Any) -> bool:
    """Whether *slot*'s thread ends on a limit that names a reset still ahead."""
    from kiro_crew.dashboard.limit_continue import limit_reset_of

    return limit_reset_of(_end_rows(slot)) is not None and _limit_holds(slot)


def _resends(state: Any) -> dict[str, dict[str, Any]]:
    """Each thread whose last report wake a usage limit refused: the ``refusals`` in a row,
    the limit ``row`` that refused it, whether the wait for that refusal has ``begun``, that
    wait's ``timer`` until it fires, and whether it is ``due`` (the timer fired)."""
    return vars(state).setdefault("_crewmate_report_resends", {})


def _forget_resend(state: Any, key: str) -> None:
    resend = _resends(state).pop(key, None)
    if resend is not None and resend["timer"] is not None:
        resend["timer"].cancel()


def _reports_wait(state: Any, slot: Any) -> bool:
    """Whether *slot*'s reports wait now: for a spent limit's reset (:func:`_limit_holds`) or,
    once a limit refused their wake with no reset ahead, for a delay that grows with each
    refusal in a row. The first ask after a refusal starts that delay, whose end schedules
    the flush, so a refused wake neither repeats at once nor waits for a turn nobody starts."""
    from kiro_crew.dashboard.limit_continue import limit_card

    row, resend = limit_card(_end_rows(slot)), _resends(state).get(slot.key)
    if row is None or resend is None or resend["row"] is not row:
        _forget_resend(state, slot.key)  # another turn's limit, if any, holds as its row says
        return _limit_holds(slot)
    reset_ahead = _reset_ahead(slot)
    if not resend["begun"]:
        if resend["timer"] is not None:
            resend["timer"].cancel()
        resend.update(begun=True, timer=None, due=False)
        if not reset_ahead:
            _start_resend(state, slot.key, resend)
    return reset_ahead or resend["timer"] is not None


def _start_resend(state: Any, key: str, resend: dict[str, Any]) -> None:
    doubled = _RESEND_FLOOR_SECS * 2 ** min(resend["refusals"] - 1, 10)
    delay = min(doubled, _RESEND_MAX_SECS)
    timer = asyncio.get_running_loop().call_later(delay, _resend, state, key, resend)
    resend.update(timer=timer, due=False)


def _resend(state: Any, key: str, resend: dict[str, Any]) -> None:
    from kiro_crew.dashboard import mate_thread_wakes as wakes

    resend.update(timer=None, due=True)
    wakes.schedule_flush(state, key)


def _refused(state: Any) -> weakref.WeakSet[Any]:
    """The slots whose running report wake a usage limit refused, until that turn ends."""
    return vars(state).setdefault("_crewmate_refused_wakes", weakref.WeakSet())


def note_limit_refusal(state: Any, slot: Any, meta: dict[str, Any]) -> bool:
    """*slot*'s turn is about to write its terminal error card, *meta*. When that is a usage
    limit and the turn carries reports, they stay owed (:func:`_owe_again`). True when the
    thread already ends on that limit's row with the same reset: that row says it, so the
    turn writes no other and rings no bell."""
    from kiro_crew.dashboard.chat_utils import USAGE_LIMIT_KIND
    from kiro_crew.dashboard.limit_continue import usage_limit_row

    carried = _carried(state).get(slot)
    if carried is None or meta.get("kind") != USAGE_LIMIT_KIND:
        return False
    _refused(state).add(slot)
    since, row = _rows_since(_rows(slot), carried[1]), usage_limit_row(_end_rows(slot))
    if since is None or any(_is_answer(m) for m in since):
        return False
    return row is not None and row.get("reset_at") == meta.get("reset_at")


def _owe_again(state: Any, slot: Any) -> None:
    """The wake turn that carried *slot*'s reports ended: a spent usage limit that
    refused it (:func:`note_limit_refusal`) leaves them owed, whatever rows the thread
    holds by now, except when the Bot had begun to answer: those reports are in its
    conversation. With the row it started after gone, an answer cannot be told, and the
    reports are owed: sent twice is better than lost. A report still held from the same
    worker is the later one: it is the one sent, and counts the turn ends of both. After a
    server error the wake's own retry is queued: that retry's end decides."""
    from kiro_crew.dashboard import mate_thread_wakes as wakes
    from kiro_crew.dashboard.limit_continue import limit_card

    refused = slot in _refused(state)
    _refused(state).discard(slot)
    carried = _carried(state).pop(slot, None)
    if carried is None:
        return
    reports, last, signs_in = carried
    rows = _rows(slot)
    since = _rows_since(rows, last)
    if _same_session_retry_queued(slot, rows if since is None else since):
        _carried(state)[slot] = carried
        return
    if not refused or any(_is_answer(m) for m in since or ()):
        if state.get_slot(slot.key) is slot:
            _forget_resend(state, slot.key)
        return
    # The refused wake told the Bot of no sign-in: the next one names those servers.
    wakes._sign_in_told(state).get(slot.key, set()).difference_update(signs_in)
    # A wake going out now (its removal write is running) takes them over, as one that ran did.
    going = wakes._delivering(state).get(slot.key, {})
    for worker in reports.keys() & going.keys():
        going[worker]["turns"] += reports.pop(worker)["turns"]
    if not reports:
        return  # a later wake took them all over
    first = {"refusals": 0, "row": None, "begun": False, "timer": None, "due": False}
    resend = _resends(state).setdefault(slot.key, first)
    resend.update(refusals=resend["refusals"] + 1, begun=False)
    if resend["row"] is None or state.get_slot(slot.key) is slot:
        # Read now: by the time the wait begins a later turn may have met a limit of its own.
        resend["row"] = limit_card([m for m in rows if m.get("role") == "error"])
    mate_pending_writer.put_back(state, slot.key, reports)
    logger.info("worker reports owed again on %s: a spent usage limit refused the wake", slot.key)
