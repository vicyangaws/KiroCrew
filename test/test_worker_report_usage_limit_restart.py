"""Worker reports a spent usage limit refused, and the record that outlasts a restart.

``mate_pending_writer`` removes a batch from the record before its wake starts. When a limit
refuses that wake, ``mate_limited_reports`` puts the batch back, on disk too, and nothing that
happens while a removal is being written loses a report or sends it twice.
"""

from __future__ import annotations

import asyncio

import pytest
from test_worker_report_usage_limit import (  # noqa: F401  (``dispatched`` is a fixture)
    _capture_resends,
    _limit_row,
    _record_written,
    _refuse,
    _reopened,
    _settle_all,
    _Slot,
    _State,
    dispatched,
)

from kiro_crew import members as members_mod
from kiro_crew.dashboard import mate_pending_reports as store
from kiro_crew.dashboard import mate_pending_writer as writer
from kiro_crew.dashboard import mate_thread_wakes as wakes

PAST = "2020-01-01T00:00:00+00:00"
AHEAD = "2999-01-01T00:00:00+00:00"


def _kept() -> dict:
    return store.load(store.record_path())


def _bot_and_worker() -> tuple[_Slot, _Slot, _State]:
    mate = _Slot("member-atlas", mode=members_mod.DM_SLOT_MODE, agent="atlas")
    worker = _Slot("chat-worker-1", agent="kirocrew-mate-worker", created_by=mate.key)
    return mate, worker, _State(mate, worker)


async def _after_a_restart(*rows: dict) -> tuple[_Slot, _State]:
    """The next process: its Bot thread shows *rows*, and the record is read back."""
    mate, _worker, state = _bot_and_worker()
    mate.messages = list(rows)
    await wakes.restore_pending_reports(state)
    await _settle_all(state)
    return mate, state


@pytest.mark.asyncio
async def test_a_refused_report_is_kept_over_a_restart_and_sent_once(dispatched):  # noqa: F811
    mate, worker, state = _bot_and_worker()
    wakes.note_turn_end(state, worker, "WORKER-RESULT-1.")
    await _settle_all(state)
    assert (len(dispatched), _kept()) == (1, {})
    _refuse(state, mate, _limit_row(AHEAD))
    await _settle_all(state)
    assert list(_kept()[mate.key]) == [worker.key]

    # The reset has passed, and the thread went on since: the kept report goes out at start.
    answered = {"role": "assistant", "content": "Hi."}
    _mate, after = await _after_a_restart(_limit_row(PAST), answered)
    assert len(dispatched) == 2 and "WORKER-RESULT-1." in dispatched[1]
    assert _kept() == {}
    await _after_a_restart(_limit_row(PAST), answered)
    assert len(dispatched) == 2


@pytest.mark.asyncio
async def test_after_a_restart_a_refused_report_waits_for_the_chats_next_turn(
    dispatched,  # noqa: F811
):
    """The chat still ends on the refused turn's card, which reads as a cut turn."""
    mate, worker, state = _bot_and_worker()
    wakes.note_turn_end(state, worker, "WORKER-RESULT-1.")
    await _settle_all(state)
    _refuse(state, mate, _limit_row(PAST))
    await _settle_all(state)
    earlier = {"role": "assistant", "content": "Earlier."}
    mate, after = await _after_a_restart(earlier, _limit_row(PAST))
    assert (len(dispatched), list(_kept()[mate.key])) == (1, [worker.key])

    mate.messages += [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hi."}]
    wakes.note_turn_end(after, mate, "Hi.")
    await _settle_all(after)
    assert len(dispatched) == 2 and "WORKER-RESULT-1." in dispatched[1]


@pytest.mark.asyncio
async def test_a_kept_report_a_limit_refused_is_sent_again_after_the_delay(
    monkeypatch, dispatched  # noqa: F811
):
    """The refused turn's card reads as a turn the stop cut; that wait is not this report's."""
    store.save(
        store.record_path(),
        {
            "member-atlas": {
                "chat-worker-1": {
                    "key": "chat-worker-1",
                    "title": "t",
                    "reply": "WORKER-RESULT-1.",
                    "cut": False,
                    "turns": 1,
                    "unusable": {},
                }
            }
        },
    )
    resends = _capture_resends(monkeypatch)
    mate, state = await _after_a_restart({"role": "assistant", "content": "Earlier."})
    assert len(dispatched) == 1
    _refuse(state, mate, _limit_row(PAST))
    await _settle_all(state)
    assert [delay for delay, _fire in resends] == [60]
    resends.pop()[1]()
    await _settle_all(state)

    assert len(dispatched) == 2 and "WORKER-RESULT-1." in dispatched[1]


@pytest.fixture
def removal(monkeypatch):
    """Run ``removal.during`` once, while a batch's removal is being written."""

    class _Removal:
        during = None

    real_take = writer.take_for_delivery

    def take(state, key, reports):
        generation = real_take(state, key, reports)
        during, _Removal.during = _Removal.during, None
        if during is not None:
            asyncio.get_running_loop().call_soon(during)
        return generation

    monkeypatch.setattr(writer, "take_for_delivery", take)
    return _Removal


@pytest.mark.asyncio
async def test_a_limit_that_lands_while_the_removal_is_written_holds_the_report(
    dispatched, removal  # noqa: F811
):
    mate, worker, state = _bot_and_worker()
    removal.during = lambda: mate.messages.append(_limit_row(AHEAD))
    wakes.note_turn_end(state, worker, "WORKER-RESULT-1.")
    await _settle_all(state)

    assert removal.during is None and dispatched == []
    assert list(wakes._pending(state)[mate.key]) == [worker.key]
    assert list(_kept()[mate.key]) == [worker.key]


@pytest.mark.asyncio
async def test_a_close_during_the_removal_of_a_due_resend_schedules_it_again(
    monkeypatch, dispatched, removal  # noqa: F811
):
    resends = _capture_resends(monkeypatch)
    mate, worker, state = _bot_and_worker()
    wakes.note_turn_end(state, worker, "WORKER-RESULT-1.")
    await _settle_all(state)
    _refuse(state, mate, _limit_row(PAST))
    await _settle_all(state)
    removal.during = lambda: setattr(mate, "is_closing", True)
    resends.pop()[1]()
    await _settle_all(state)
    assert (len(dispatched), [delay for delay, _fire in resends]) == (1, [60])

    mate.is_closing = False  # the close was refused
    resends.pop()[1]()
    await _settle_all(state)
    assert len(dispatched) == 2


@pytest.mark.asyncio
async def test_a_closed_chats_refusal_during_the_removal_joins_the_wake_going_out(
    dispatched, removal  # noqa: F811
):
    """Put back on its own, the older report would reach the Bot after the newer one."""
    state = _State()
    old, new = await _reopened(state, dispatched)
    new.messages.append({"role": "assistant", "content": "Noted."})
    wakes.note_turn_end(state, new, "Noted.")
    removal.during = lambda: _refuse(state, old, _limit_row(PAST))
    wakes._record_report(state, new.key, "chat-worker-1", "t", "WORKER-RESULT-3.")
    await _settle_all(state)

    assert removal.during is None and len(dispatched) == 3
    assert "WORKER-RESULT-3." in dispatched[2] and "WORKER-RESULT-1." not in dispatched[2]
    assert not wakes._pending(state).get(new.key) and _kept() == {}


@pytest.mark.asyncio
async def test_a_refused_report_the_full_record_has_no_room_for_leaves_the_rest_saved(
    monkeypatch, dispatched  # noqa: F811
):
    """Its room went to other reports while its turn ran: it waits in memory."""
    mate, worker, state = _bot_and_worker()
    wakes.note_turn_end(state, worker, "WORKER-RESULT-1.")
    await _settle_all(state)
    other = wakes._record_report(state, "member-other", "chat-worker-2", "t", "WORKER-RESULT-2.")
    assert await wakes._written(state, other)
    monkeypatch.setattr(store, "_MAX_BYTES", len(store._serialized(_kept())) + 10)
    _refuse(state, mate, _limit_row(AHEAD))
    await _record_written()

    assert list(wakes._pending(state)[mate.key]) == [worker.key]
    assert await wakes._written(state, wakes._pending_generation(state))
    assert list(_kept()) == ["member-other"]
