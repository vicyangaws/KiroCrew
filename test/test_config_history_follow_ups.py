"""What the owner is told about the ways back from a change of ``config.json`` stays true.

* an undo of a put back is offered only when the config writer takes that version;
* a bell note about the settings whose log write failed is written at a later sync;
* a version that a save removed between the list and the read is not called damaged;
* the line about a file set aside asks nobody to copy all of its text;
* a version from before 0.10 can be put back over the same settings from a later release.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from test_bots_missing import (
    _begin,
    _call,
    _from_outside,
    _sandbox,
    _settings,
    _State,
    _watch,
)

from kiro_crew.cli_config import _config_cmd
from kiro_crew.config import bots_missing, config_history
from kiro_crew.config import loosening_provenance as lp
from kiro_crew.config import owner_marks
from kiro_crew.config.loader import KiroCrewConfig, config_path, update_config_locked
from kiro_crew.dashboard.handlers import config_pending
from kiro_crew.notifications import config_loss_notes

SECRET = "sk-not-a-real-key-0123456789"
_PLAIN = {"deepseek_env": {"DEEPSEEK_API_KEY": SECRET}}


@pytest.fixture(autouse=True)
def quiet_sel():
    with patch("kiro_crew.dashboard.handlers.security._sel") as sel:
        sel.return_value = MagicMock()
        yield sel


def _save(document: dict) -> None:
    update_config_locked(config_path(), mutate=lambda _now: document, allow_bot_loss=True)


def _restore(wanted: str | None = None) -> None:
    _config_cmd(argparse.Namespace(config_action="restore", id=wanted))


# ── the undo of a put back ──


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before, after, undo",
    [({}, _PLAIN, False), (_PLAIN, _PLAIN, True), ({}, {}, True)],
    ids=["a new plain key", "the same old key", "no key"],
)
async def test_an_undo_is_offered_only_when_the_writer_takes_it(
    monkeypatch, before, after, undo
) -> None:
    monkeypatch.setattr(lp, "enforcement_active", lambda: False)
    state = _State()
    config_path().parent.mkdir(parents=True, exist_ok=True)
    _from_outside(_settings("a", "b", agent=before))
    config_history.keep(config_path().read_bytes())
    bots_missing.started(config_path().read_bytes())
    _from_outside(_settings(agent=after, note="after"))
    _watch()
    card = (await _call(state, "get"))[1]["loss"]
    assert card["can_undo"] is undo
    status, body = await _call(state, "put-back", {"at": card["at"], "over": card["over"]})
    assert (status, body["undo"]) == (200, undo)
    assert set(json.loads(config_path().read_bytes())["agents"]) == {"a", "b"}

    status, body = await _call(state, "undo", {"at": card["at"]})
    assert SECRET not in json.dumps(body)
    if undo:
        assert status == 200 and json.loads(config_path().read_bytes())["note"] == "after"
    else:
        assert (status, body["code"]) == (409, "not_open")


# ── a bell note whose log write failed ──


class _FullDisk(_State):
    """A log that cannot be written while *full*; *saved* is what a restart would read."""

    full = True

    def __init__(self) -> None:
        super().__init__()
        self.saved: list[dict] = []
        self.stored: list[list[dict]] = []

    def _write(self, rows: list[dict]) -> bool:
        if self.full:
            return False
        self.saved = json.loads(json.dumps(rows))
        self.stored.append(self.saved)
        return True

    async def _rewrite_notifications_async(self) -> bool:  # type: ignore[override]
        return self._write(self._notification_log)

    async def ack_notification(self, ts: str, *, fields: dict | None = None) -> bool:
        # As the coordinator: the whole log is written with the note read, then memory is.
        changed = {**(fields or {}), "acked": True}
        log = self._notification_log
        if not self._write([{**n, **changed} if n["ts"] == ts else n for n in log]):
            return False
        for note in log:
            if note["ts"] == ts:
                note.update(changed)
        return True


def _records(state: _FullDisk) -> list[tuple[str, bool, bool]]:
    key = config_loss_notes.NOTE_KEY
    return [(n[key]["kind"], n[key]["resolved"], bool(n.get("acked"))) for n in state.saved]


async def _synced_with_room(state: _FullDisk) -> None:
    """One sync on the full disk, one with room, and one that then has nothing to write."""
    state.full, state.saved = True, []
    await config_loss_notes.publish(state)
    assert state.saved == []
    state.full = False
    await config_loss_notes.publish(state)
    writes = len(state.stored)
    await config_loss_notes.publish(state)
    assert len(state.stored) == writes


@pytest.mark.asyncio
async def test_a_loss_note_is_written_once_there_is_room() -> None:
    state = _FullDisk()
    _begin("a", "b")
    _from_outside(_settings())
    _watch()
    await _synced_with_room(state)
    assert _records(state) == [("bots", False, False)]

    _from_outside(_settings("a", "b"))
    _watch()
    await _synced_with_room(state)
    assert _records(state) == [("bots", True, True)]


@pytest.mark.asyncio
async def test_a_refused_save_note_is_written_once_there_is_room() -> None:
    state = _FullDisk()
    owner_marks.put(owner_marks.REFUSED_SAVE, "bots")
    await _synced_with_room(state)
    assert _records(state) == [("refused", False, False)]


@pytest.mark.asyncio
async def test_a_sandbox_note_is_written_once_there_is_room(monkeypatch) -> None:
    state = _FullDisk()
    _sandbox(monkeypatch, "off")
    await _synced_with_room(state)
    assert _records(state) == [("sandbox", False, False)]
    _sandbox(monkeypatch, "auto")
    await _synced_with_room(state)
    assert _records(state) == [("sandbox", True, True)]


@pytest.mark.asyncio
async def test_a_sandbox_turned_off_again_is_told_while_the_disk_is_full(monkeypatch) -> None:
    state = _FullDisk()
    for mode in ("off", "auto", "off"):
        _sandbox(monkeypatch, mode)
        await config_loss_notes.publish(state)
    assert len(state._notification_log) == 2
    _sandbox(monkeypatch, "auto")
    state.full = False
    await config_loss_notes.publish(state)
    assert _records(state) == [("sandbox", True, True)] * 2


@pytest.mark.asyncio
async def test_no_stored_log_holds_a_loss_note_resolved_but_unread(monkeypatch) -> None:
    state = _FullDisk()
    state.full = False
    _sandbox(monkeypatch, "off")
    await config_loss_notes.publish(state)
    _sandbox(monkeypatch, "auto")
    # Another note's write, at the moment this one is about to be acknowledged.
    acknowledge = state.ack_notification

    async def beside_another_write(ts: str, **kwargs) -> bool:
        await state._rewrite_notifications_async()
        return await acknowledge(ts, **kwargs)

    monkeypatch.setattr(state, "ack_notification", beside_another_write)
    await config_loss_notes.publish(state)
    key = config_loss_notes.NOTE_KEY
    seen = [(rows[0][key]["resolved"], bool(rows[0].get("acked"))) for rows in state.stored]
    assert (True, False) not in seen and seen[-1] == (True, True)


@pytest.mark.asyncio
async def test_a_held_edit_note_is_written_once_there_is_room() -> None:
    state = _FullDisk()
    pending = [{"leaf": "config.json", "signature": "s1", "changes": []}]
    await config_pending._publish(state, pending)
    assert state.saved == []
    state.full = False
    await config_pending._publish(state, pending)
    assert [note[config_pending.NOTE_KEY]["signature"] for note in state.saved] == ["s1"]
    writes = len(state.stored)
    await config_pending._publish(state, pending)
    assert len(state.stored) == writes


# ── a version removed between the list and the read ──


def _after_the_list(monkeypatch, change) -> None:
    real, lists = config_history.copies, []

    def listed() -> list[config_history.Copy]:
        found = real()
        lists.append(found)
        if len(lists) == 1:
            change(found)
        return found

    monkeypatch.setattr(config_history, "copies", listed)


@pytest.mark.parametrize("which", [0, -1], ids=["the newest", "the oldest"])
def test_a_version_removed_after_the_list_is_not_damaged(monkeypatch, capsys, which) -> None:
    for note in range(3):
        _save(_settings("a", note=note))
    removed = config_history.copies()[which]
    _after_the_list(monkeypatch, lambda found: found[which].path.unlink())
    _restore()
    said = capsys.readouterr()
    assert "damaged" not in said.err and removed.digest not in said.out


def test_a_damaged_version_beside_a_removed_one_is_reported(monkeypatch, capsys) -> None:
    for note in range(3):
        _save(_settings("a", note=note))

    def change(found: list[config_history.Copy]) -> None:
        found[-1].path.unlink()
        found[1].path.write_bytes(b"{")

    _after_the_list(monkeypatch, change)
    _restore()
    assert "1 kept version(s)" in capsys.readouterr().err


# ── the line about a file set aside ──


def test_the_set_aside_line_asks_for_no_copy_of_the_text(tmp_path, caplog) -> None:
    aside = tmp_path / "config.json.replaced"
    aside.write_text(json.dumps(_settings("a", agent=_PLAIN)), encoding="utf-8")
    config_history.SetAside(source=config_path(), kept_at=aside).report()
    assert str(aside) in caplog.text and "`kirocrew config edit`" in caplog.text
    assert "set the settings you want" in caplog.text
    assert "all of its text" not in caplog.text and "paste" not in caplog.text
    assert SECRET not in caplog.text


# ── the same settings from before 0.10 ──


_HELPER = {"kiro_agent": "my-template", "member_id": "id-1"}
_ROWS = {"kirocrew": {}, "helper": _HELPER}


def _written_by(version: str, *, rows: dict = _ROWS, **more: object) -> bytes:
    """A ``config.json`` *version* wrote; ``default_agent=None`` leaves the key out."""
    document = {"agents": rows, "default_agent": "helper", **more}
    if document["default_agent"] is None:
        del document["default_agent"]
    return json.dumps({**document, "meta": {"lastTouchedVersion": version}}).encode()


@pytest.mark.parametrize("by", ["number", "id"])
@pytest.mark.parametrize("kept_again", [False, True], ids=["one copy", "a later copy too"])
def test_a_version_from_before_0_10_brings_its_template(
    monkeypatch, capsys, by, kept_again
) -> None:
    monkeypatch.setattr(lp, "enforcement_active", lambda: False)
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_history.keep(_written_by("0.9.3"), 1_700_000_000)
    if kept_again:
        config_history.keep(_written_by("0.10.1", note="between"), 1_700_000_100)
        config_history.keep(_written_by("0.10.1"), 1_700_000_200)
    config_path().write_bytes(_written_by("0.10.1"))
    old = config_history.copies()[-1]
    if by == "id":
        _restore(old.digest)
    else:
        number = len(config_history.copies())
        monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr("builtins.input", lambda _prompt: str(number))
        _restore()
    assert "already in effect" not in capsys.readouterr().out
    assert json.loads(config_path().read_bytes())["meta"]["lastTouchedVersion"] == "0.9.3"
    assert KiroCrewConfig.load().agent.default_agent == "my-template"
    assert json.loads(config_path().read_bytes())["agent"]["default_agent"] == "my-template"


def test_the_version_in_effect_is_still_said_to_be(monkeypatch, capsys) -> None:
    monkeypatch.setattr(lp, "enforcement_active", lambda: False)
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_history.keep(_written_by("0.10.0"), 1_700_000_000)
    config_path().write_bytes(_written_by("0.10.1"))
    was = config_path().read_bytes()
    _restore(config_history.copies()[0].digest)
    assert "already in effect" in capsys.readouterr().out
    assert config_path().read_bytes() == was


def _before_0_10_put_back(monkeypatch, capsys, **shape: object) -> tuple[str, str]:
    """A file from before 0.10 put back over the same settings from 0.10.1: its id and output.

    *shape* goes to every :func:`_written_by` call.
    """
    monkeypatch.setattr(lp, "enforcement_active", lambda: False)
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_history.keep(_written_by("0.9.3", **shape), 1_700_000_000)
    config_history.keep(_written_by("0.10.1", note="between", **shape), 1_700_000_100)
    config_history.keep(_written_by("0.10.1", **shape), 1_700_000_200)
    config_path().write_bytes(_written_by("0.10.1", **shape))
    wanted = config_history.copies()[0].digest
    capsys.readouterr()
    _restore(wanted)
    return wanted, capsys.readouterr().out


def _stamp() -> str:
    return json.loads(config_path().read_bytes())["meta"]["lastTouchedVersion"]


def test_a_later_copy_of_the_same_id_ends_the_template_again(monkeypatch, capsys) -> None:
    wanted, _ = _before_0_10_put_back(monkeypatch, capsys)
    assert _stamp() == "0.9.3"
    _restore(wanted)
    said = capsys.readouterr().out
    assert "already in effect" not in said and _stamp() == "0.10.1"
    assert KiroCrewConfig.load().agent.default_agent != "my-template"
    # The way back it offers brings the template again.
    assert f"To undo this: kirocrew config restore {wanted}" in said
    _restore(wanted)
    assert KiroCrewConfig.load().agent.default_agent == "my-template"


def test_the_list_marks_the_copy_that_is_in_effect(monkeypatch, capsys) -> None:
    _before_0_10_put_back(monkeypatch, capsys)
    _restore()
    marked = [line for line in capsys.readouterr().out.splitlines() if "(in effect now)" in line]
    when = {
        copy.since.astimezone().strftime("%Y-%m-%d %H:%M:%S"): b'"0.9.3"' in copy.path.read_bytes()
        for copy in config_history.copies()
    }
    assert len(marked) == 1
    assert [old for at, old in when.items() if at in marked[0]] == [True]


@pytest.mark.parametrize("loaded", [False, True], ids=["before a load", "after a load"])
def test_the_printed_undo_ends_the_template(monkeypatch, capsys, loaded) -> None:
    _, said = _before_0_10_put_back(monkeypatch, capsys)
    line = "To undo this: kirocrew config set agent.default_agent kirocrew"
    assert "Chats without a Bot use the default Bot's template again." in said and line in said
    if loaded:
        assert KiroCrewConfig.load().agent.default_agent == "my-template"
    key, value = line.split("kirocrew config set ")[1].split()
    _config_cmd(argparse.Namespace(config_action="set", key=key, value=value))
    assert KiroCrewConfig.load().agent.default_agent == "kirocrew"


@pytest.mark.parametrize(
    "shape",
    [
        {"rows": {"helper": _HELPER, "kirocrew": {}}, "default_agent": None},
        {"rows": {"helper": _HELPER, "kirocrew": {}}, "default_agent": "gone"},
        {"rows": {"kirocrew": {}, "default": _HELPER}, "default_agent": None},
    ],
    ids=["no default Bot", "a default Bot that names no row", "a row called default"],
)
def test_a_version_whose_default_bot_the_load_picks_brings_its_template(
    monkeypatch, capsys, shape
) -> None:
    _, said = _before_0_10_put_back(monkeypatch, capsys, **shape)
    assert "already in effect" not in said and _stamp() == "0.9.3"
    assert "Chats without a Bot use the default Bot's template again." in said
    assert KiroCrewConfig.load().agent.default_agent == "my-template"


def test_an_ordinary_restore_says_nothing_of_the_template(monkeypatch, capsys) -> None:
    monkeypatch.setattr(lp, "enforcement_active", lambda: False)
    for note in range(2):
        _save(_settings("a", note=note))
    capsys.readouterr()
    _restore(config_history.copies()[-1].digest)
    said = capsys.readouterr().out
    assert "template" not in said and "To undo this: kirocrew config restore" in said


@pytest.mark.asyncio
async def test_a_refused_save_is_told_after_a_full_disk_and_a_restart() -> None:
    state = _FullDisk()
    owner_marks.put(owner_marks.REFUSED_SAVE, "bots")
    await config_loss_notes.publish(state)
    assert owner_marks.read(owner_marks.REFUSED_SAVE) is not None
    restarted = _FullDisk()
    restarted.full = False
    await config_loss_notes.publish(restarted)
    assert _records(restarted) == [("refused", False, False)]
    assert owner_marks.read(owner_marks.REFUSED_SAVE) is None


@pytest.mark.asyncio
async def test_a_refused_save_mark_goes_once_the_retry_lands() -> None:
    state = _FullDisk()
    owner_marks.put(owner_marks.REFUSED_SAVE, "bots")
    await config_loss_notes.publish(state)
    await config_loss_notes.publish(state)
    assert owner_marks.read(owner_marks.REFUSED_SAVE) is not None
    state.full = False
    await config_loss_notes.publish(state)
    assert _records(state) == [("refused", False, False)]
    assert owner_marks.read(owner_marks.REFUSED_SAVE) is None


@pytest.mark.asyncio
async def test_a_sandbox_note_rings_after_a_full_disk_and_a_restart(monkeypatch) -> None:
    state = _FullDisk()
    _sandbox(monkeypatch, "off")
    await config_loss_notes.publish(state)
    assert owner_marks.read(owner_marks.SANDBOX_OFF_TOLD) is None
    restarted = _FullDisk()
    restarted.full = False
    await config_loss_notes.publish(restarted)
    assert _records(restarted) == [("sandbox", False, False)]
    assert owner_marks.read(owner_marks.SANDBOX_OFF_TOLD) is not None


@pytest.mark.asyncio
async def test_the_sandbox_mark_is_left_once_the_retry_lands(monkeypatch) -> None:
    state = _FullDisk()
    _sandbox(monkeypatch, "off")
    await config_loss_notes.publish(state)
    await config_loss_notes.publish(state)
    assert owner_marks.read(owner_marks.SANDBOX_OFF_TOLD) is None
    state.full = False
    await config_loss_notes.publish(state)
    assert _records(state) == [("sandbox", False, False)]
    assert owner_marks.read(owner_marks.SANDBOX_OFF_TOLD) is not None


@pytest.mark.asyncio
async def test_a_stale_sandbox_note_is_closed_while_it_is_off_again(monkeypatch) -> None:
    state = _FullDisk()
    for mode in ("off", "auto", "off"):
        _sandbox(monkeypatch, mode)
        await config_loss_notes.publish(state)
    state.full = False
    await config_loss_notes.publish(state)
    assert _records(state) == [("sandbox", True, True), ("sandbox", False, False)]
