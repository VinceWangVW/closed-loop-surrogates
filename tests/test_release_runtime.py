"""Local orchestration invariants, exercised without training or a GPU."""

from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from pde_control.records import file_hash
from pde_control.release import run
from pde_control.release.runtime import bundle_transaction


def test_frozen_stage_recovers_from_copy_failure(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    work = tmp_path / "work"
    origin.mkdir()
    (origin / "input").write_bytes(b"verified input")
    source = SimpleNamespace(root=origin, files={"input": None},
                             pin=lambda name: {"sha256": file_hash(origin / name)})

    def interrupted(original, output):
        output.write(original.read(3))
        raise OSError("synthetic interrupted copy")

    with monkeypatch.context() as patch:
        patch.setattr(run.shutil, "copyfileobj", interrupted)
        with pytest.raises(OSError):
            run.populate(work, source)
    assert not (work / "input").exists()
    run.populate(work, source)
    assert (work / "input").read_bytes() == b"verified input"


def test_bundle_transactions_serialize_shared_data(tmp_path):
    lock = tmp_path / "data.lock"
    waiting = Event()
    entered = Event()
    order = []

    def worker():
        waiting.set()
        with bundle_transaction(lock):
            order.append("second")
            entered.set()

    thread = Thread(target=worker)
    with bundle_transaction(lock):
        thread.start()
        assert waiting.wait(2)
        assert not entered.is_set()
        order.append("first")
    thread.join(timeout=2)
    assert order == ["first", "second"]
    assert not thread.is_alive()


def test_edited_schedule_is_rejected(tmp_path):
    exact = Path(run.PACKAGE_ROOT) / run.DEFAULT_SCHEDULE
    made_copy = tmp_path / "schedule.json"
    made_copy.write_bytes(exact.read_bytes())
    assert len(run.load_schedule(made_copy, "e11")["tasks"]) == 9792
    made_copy.write_bytes(made_copy.read_bytes() + b" ")
    with pytest.raises(ValueError, match="published production SHA256"):
        run.load_schedule(made_copy, "e11")
