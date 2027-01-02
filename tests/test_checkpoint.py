"""Automatic checkpoints and resuming from them."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import threading
import textwrap

import pytest

from titoos import (
    Agent,
    Checkpointer,
    CheckpointError,
    CheckpointStore,
    FileCheckpointStore,
    Kernel,
    SnapshotIntegrityError,
    SQLiteCheckpointStore,
)

KEY = b"k" * 32


@pytest.fixture(params=["file", "sqlite"])
def new_store(request, tmp_path):
    stores = []

    def build(**options):
        if request.param == "file":
            store = FileCheckpointStore(tmp_path / "checkpoints", **options)
        else:
            store = SQLiteCheckpointStore(tmp_path / "checkpoints.db", **options)
        stores.append(store)
        return store

    yield build
    for store in stores:
        store.close()


class Counter(Agent):
    def __init__(self, name):
        super().__init__(name)
        self.count = 0

    def step(self, ctx):
        self.count += 1

    def save_state(self):
        return {"count": self.count}

    def load_state(self, data):
        self.count = data["count"]


FACTORIES = {"Counter": Counter}


def test_kernel_and_file_store_work_without_sqlite(tmp_path):
    code = textwrap.dedent("""
        import builtins
        import sys

        original_import = builtins.__import__

        def without_sqlite(name, *args, **kwargs):
            if name in {"sqlite3", "_sqlite3"}:
                raise ModuleNotFoundError("SQLite is unavailable", name=name)
            return original_import(name, *args, **kwargs)

        builtins.__import__ = without_sqlite
        from titoos import Checkpointer, FileCheckpointStore, Kernel, SQLiteCheckpointStore

        kernel = Kernel(checkpoint=Checkpointer(FileCheckpointStore(sys.argv[1])))
        kernel.run(0)
        assert kernel.snapshot().tick == 0
        try:
            SQLiteCheckpointStore(":memory:")
        except ModuleNotFoundError as error:
            assert error.name == "sqlite3"
        else:
            raise AssertionError("SQLite store did not require sqlite3")
    """)
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


def resume(store, **options):
    return Kernel.resume(
        Checkpointer(store, **options), FACTORIES, setup=lambda k: k.register(Counter("a"))
    )


def test_a_store_keeps_the_newest_and_replaces_a_tick(new_store):
    store = new_store(keep=2)
    assert store.ticks() == ()
    for tick in (1, 2, 10):
        store.save(tick, b"%d" % tick)
    store.save(10, b"ten")
    assert store.ticks() == (2, 10)
    assert store.load(10) == b"ten"
    with pytest.raises(KeyError):
        store.load(1)
    with pytest.raises(ValueError):
        new_store(keep=0)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_checkpoints_are_private(new_store, tmp_path):
    new_store().save(1, b"x")
    for path in tmp_path.rglob("*"):
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0


def test_every_n_ticks_and_when_the_run_stops(new_store):
    store = new_store(keep=None)
    resume(store, every=3).run(7)
    assert store.ticks() == (3, 6, 7)


def test_run_saves_the_initial_state_even_without_advancing(new_store):
    store = new_store()
    kernel = Kernel(checkpoint=Checkpointer(store))
    kernel.register(Counter("a"))

    kernel.run(0)

    assert store.ticks() == (0,)
    assert resume(store).get("a").count == 0


def test_run_saves_changes_even_when_an_approval_paused_kernel_is_quiescent(new_store):
    class ApprovalWaiter(Agent):
        def step(self, ctx):
            ctx.request_approval("continue")
            ctx.wait()

    store = new_store()
    checkpointer = Checkpointer(store)
    kernel = Kernel(checkpoint=checkpointer)
    kernel.register(ApprovalWaiter("a"))
    kernel.run()
    kernel.bus.post("user", "a", "mail while paused")

    assert kernel.run() == []
    assert kernel.tick == 1
    restored = Kernel.resume(checkpointer, {"ApprovalWaiter": ApprovalWaiter})
    assert [message.payload for message in restored.bus.receive("a")] == [
        "mail while paused"
    ]


def test_resume_carries_on_and_setup_only_runs_once(new_store):
    store = new_store()
    resume(store).run(3)
    kernel = resume(store)
    assert (kernel.tick, kernel.get("a").count) == (3, 3)
    kernel.run(2)
    assert store.ticks()[-1] == 5
    assert resume(store).get("a").count == 5


def test_a_checkpoint_on_demand_keeps_mail_sent_between_ticks(new_store):
    store = new_store()
    kernel = resume(store)
    kernel.run(1)
    kernel.bus.post("user", "a", "hello")
    kernel.checkpoint()
    assert [m.payload for m in resume(store).bus.receive("a")] == ["hello"]
    with pytest.raises(RuntimeError):
        Kernel().checkpoint()


def test_save_uses_the_captured_snapshot_tick(new_store, monkeypatch):
    store = new_store()
    checkpointer = Checkpointer(store)
    kernel = Kernel()
    snapshot = kernel.snapshot

    def advance_then_snapshot():
        kernel.step()
        return snapshot()

    monkeypatch.setattr(kernel, "snapshot", advance_then_snapshot)
    checkpointer.save(kernel)

    assert store.ticks() == (1,)
    assert checkpointer.load().tick == 1


def test_save_checks_order_against_the_captured_snapshot_tick(new_store, monkeypatch):
    store = new_store()
    checkpointer = Checkpointer(store)
    kernel = Kernel()
    older = kernel.snapshot()
    kernel.step()
    checkpointer.save(kernel)
    saved = store.load(1)

    monkeypatch.setattr(kernel, "snapshot", lambda: older)
    with pytest.raises(CheckpointError, match="tick 0 is before the last checkpoint"):
        checkpointer.save(kernel)
    assert store.ticks() == (1,)
    assert store.load(1) == saved


@pytest.mark.parametrize("manual", [False, True])
def test_automatic_checkpoint_waits_for_abandoned_work_then_saves(new_store, manual, caplog):
    release = threading.Event()

    class Stuck(Agent):
        step_timeout = 0.05

        def step(self, ctx):
            release.wait(5)

    store = new_store()
    checkpointer = Checkpointer(store, every=2)
    kernel = Kernel(checkpoint=checkpointer)
    agent = kernel.register(Stuck("a"))
    other = kernel.register(Counter("other"))

    try:
        kernel.step()
        kernel.step()
        assert other.count == 2
        assert store.ticks() == ()
        assert checkpointer.checkpoint_deferred
        kernel.run(0)
        assert store.ticks() == ()
        assert checkpointer.checkpoint_deferred
        warnings = [record for record in caplog.records if record.name == "titoos.checkpoint"]
        assert len(warnings) == 1
        assert "recent changes are not durable" in warnings[0].message

        release.set()
        agent._abandoned.join(5)
        assert not agent._abandoned.is_alive()

        if manual:
            kernel.checkpoint()
        else:
            kernel.step()
        assert checkpointer.load().tick == (2 if manual else 3)
        assert not checkpointer.checkpoint_deferred
    finally:
        release.set()
        if agent._abandoned is not None:
            agent._abandoned.join(5)


def test_save_state_error_is_not_mistaken_for_a_busy_snapshot(new_store):
    class Broken(Agent):
        def step(self, ctx):
            pass

        def save_state(self):
            raise RuntimeError("cannot snapshot while agents are running: a")

    checkpointer = Checkpointer(new_store())
    kernel = Kernel(checkpoint=checkpointer)
    kernel.register(Broken("a"))
    with pytest.raises(CheckpointError, match="cannot snapshot"):
        kernel.run(1)
    assert not checkpointer.checkpoint_deferred


@pytest.mark.parametrize("key", [KEY, {"old": b"o" * 32, "new": KEY}])
def test_signing_is_enforced_and_never_falls_back(new_store, key):
    store = new_store()
    options = {"key": key, **({"key_id": "new"} if isinstance(key, dict) else {})}
    resume(store, **options).run(3)
    assert resume(store, **options).tick == 3
    tampered = store.load(3).replace(b'"count": 3', b'"count": 9')
    store.save(3, tampered)
    with pytest.raises(SnapshotIntegrityError):
        resume(store, **options)
    # An older checkpoint under a newer tick, which its signature allows.
    store.save(3, store.load(2))
    with pytest.raises(SnapshotIntegrityError, match="is of tick 2"):
        resume(store, **options)


def test_a_fresh_kernel_does_not_overwrite_what_is_there(new_store):
    store = new_store()
    resume(store).run(3)
    with pytest.raises(CheckpointError, match="Kernel.resume"):
        Kernel(checkpoint=Checkpointer(store, every=10))
    assert store.ticks() == (1, 2, 3)


def test_a_fresh_kernel_refuses_an_unreadable_store():
    class Broken(CheckpointStore):
        def ticks(self):
            raise OSError("store unavailable")

    with pytest.raises(CheckpointError, match="store unavailable"):
        Kernel(checkpoint=Checkpointer(Broken()))


def test_a_failed_save_is_an_error_and_the_tick_still_counts():
    class Broken(CheckpointStore):
        def ticks(self):
            return ()

        def save(self, tick, data):
            raise OSError("disk full")

    kernel = Kernel(checkpoint=Checkpointer(Broken()))
    kernel.register(Counter("a"))
    with pytest.raises(CheckpointError, match="disk full"):
        kernel.run(3)
    assert (kernel.tick, kernel.get("a").count) == (1, 1)


def test_bad_options():
    store = CheckpointStore()
    for options in ({"every": 0}, {"key": {"a": KEY}}, {"key_id": "a"}):
        with pytest.raises(ValueError):
            Checkpointer(store, **options)


SERVICE = """
import sys, time
from titoos import *

class Flaky(Agent):
    restart_policy = RestartPolicy.ON_FAILURE
    seen = 0
    def step(self, ctx):
        if ctx.tick == 2:
            raise RuntimeError("once")
        self.seen += len(ctx.inbox)
        print("tick", ctx.tick, self.restarts, self.seen, flush=True)
        ctx.send("slow", ctx.tick)
        time.sleep(0.02)
    def save_state(self):
        return {"seen": self.seen}
    def load_state(self, data):
        self.seen = data["seen"]

class Slow(Agent):
    def step(self, ctx):
        ctx.send("flaky", "ack")

def setup(kernel):
    kernel.register(Flaky("flaky"))
    kernel.register(Slow("slow"))

store = (SQLiteCheckpointStore if sys.argv[1] == "sqlite" else FileCheckpointStore)(sys.argv[2])
kernel = Kernel.resume(Checkpointer(store, key=b"k" * 32), {"Flaky": Flaky, "Slow": Slow}, setup=setup)
print("resumed", kernel.tick, kernel.get("flaky").restarts, kernel.get("flaky").seen,
      kernel.bus.pending("flaky"), kernel.bus.pending("slow"), flush=True)
kernel.run(int(sys.argv[3]))
"""


@pytest.mark.parametrize("kind", ["file", "sqlite"])
def test_killing_the_process_loses_nothing_before_the_last_tick(kind, tmp_path):
    script = tmp_path / "service.py"
    script.write_text(textwrap.dedent(SERVICE))
    command = [sys.executable, str(script), kind, str(tmp_path / "store")]
    process = subprocess.Popen([*command, "100000"], stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline() == "resumed 0 0 0 0 0\n"
        for line in process.stdout:
            if line.startswith("tick 8 "):
                break
    finally:
        process.kill()  # SIGKILL on POSIX: no handler, no cleanup
        process.communicate()
    again = subprocess.run([*command, "1"], capture_output=True, text=True, check=True)
    resumed, ran = again.stdout.splitlines()
    tick, restarts, seen, flaky_mail, slow_mail = map(int, resumed.split()[1:])
    assert tick >= 7
    assert restarts == 1
    # Tick 1 sends the first ack, which tick 2 fails on and gives back.
    assert (seen, flaky_mail, slow_mail) == (tick - 1, 1, 1)
    assert ran == f"tick {tick + 1} 1 {seen + 1}"
