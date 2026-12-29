"""Durable checkpoints: save the kernel as it runs, resume after a crash.

A :class:`Checkpointer` given to a kernel saves a snapshot to a
:class:`CheckpointStore` at tick boundaries. :meth:`Kernel.resume
<titoos.kernel.Kernel.resume>` starts from the newest one, or from scratch if
there is none, so a service can run the same code every time it starts::

    checkpointer = Checkpointer(SQLiteCheckpointStore("kernel.db"), key=key)
    kernel = Kernel.resume(checkpointer, {"Worker": Worker}, setup=register_agents)
    kernel.run()

:class:`FileCheckpointStore` and :class:`SQLiteCheckpointStore` need nothing
installed. For anything else, such as Postgres or Redis, subclass
:class:`CheckpointStore`.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING

from .audit import _key_bytes
from .persistence import (
    Snapshot,
    SnapshotIntegrityError,
    SnapshotKey,
    _fsync_directory,
    _write_atomically,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .kernel import Kernel


_logger = logging.getLogger(__name__)


class CheckpointError(RuntimeError):
    """A checkpoint could not be saved."""


class SnapshotBusyError(RuntimeError):
    """The kernel cannot snapshot while agent work is still active."""


class CheckpointStore:
    """Where checkpoints are kept. Subclasses implement every method but :meth:`close`.

    A store holds the checkpoints of one kernel, and only one process may
    write to it at a time.
    """

    def save(self, tick: int, data: bytes) -> None:
        """Keep ``data`` as the checkpoint of ``tick``, replacing any there was.

        Must be atomic and durable: after a crash the store holds either the
        whole checkpoint or what it held before.
        """
        raise NotImplementedError

    def load(self, tick: int) -> bytes:
        """The checkpoint of ``tick``; :class:`KeyError` if there is none."""
        raise NotImplementedError

    def ticks(self) -> tuple[int, ...]:
        """The ticks there are checkpoints of, in ascending order."""
        raise NotImplementedError

    def close(self) -> None:
        """Release any resources held."""


def _check_keep(keep: int | None) -> int | None:
    if keep is not None and keep < 1:
        raise ValueError("keep must be at least 1, or None to keep everything")
    return keep


class FileCheckpointStore(CheckpointStore):
    """One JSON file per checkpoint in ``directory``, the newest ``keep`` of them.

    Files are written atomically and readable by their owner only. On POSIX,
    ancestors of the resolved directory are synced at construction; errors
    other than unsupported directory syncing propagate.
    """

    _NAME = re.compile(r"checkpoint-(\d+)\.json")

    def __init__(self, directory: str | os.PathLike[str], *, keep: int | None = 5) -> None:
        self.keep = _check_keep(keep)
        self.directory = os.fspath(directory)
        os.makedirs(self.directory, mode=0o700, exist_ok=True)
        parent = os.path.dirname(os.path.realpath(self.directory))
        while True:
            _fsync_directory(parent)
            ancestor = os.path.dirname(parent)
            if ancestor == parent:
                break
            parent = ancestor

    def _path(self, tick: int) -> str:
        return os.path.join(self.directory, f"checkpoint-{tick:012d}.json")

    def save(self, tick: int, data: bytes) -> None:
        _write_atomically(self._path(tick), data)
        if self.keep is not None:
            for old in self.ticks()[: -self.keep]:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self._path(old))

    def load(self, tick: int) -> bytes:
        try:
            with open(self._path(tick), "rb") as stream:
                return stream.read()
        except FileNotFoundError:
            raise KeyError(f"no checkpoint of tick {tick}") from None

    def ticks(self) -> tuple[int, ...]:
        matches = map(self._NAME.fullmatch, os.listdir(self.directory))
        return tuple(sorted(int(match[1]) for match in matches if match))


class SQLiteCheckpointStore(CheckpointStore):
    """Checkpoints in a table of the SQLite database at ``path``, the newest ``keep``.

    A database it creates is readable by its owner only.
    """

    def __init__(self, path: str | os.PathLike[str], *, keep: int | None = 5) -> None:
        import sqlite3

        self.keep = _check_keep(keep)
        self.path = os.fspath(path)
        if self.path != ":memory:":
            os.close(os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600))
        self._lock = threading.Lock()
        # The kernel may be driven from any thread; the lock serializes them.
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS titoos_checkpoints "
                "(tick INTEGER PRIMARY KEY, data BLOB NOT NULL)"
            )

    def save(self, tick: int, data: bytes) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO titoos_checkpoints (tick, data) VALUES (?, ?)",
                (tick, data),
            )
            if self.keep is not None:
                self._db.execute(
                    "DELETE FROM titoos_checkpoints WHERE tick NOT IN "
                    "(SELECT tick FROM titoos_checkpoints ORDER BY tick DESC LIMIT ?)",
                    (self.keep,),
                )

    def load(self, tick: int) -> bytes:
        with self._lock:
            row = self._db.execute(
                "SELECT data FROM titoos_checkpoints WHERE tick = ?", (tick,)
            ).fetchone()
        if row is None:
            raise KeyError(f"no checkpoint of tick {tick}")
        return bytes(row[0])

    def ticks(self) -> tuple[int, ...]:
        with self._lock:
            rows = self._db.execute(
                "SELECT tick FROM titoos_checkpoints ORDER BY tick"
            ).fetchall()
        return tuple(row[0] for row in rows)

    def close(self) -> None:
        with self._lock:
            self._db.close()


class Checkpointer:
    """Saves a kernel to ``store`` every ``every`` ticks, and when ``run()`` stops.

    ``key`` and ``key_id`` sign checkpoints as for :meth:`Snapshot.to_dict
    <titoos.persistence.Snapshot.to_dict>`, and :meth:`load` then refuses one
    that is unsigned or altered. ``key`` may be a key ring; ``key_id`` picks
    the key that signs.

    A store error raises :class:`CheckpointError` out of the tick, which itself
    is complete: calling ``run()`` again carries on.
    Automatic saves wait until timed-out abandoned work has stopped; a deferred
    save is retried at the next safe automatic checkpoint boundary.
    :attr:`checkpoint_deferred` reports when that retry is still pending.
    The kernel never closes the store; its owner does.
    """

    def __init__(
        self,
        store: CheckpointStore,
        *,
        every: int = 1,
        key: SnapshotKey | None = None,
        key_id: str | None = None,
    ) -> None:
        if every < 1:
            raise ValueError("every must be at least 1")
        self.store = store
        self.every = every
        self._key = key
        self._key_id = key_id
        if isinstance(key, Mapping):
            if key_id is None or key_id not in key:
                raise ValueError("key_id must name the key of the ring to sign with")
            self._signing_key: bytes | str | None = key[key_id]
        else:
            self._signing_key = key
        if self._signing_key is not None:
            _key_bytes(self._signing_key)
        elif key_id is not None:
            raise ValueError("key_id names a signing key, but no key was given")
        self._lock = threading.Lock()
        #: Tick of the last checkpoint this object saved or resumed from.
        self._last: int | None = None
        self._store_checked = False
        self._deferred = False

    def load(self, tick: int | None = None) -> Snapshot | None:
        """The checkpoint of ``tick``, or the newest; ``None`` if the store is empty.

        Never falls back to an older checkpoint when one is damaged or badly
        signed: that would let whoever broke it choose what is restored.
        """
        if tick is None:
            ticks = self.store.ticks()
            if not ticks:
                return None
            tick = ticks[-1]
        snapshot = Snapshot.from_json(self.store.load(tick), key=self._key)
        if snapshot.tick != tick:
            raise SnapshotIntegrityError(
                f"the checkpoint stored for tick {tick} is of tick {snapshot.tick}"
            )
        return snapshot

    @property
    def checkpoint_deferred(self) -> bool:
        """Whether an automatic checkpoint is pending; any successful save clears it."""
        with self._lock:
            return self._deferred

    def save(self, kernel: "Kernel") -> None:
        """Save ``kernel`` now. It must be between ticks."""
        with self._lock:
            tick = kernel.tick
            try:
                snapshot = kernel.snapshot()
                tick = snapshot.tick
                self._check_order(tick)
                text = snapshot.to_json(key=self._signing_key, key_id=self._key_id)
                self.store.save(tick, text.encode("utf-8"))
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(f"could not save a checkpoint of tick {tick}: {exc}") from exc
            self._last = tick
            self._deferred = False

    def _check_order(self, tick: int) -> None:
        # The newest tick is what a restart resumes from, so a kernel started
        # from scratch must not add to, or prune, what an earlier one left.
        if not self._store_checked:
            newest = max(self.store.ticks(), default=None)
            if newest is not None and (self._last is None or newest > self._last):
                raise CheckpointError(
                    f"the store already holds a checkpoint of tick {newest}, which this "
                    "kernel did not resume from; use Kernel.resume(), or an empty store"
                )
            self._store_checked = True
        if self._last is not None and tick < self._last:
            raise CheckpointError(
                f"tick {tick} is before the last checkpoint, of tick {self._last}; "
                "give each kernel its own Checkpointer and store"
            )

    def _resumed_from(self, tick: int) -> None:
        with self._lock:
            self._last = tick
            self._store_checked = False

    def _check_fresh(self) -> None:
        with self._lock:
            try:
                newest = max(self.store.ticks(), default=None)
            except Exception as exc:
                raise CheckpointError(f"could not check the checkpoint store: {exc}") from exc
            if newest is not None:
                raise CheckpointError(
                    f"the store already holds a checkpoint of tick {newest}, which this "
                    "kernel did not resume from; use Kernel.resume(), or an empty store"
                )

    def _after_tick(self, kernel: "Kernel") -> None:
        self._automatic_save(kernel, kernel.tick % self.every == 0)

    def _after_run(self, kernel: "Kernel") -> None:
        self._automatic_save(kernel, True)

    def _automatic_save(self, kernel: "Kernel", due: bool) -> None:
        with self._lock:
            deferred = self._deferred
        if not due and not deferred:
            return
        try:
            self.save(kernel)
        except CheckpointError as exc:
            if not isinstance(exc.__cause__, SnapshotBusyError):
                raise
            with self._lock:
                was_deferred = self._deferred
                self._deferred = True
            if not was_deferred:
                _logger.warning(
                    "Automatic checkpoint deferred: agent work or a restart reset is pending; "
                    "recent changes are not durable"
                )
            return
