"""Directory sync failures must not silently discard older checkpoints."""

import errno
import os
import stat
from unittest.mock import MagicMock, Mock, call

import pytest

from titoos import CheckpointError, Checkpointer, FileCheckpointStore, Kernel
from titoos import checkpoint
from titoos import persistence


@pytest.fixture
def file_store(monkeypatch):
    store = FileCheckpointStore.__new__(FileCheckpointStore)
    store.directory = os.path.abspath("checkpoints")
    store.keep = 1
    store.ticks = Mock(return_value=(1, 2))
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.fileno.return_value = 10
    monkeypatch.setattr(persistence.tempfile, "mkstemp", Mock(return_value=(10, "temporary")))
    monkeypatch.setattr(persistence.os, "fdopen", Mock(return_value=stream))
    monkeypatch.setattr(persistence.os, "open", Mock(return_value=20))
    monkeypatch.setattr(persistence.os, "fsync", Mock())
    monkeypatch.setattr(persistence.os, "close", Mock())
    monkeypatch.setattr(persistence.os, "replace", Mock())
    monkeypatch.setattr(persistence.os, "unlink", Mock())
    return store


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
@pytest.mark.parametrize("stage", ["open", "fsync"])
@pytest.mark.parametrize("error", [errno.EIO, errno.ENOSPC, errno.EACCES])
def test_directory_sync_errors_propagate_before_pruning(file_store, stage, error):
    failure = OSError(error, "directory sync failed")
    if stage == "open":
        persistence.os.open.side_effect = failure
    else:
        persistence.os.fsync.side_effect = [None, failure]

    with pytest.raises(OSError) as exc:
        file_store.save(2, b"new")

    assert exc.value is failure
    persistence.os.replace.assert_called_once()
    persistence.os.unlink.assert_not_called()
    if stage == "fsync":
        persistence.os.close.assert_called_once_with(20)
    else:
        persistence.os.close.assert_not_called()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
def test_real_checkpoint_is_not_pruned_when_directory_fsync_fails(tmp_path, monkeypatch):
    store = FileCheckpointStore(tmp_path, keep=1)
    store.save(1, b"old")
    fsync = os.fsync

    def fail_directory_sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "directory sync failed")
        fsync(fd)

    monkeypatch.setattr(persistence.os, "fsync", fail_directory_sync)
    with pytest.raises(OSError) as exc:
        store.save(2, b"new")

    assert exc.value.errno == errno.EIO
    assert store.ticks() == (1, 2)
    assert store.load(1) == b"old"
    assert store.load(2) == b"new"


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
@pytest.mark.parametrize("stage", ["open", "fsync"])
@pytest.mark.parametrize(
    "error",
    sorted(
        {
            getattr(errno, name)
            for name in ("EINVAL", "ENOSYS", "ENOTSUP", "EOPNOTSUPP")
            if hasattr(errno, name)
        }
    ),
)
def test_unsupported_directory_sync_allows_pruning(file_store, stage, error):
    failure = OSError(error, "directory sync unsupported")
    if stage == "open":
        persistence.os.open.side_effect = failure
    else:
        persistence.os.fsync.side_effect = [None, failure]

    file_store.save(2, b"new")

    persistence.os.fsync.assert_has_calls([call(10)])
    persistence.os.unlink.assert_called_once_with(file_store._path(1))
    if stage == "fsync":
        persistence.os.close.assert_called_once_with(20)


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
def test_directory_sync_succeeds_before_pruning(file_store):
    file_store.save(2, b"new")

    assert persistence.os.fsync.call_args_list == [call(10), call(20)]
    persistence.os.close.assert_called_once_with(20)
    persistence.os.unlink.assert_called_once_with(file_store._path(1))


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
@pytest.mark.parametrize("unsupported_sync", [False, True])
def test_directory_close_failure_is_not_treated_as_unsupported(file_store, unsupported_sync):
    failure = OSError(errno.EINVAL, "close failed")
    if unsupported_sync:
        persistence.os.fsync.side_effect = [None, OSError(errno.EINVAL, "unsupported")]
    persistence.os.close.side_effect = failure

    with pytest.raises(OSError) as exc:
        file_store.save(2, b"new")

    assert exc.value is failure
    persistence.os.unlink.assert_not_called()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
def test_checkpointer_reports_directory_sync_error(file_store):
    file_store.ticks.return_value = (1,)
    failure = OSError(errno.EIO, "directory sync failed")
    persistence.os.fsync.side_effect = [None, failure]
    checkpointer = Checkpointer(file_store)
    checkpointer._resumed_from(1)
    kernel = Kernel()
    kernel.step()
    kernel.step()

    with pytest.raises(CheckpointError) as exc:
        checkpointer.save(kernel)

    assert exc.value.__cause__ is failure
    assert checkpointer._last == 1
    persistence.os.unlink.assert_not_called()


def test_non_posix_skips_directory_sync(file_store, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(persistence.os, "name", "nt")
        file_store.save(2, b"new")

    persistence.os.open.assert_not_called()
    persistence.os.fsync.assert_called_once_with(10)
    persistence.os.unlink.assert_called_once_with(file_store._path(1))


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
def test_new_checkpoint_directory_syncs_all_ancestors(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(checkpoint, "_fsync_directory", synced.append)
    directory = tmp_path / "one" / "two" / "checkpoints"

    FileCheckpointStore(directory)

    expected = []
    parent = directory.resolve().parent
    while True:
        expected.append(str(parent))
        ancestor = parent.parent
        if ancestor == parent:
            break
        parent = ancestor
    assert synced == expected


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory syncing")
def test_parent_sync_failure_is_retried_for_existing_nested_directories(tmp_path, monkeypatch):
    directory = tmp_path / "one" / "two" / "checkpoints"
    first_attempt = []

    def fail_first_sync(path):
        first_attempt.append(path)
        raise OSError(errno.EIO, "parent directory sync failed")

    monkeypatch.setattr(checkpoint, "_fsync_directory", fail_first_sync)
    with pytest.raises(OSError) as exc:
        FileCheckpointStore(directory)
    assert exc.value.errno == errno.EIO
    assert directory.is_dir()

    retried = []
    monkeypatch.setattr(checkpoint, "_fsync_directory", retried.append)
    FileCheckpointStore(directory)

    expected = []
    parent = directory.resolve().parent
    while True:
        expected.append(str(parent))
        ancestor = parent.parent
        if ancestor == parent:
            break
        parent = ancestor
    assert first_attempt == [expected[0]]
    assert retried == expected


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink semantics")
def test_parent_sync_resolves_symlink_before_dot_dot(tmp_path, monkeypatch):
    (tmp_path / "real" / "target").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "real" / "target")
    synced = []
    monkeypatch.setattr(checkpoint, "_fsync_directory", synced.append)

    store = FileCheckpointStore(f"{tmp_path}/link/../new")
    store.save(1, b"data")

    assert synced[0] == str(tmp_path / "real")
    assert (tmp_path / "real" / "new" / "checkpoint-000000000001.json").read_bytes() == b"data"
    assert not (tmp_path / "new").exists()
