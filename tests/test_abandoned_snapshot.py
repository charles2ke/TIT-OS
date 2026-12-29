import asyncio
import threading

import pytest

from titoos import Agent, AsyncBackend, Kernel, RestartPolicy


def _replace_agent(kernel):
    replacement = kernel.spawn("worker", lambda ctx: ctx.exit())
    assert kernel.step().ran == ("worker",)
    return replacement


def test_snapshot_tracks_timed_out_thread_after_unregister_and_name_reuse():
    release = threading.Event()

    class Stuck(Agent):
        step_timeout = 0.05

        def step(self, ctx):
            release.wait(5)

    kernel = Kernel()
    original = kernel.register(Stuck("worker"))
    try:
        assert kernel.step().failed == ("worker",)
        abandoned = original._abandoned
        kernel.unregister("worker")
        _replace_agent(kernel)

        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running: worker"):
            kernel.snapshot()

        release.set()
        abandoned.join(5)
        assert not abandoned.is_alive()
        kernel.snapshot()
    finally:
        release.set()
        if isinstance(original._abandoned, threading.Thread):
            original._abandoned.join(5)
        kernel.shutdown()


def test_snapshot_tracks_timed_out_task_after_unregister_and_name_reuse():
    release = threading.Event()

    class Stuck(Agent):
        step_timeout = 0.05

        async def step(self, ctx):
            while not release.is_set():
                try:
                    await asyncio.sleep(0.01)
                except asyncio.CancelledError:
                    continue

    backend = AsyncBackend()
    kernel = Kernel(backend=backend)
    original = kernel.register(Stuck("worker"))
    try:
        assert kernel.step().failed == ("worker",)
        abandoned = original._abandoned
        kernel.unregister("worker")
        _replace_agent(kernel)

        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running: worker"):
            kernel.snapshot()

        release.set()
        backend._get_loop().run_until_complete(abandoned)
        kernel.snapshot()
    finally:
        release.set()
        kernel.shutdown()


def test_snapshot_tracks_active_abandoned_work_on_transferred_agent():
    release = threading.Event()

    class Stuck(Agent):
        step_timeout = 0.05

        def step(self, ctx):
            release.wait(5)

    source = Kernel()
    agent = source.register(Stuck("worker"))
    target = Kernel()
    try:
        assert source.step().failed == ("worker",)
        abandoned = agent._abandoned
        source.unregister("worker")
        target.register(agent)

        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running: worker"):
            target.snapshot()

        release.set()
        abandoned.join(5)
        target.snapshot()
    finally:
        release.set()
        if isinstance(agent._abandoned, threading.Thread):
            agent._abandoned.join(5)
        source.shutdown()
        target.shutdown()


def test_completed_abandoned_workers_are_pruned_on_the_next_tick():
    release = threading.Event()

    class Stuck(Agent):
        step_timeout = 0.05

        def step(self, ctx):
            release.wait(5)

    kernel = Kernel()
    agent = kernel.register(Stuck("worker"))
    try:
        assert kernel.step().failed == ("worker",)
        abandoned = agent._abandoned
        release.set()
        abandoned.join(5)
        assert id(abandoned) in kernel._abandoned_work

        kernel.spawn("next", lambda ctx: ctx.exit())
        assert kernel.step().ran == ("next",)
        assert id(abandoned) not in kernel._abandoned_work
    finally:
        release.set()
        if isinstance(agent._abandoned, threading.Thread):
            agent._abandoned.join(5)
        kernel.shutdown()


def test_tracking_new_abandoned_work_prunes_workers_that_finished_mid_tick():
    old_release = threading.Event()
    new_release = threading.Event()
    old_worker = None

    class First(Agent):
        step_timeout = 0.05

        def step(self, ctx):
            old_release.wait(5)

    class Second(Agent):
        step_timeout = 1.5

        def step(self, ctx):
            old_release.set()
            assert old_worker is not None
            old_worker.join(1)
            assert not old_worker.is_alive()
            new_release.wait(5)

    kernel = Kernel()
    first = kernel.register(First("first"))
    second = None
    try:
        assert kernel.step().failed == ("first",)
        old_worker = first._abandoned
        second = kernel.register(Second("second"))
        assert kernel.step().failed == ("second",)
        new_worker = second._abandoned
        assert not old_worker.is_alive()
        assert id(old_worker) not in kernel._abandoned_work
        assert id(new_worker) in kernel._abandoned_work
    finally:
        old_release.set()
        new_release.set()
        for agent in (first, second):
            if agent is not None and isinstance(agent._abandoned, threading.Thread):
                agent._abandoned.join(5)
        kernel.shutdown()


def test_snapshot_tracks_deferred_restart_hook_after_abandoned_work_finishes():
    release = threading.Event()
    resets = []

    class Restarting(Agent):
        step_timeout = 0.05
        restart_policy = RestartPolicy.ON_FAILURE

        def on_restart(self):
            resets.append(True)

        def step(self, ctx):
            if ctx.tick == 1:
                release.wait(5)
            else:
                ctx.exit()

    kernel = Kernel()
    agent = kernel.register(Restarting("worker"))
    try:
        assert kernel.step().restarted == ("worker",)
        abandoned = agent._abandoned
        release.set()
        abandoned.join(5)
        assert not abandoned.is_alive()

        with pytest.raises(RuntimeError, match="restart hooks are pending: worker"):
            kernel.snapshot()

        assert kernel.step().ran == ("worker",)
        assert resets == [True]
        kernel.snapshot()
    finally:
        release.set()
        if isinstance(agent._abandoned, threading.Thread):
            agent._abandoned.join(5)
        kernel.shutdown()
