import asyncio
import threading

import pytest

from titoos import Agent, AgentState, AsyncBackend, Kernel, RestartPolicy, SerialBackend, ThreadBackend
from titoos.checkpoint import SnapshotBusyError


@pytest.mark.parametrize("backend", [SerialBackend, lambda: ThreadBackend(2), AsyncBackend])
@pytest.mark.parametrize("clear_timeout", [False, True])
def test_restart_hook_waits_for_timed_out_thread(backend, clear_timeout):
    release = threading.Event()
    events = []

    class Worker(Agent):
        restart_policy = RestartPolicy.ON_FAILURE
        step_timeout = 0.03

        def step(self, ctx):
            events.append("step")
            if len(events) == 1:
                release.wait(5)
                events.append("finished")
            else:
                ctx.exit()

        def on_restart(self):
            events.append("hook")

    with Kernel(backend=backend()) as kernel:
        agent = kernel.register(Worker("worker"))
        try:
            assert kernel.step().restarted == ("worker",)
            if clear_timeout:
                agent.step_timeout = None
            assert kernel.step().restarted == ("worker",)
            assert events == ["step"]
            release.set()
            agent._abandoned.join(2)
            assert not agent._abandoned.is_alive()
            with pytest.raises(SnapshotBusyError, match="restart hooks are pending"):
                kernel.snapshot()
            assert kernel.step().ran == ("worker",)
            assert events == ["step", "finished", "hook", "step"]
            assert agent.state is AgentState.DONE
            kernel.snapshot()
        finally:
            release.set()
            if isinstance(agent._abandoned, threading.Thread):
                agent._abandoned.join(2)


def test_deferred_hook_failure_is_supervised_and_retried():
    release = threading.Event()
    events = []

    class Worker(Agent):
        restart_policy = RestartPolicy.ON_FAILURE
        step_timeout = 0.03

        def step(self, ctx):
            events.append("step")
            if len(events) == 1:
                release.wait(5)
            else:
                events.extend(message.payload for message in ctx.inbox)
                ctx.exit()

        def on_restart(self):
            events.append("hook")
            if events.count("hook") == 1:
                raise ValueError("reset failed")

    with Kernel() as kernel:
        agent = kernel.register(Worker("worker"))
        kernel.bus.post("user", "worker", "job")
        try:
            assert kernel.step().restarted == ("worker",)
            release.set()
            agent._abandoned.join(2)
            report = kernel.step()
            assert report.failed == report.restarted == ("worker",)
            assert isinstance(kernel.errors[-1][1], ValueError)
            with pytest.raises(SnapshotBusyError, match="restart hooks are pending"):
                kernel.snapshot()
            assert kernel.step().ran == ("worker",)
            assert events == ["step", "hook", "hook", "step", "job"]
        finally:
            release.set()
            if isinstance(agent._abandoned, threading.Thread):
                agent._abandoned.join(2)


def test_exhausted_restarts_clear_pending_hook():
    release = threading.Event()

    class Worker(Agent):
        restart_policy = RestartPolicy.ON_FAILURE
        max_restarts = 1
        step_timeout = 0.03

        def step(self, ctx):
            release.wait(5)

    with Kernel() as kernel:
        agent = kernel.register(Worker("worker"))
        try:
            assert kernel.step().restarted == ("worker",)
            assert kernel.step().failed == ("worker",)
            assert agent.state is AgentState.FAILED
            release.set()
            agent._abandoned.join(2)
            kernel.snapshot()
        finally:
            release.set()
            if isinstance(agent._abandoned, threading.Thread):
                agent._abandoned.join(2)


def test_ordinary_failure_runs_hook_at_barrier():
    events = []

    class Worker(Agent):
        restart_policy = RestartPolicy.ON_FAILURE

        def step(self, ctx):
            raise ValueError("failed")

        def on_restart(self):
            events.append("hook")

    kernel = Kernel()
    kernel.register(Worker("worker"))
    assert kernel.step().restarted == ("worker",)
    assert events == ["hook"]
    kernel.snapshot()


def test_unregistered_pending_restart_is_retracked_on_registration():
    release = threading.Event()
    events = []

    class Worker(Agent):
        restart_policy = RestartPolicy.ON_FAILURE
        step_timeout = 0.03

        def step(self, ctx):
            events.append("step")
            if len(events) == 1:
                release.wait(5)
            else:
                ctx.exit()

        def on_restart(self):
            events.append("hook")

    with Kernel() as kernel:
        agent = kernel.register(Worker("worker"))
        try:
            assert kernel.step().restarted == ("worker",)
            kernel.unregister("worker")
            release.set()
            agent._abandoned.join(2)
            kernel.snapshot()
            kernel.register(agent)
            with pytest.raises(SnapshotBusyError, match="restart hooks are pending"):
                kernel.snapshot()
            assert kernel.step().ran == ("worker",)
            assert events == ["step", "hook", "step"]
            kernel.snapshot()
        finally:
            release.set()
            if isinstance(agent._abandoned, threading.Thread):
                agent._abandoned.join(2)


def test_restart_hook_waits_for_cancel_resistant_async_step():
    release = threading.Event()
    events = []

    class Worker(Agent):
        restart_policy = RestartPolicy.ON_FAILURE
        step_timeout = 0.03

        async def step(self, ctx):
            events.append("step")
            if len(events) == 1:
                while not release.is_set():
                    try:
                        await asyncio.sleep(0.005)
                    except asyncio.CancelledError:
                        pass
                events.append("finished")
            else:
                ctx.exit()

        def on_restart(self):
            events.append("hook")

    with Kernel(backend=AsyncBackend()) as kernel:
        agent = kernel.register(Worker("worker"))
        try:
            assert kernel.step().restarted == ("worker",)
            assert kernel.step().restarted == ("worker",)
            assert events == ["step"]
            release.set()
            assert kernel.step().ran == ("worker",)
            assert events == ["step", "finished", "hook", "step"]
        finally:
            release.set()
