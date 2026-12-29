import threading

import pytest

from titoos import Agent, AsyncBackend, FunctionAgent, Kernel, SerialBackend, StepTimeout
from titoos.agent import Context


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), threading.TIMEOUT_MAX * 2])
def test_invalid_timeout_is_rejected_at_registration(timeout):
    agent = FunctionAgent("a", lambda ctx: None)
    agent.step_timeout = timeout
    with pytest.raises(ValueError, match="step_timeout"):
        Kernel().register(agent)


@pytest.mark.parametrize("backend", [SerialBackend, AsyncBackend])
@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), threading.TIMEOUT_MAX * 2])
def test_invalid_timeout_assigned_after_registration_does_not_start_step(backend, timeout):
    ran = []
    with Kernel(backend=backend()) as kernel:
        agent = kernel.spawn("a", lambda ctx: ran.append(True))
        agent.step_timeout = timeout
        report = kernel.step()
        assert report.failed == ("a",)
        assert isinstance(kernel.errors[-1][1], ValueError)
        assert ran == []
        assert agent._abandoned is None


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), threading.TIMEOUT_MAX * 2])
def test_invalid_timeout_does_not_start_async_step(timeout):
    ran = []

    class AsyncAgent(Agent):
        async def step(self, ctx):
            ran.append(True)

    with Kernel(backend=AsyncBackend()) as kernel:
        agent = kernel.register(AsyncAgent("a"))
        agent.step_timeout = timeout
        assert kernel.step().failed == ("a",)
        assert isinstance(kernel.errors[-1][1], ValueError)
        assert ran == []


def test_interrupted_wait_revokes_context_and_tracks_worker(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    stopped = threading.Event()
    errors = []

    def step(ctx):
        started.set()
        release.wait()
        try:
            ctx.exit()
        except StepTimeout as exc:
            errors.append(exc)
        finally:
            stopped.set()

    kernel = Kernel()
    agent = FunctionAgent("a", step)
    kernel.register(agent)
    ctx = Context(kernel, agent, 1)
    original_wait = threading.Event.wait

    def interrupt_wait(event, timeout=None):
        if threading.current_thread() is threading.main_thread() and timeout is not None:
            assert original_wait(started, 2)
            raise KeyboardInterrupt
        return original_wait(event, timeout)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(threading.Event, "wait", interrupt_wait)
            with pytest.raises(KeyboardInterrupt):
                kernel._step_limited(agent, ctx, 10)
        kernel.unregister("a")
        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running"):
            kernel.snapshot()
    finally:
        release.set()
        assert stopped.wait(2)
        agent._abandoned.join(2)
    assert len(errors) == 1
    kernel.snapshot()
