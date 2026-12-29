import asyncio
import threading

import pytest

from titoos import (
    Agent,
    AgentState,
    AsyncBackend,
    Checkpointer,
    FileCheckpointStore,
    Kernel,
    SerialBackend,
    StepTimeout,
    StopReason,
    ThreadBackend,
)


class AsyncCounter(Agent):
    def __init__(self, name, limit, delay=0.0):
        super().__init__(name)
        self.limit = limit
        self.delay = delay
        self.count = 0

    async def step(self, ctx):
        await asyncio.sleep(self.delay)
        self.count += 1
        if self.count >= self.limit:
            ctx.exit()


class SyncCounter(Agent):
    def __init__(self, name, limit):
        super().__init__(name)
        self.limit = limit
        self.count = 0

    def step(self, ctx):
        self.count += 1
        if self.count >= self.limit:
            ctx.exit()


def test_async_agents_run_on_async_backend():
    kernel = Kernel(backend=AsyncBackend())
    agent = kernel.register(AsyncCounter("a", 3))

    with kernel:
        kernel.run(max_ticks=10)

    assert agent.count == 3
    assert kernel.stop_reason is StopReason.FINISHED


def test_async_backend_also_runs_sync_agents():
    kernel = Kernel(backend=AsyncBackend())
    sync = kernel.register(SyncCounter("sync", 2))
    coro = kernel.register(AsyncCounter("async", 2))

    with kernel:
        kernel.run(max_ticks=10)

    assert sync.count == 2 and coro.count == 2


@pytest.mark.parametrize("backend", [SerialBackend, lambda: ThreadBackend(4)])
def test_sync_backends_reject_async_agents(backend):
    kernel = Kernel(backend=backend())
    kernel.register(AsyncCounter("a", 1))
    kernel.register(SyncCounter("b", 1))

    with pytest.raises(TypeError, match="async step"):
        kernel.step()


def test_async_agents_of_a_tick_overlap():
    kernel = Kernel(backend=AsyncBackend())
    order = []

    class Recorder(Agent):
        def __init__(self, name, delay):
            super().__init__(name)
            self.delay = delay

        async def step(self, ctx):
            await asyncio.sleep(self.delay)
            order.append(self.name)
            ctx.exit()

    kernel.register(Recorder("slow", 0.05))
    kernel.register(Recorder("fast", 0.0))

    with kernel:
        (report,) = kernel.run(max_ticks=3)

    # They genuinely overlapped: the later-registered agent finished first...
    assert order == ["fast", "slow"]
    # ...but the report still follows registration order.
    assert report.ran == ("slow", "fast")


def test_async_backend_messaging_matches_serial():
    def build(backend):
        kernel = Kernel(backend=backend)
        seen = []

        class Pinger(Agent):
            async def step(self, ctx):
                if ctx.tick == 1:
                    ctx.send("ponger", "ping")
                    return
                if ctx.inbox:
                    seen.extend(m.payload for m in ctx.inbox)
                    ctx.exit()
                else:
                    ctx.wait()

        class Ponger(Agent):
            async def step(self, ctx):
                for message in ctx.inbox:
                    ctx.send(message.sender, "pong")
                    ctx.exit()
                    return
                ctx.wait()

        kernel.register(Pinger("pinger"))
        kernel.register(Ponger("ponger"))
        with kernel:
            reports = kernel.run(max_ticks=10)
        return seen, kernel.tick, [(r.ran, r.waiting) for r in reports]

    # Two independent AsyncBackend runs must agree with each other.
    assert build(AsyncBackend()) == build(AsyncBackend())
    seen, _, _ = build(AsyncBackend())
    assert seen == ["pong"]


def test_async_mail_arrives_in_registration_order_despite_completion_order():
    kernel = Kernel(backend=AsyncBackend())
    seen = []

    class Sender(Agent):
        def __init__(self, name, delay):
            super().__init__(name)
            self.delay = delay

        async def step(self, ctx):
            await asyncio.sleep(self.delay)
            ctx.send("sink", self.name)
            ctx.exit()

    class Sink(Agent):
        async def step(self, ctx):
            if not ctx.inbox:
                ctx.wait()
                return
            seen.extend(m.payload for m in ctx.inbox)
            ctx.exit()

    kernel.register(Sender("slow", 0.05))
    kernel.register(Sender("fast", 0.0))
    kernel.register(Sink("sink"))

    with kernel:
        kernel.run(max_ticks=5)

    assert seen == ["slow", "fast"]


def test_async_failure_is_isolated():
    kernel = Kernel(backend=AsyncBackend())

    class Boom(Agent):
        async def step(self, ctx):
            raise RuntimeError("boom")

    kernel.register(Boom("boom"))
    survivor = kernel.register(AsyncCounter("survivor", 2))

    with kernel:
        reports = kernel.run(max_ticks=5)

    assert kernel.get("boom").state is AgentState.FAILED
    assert survivor.count == 2
    assert [name for name, _ in kernel.errors] == ["boom"]
    assert reports[0].failed == ("boom",)


def test_async_waiting_agents_are_skipped():
    kernel = Kernel(backend=AsyncBackend())

    class Waiter(Agent):
        def __init__(self, name):
            super().__init__(name)
            self.steps = 0

        async def step(self, ctx):
            self.steps += 1
            ctx.wait()

    waiter = kernel.register(Waiter("waiter"))

    with kernel:
        kernel.run(max_ticks=50)

    assert waiter.steps == 1
    assert kernel.stop_reason is StopReason.QUIESCENT


def test_backend_results_are_identical_across_backends():
    def build(backend):
        kernel = Kernel(backend=backend)
        for i in range(5):
            kernel.register(SyncCounter(f"a{i}", i + 1))
        with kernel:
            reports = kernel.run(max_ticks=20)
        return (
            kernel.tick,
            kernel.stop_reason,
            [(r.ran, r.failed, r.waiting) for r in reports],
            [kernel.get(f"a{i}").count for i in range(5)],
        )

    serial = build(SerialBackend())
    assert build(ThreadBackend(4)) == serial
    assert build(AsyncBackend()) == serial


def test_async_backend_refuses_reentrant_use():
    kernel = Kernel(backend=AsyncBackend())
    kernel.register(AsyncCounter("a", 1))

    async def main():
        kernel.step()

    with pytest.raises(RuntimeError, match="running event loop"):
        asyncio.run(main())

    kernel.shutdown()


@pytest.mark.parametrize("unregister", [False, True])
def test_cancelled_async_scheduler_tracks_and_revokes_surviving_step(unregister):
    backend = AsyncBackend()
    kernel = Kernel(backend=backend)
    started = asyncio.Event()
    release = asyncio.Event()

    class CancellationResistant(Agent):
        step_timeout = 10

        async def step(self, ctx):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await release.wait()
                ctx.spawn(SyncCounter("late", 1))

    agent = kernel.register(CancellationResistant("worker"))

    async def cancel_scheduler():
        scheduler = asyncio.create_task(kernel._run_agent_async(agent, 1, []))
        await started.wait()
        scheduler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await scheduler

        abandoned = agent._abandoned
        assert isinstance(abandoned, asyncio.Task)
        assert agent.state is AgentState.READY
        if unregister:
            kernel.unregister("worker")
        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running"):
            kernel.snapshot()

        release.set()
        with pytest.raises(StepTimeout):
            await abandoned
        with pytest.raises(KeyError):
            kernel.get("late")

    try:
        backend._get_loop().run_until_complete(cancel_scheduler())
        kernel.snapshot()
    finally:
        release.set()
        kernel.shutdown()


@pytest.mark.parametrize(
    ("quiescent", "stop_reason"),
    [(False, StopReason.FINISHED), (True, StopReason.QUIESCENT)],
)
def test_repeated_run_progresses_abandoned_tasks_before_terminal_checkpoint(
    tmp_path, quiescent, stop_reason
):
    backend = AsyncBackend()
    store = FileCheckpointStore(tmp_path / "checkpoints")
    checkpointer = Checkpointer(store)
    kernel = Kernel(backend=backend, checkpoint=checkpointer)
    cleanup_started = asyncio.Event()
    cleanup_finished = asyncio.Event()
    release = asyncio.Event()

    class CancellationResistant(Agent):
        step_timeout = 0.01

        async def step(self, ctx):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cleanup_started.set()
                await release.wait()
                cleanup_finished.set()

    class Waiter(Agent):
        async def step(self, ctx):
            ctx.wait()

    kernel.register(CancellationResistant("worker"))
    if quiescent:
        kernel.register(Waiter("waiter"))

    try:
        reports = kernel.run(max_ticks=5)

        assert len(reports) == 1
        assert kernel.stop_reason is stop_reason
        assert kernel.tick == 1
        assert cleanup_started.is_set()
        assert not cleanup_finished.is_set()
        assert checkpointer.checkpoint_deferred
        assert store.ticks() == ()

        # A zero-tick run still progresses the loop at this terminal
        # boundary, but does not schedule another tick.
        progressed = asyncio.Event()
        backend._get_loop().call_later(0.01, progressed.set)
        assert kernel.run(max_ticks=0) == []
        assert kernel.stop_reason is stop_reason
        assert kernel.tick == 1
        assert progressed.is_set()
        assert not cleanup_finished.is_set()

        backend._get_loop().call_soon_threadsafe(release.set)
        assert kernel.run(max_ticks=5) == []
        assert kernel.stop_reason is stop_reason
        assert kernel.tick == 1
        assert cleanup_finished.is_set()
        assert not checkpointer.checkpoint_deferred
        assert store.ticks() == (1,)
    finally:
        backend._get_loop().call_soon_threadsafe(release.set)
        kernel.shutdown()
        store.close()


@pytest.mark.parametrize("delay_start", [False, True])
@pytest.mark.parametrize("replace", [False, True])
def test_cancelled_scheduler_tracks_timed_sync_step(monkeypatch, delay_start, replace):
    gate = threading.Event()
    started = threading.Event()
    release = threading.Event()
    errors = []
    calls = []
    original_start = threading.Thread.start

    def start(thread):
        if delay_start and thread.name == "titoos-step-worker":
            target = thread._target

            def delayed():
                gate.wait(5)
                target()

            thread._target = delayed
        original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)

    def step(ctx):
        calls.append(ctx.tick)
        if ctx.tick != 1:
            ctx.exit()
            return
        started.set()
        release.wait(5)
        try:
            ctx.spawn(SyncCounter("late", 1))
        except StepTimeout as exc:
            errors.append(exc)

    async def exercise():
        kernel = Kernel(backend=AsyncBackend())
        agent = kernel.spawn("worker", step)
        agent.step_timeout = 10
        scheduler = asyncio.create_task(kernel._run_agent_async(agent, 1, []))
        try:
            if delay_start:
                # The thread has started, but its target cannot invoke the step yet.
                await asyncio.sleep(0)
            else:
                while not started.is_set():
                    await asyncio.sleep(0.001)
            scheduler.cancel()
            with pytest.raises(asyncio.CancelledError):
                await scheduler

            worker = agent._abandoned
            assert isinstance(worker, threading.Thread)
            assert worker.is_alive()
            assert agent.state is AgentState.READY
            if replace:
                kernel.unregister("worker")
                replacement = kernel.spawn("worker", lambda ctx: ctx.exit())
                assert await kernel._run_agent_async(replacement, 2, [])
            else:
                agent.step_timeout = 0.02
                assert not await kernel._run_agent_async(agent, 2, [])
                assert isinstance(kernel.errors[-1][1], StepTimeout)
                assert calls == ([] if delay_start else [1])
                agent.state = AgentState.READY

            with pytest.raises(RuntimeError, match="cannot snapshot while agents are running: worker"):
                kernel.snapshot()
            gate.set()
            release.set()
            await asyncio.to_thread(worker.join, 2)
            assert not worker.is_alive()
            assert len(errors) == (0 if delay_start else 1)
            with pytest.raises(KeyError):
                kernel.get("late")
            kernel.snapshot()
            if not replace:
                assert await kernel._run_agent_async(agent, 3, [])
                assert calls == ([3] if delay_start else [1, 3])
        finally:
            gate.set()
            release.set()
            worker = agent._abandoned
            if isinstance(worker, threading.Thread):
                await asyncio.to_thread(worker.join, 2)
            kernel.shutdown()

    asyncio.run(asyncio.wait_for(exercise(), 5))


def test_empty_async_tick_progresses_abandoned_task_cleanup():
    cleaned = asyncio.Event()

    class TimedOutCleanup(Agent):
        step_timeout = 0.01

        async def step(self, ctx):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                await asyncio.sleep(0.01)
                cleaned.set()

    with Kernel(backend=AsyncBackend()) as kernel:
        agent = kernel.register(TimedOutCleanup("worker"))
        assert kernel.step().failed == ("worker",)
        abandoned = agent._abandoned
        assert isinstance(abandoned, asyncio.Task)
        assert not cleaned.is_set()
        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running"):
            kernel.snapshot()

        assert kernel.step().ran == ()
        assert cleaned.is_set()
        assert abandoned.done()
        kernel.snapshot()


def test_max_workers_still_selects_a_backend():
    assert isinstance(Kernel().backend, SerialBackend)
    assert isinstance(Kernel(max_workers=4).backend, ThreadBackend)
    with pytest.raises(ValueError):
        Kernel(max_workers=0)


def test_async_callables_work_through_spawn():
    """kernel.spawn(name, async_fn) must be awaited, not silently dropped."""
    kernel = Kernel(backend=AsyncBackend())
    seen = []

    async def worker(ctx):
        await asyncio.sleep(0)
        seen.append(ctx.tick)
        ctx.exit()

    kernel.spawn("worker", worker)
    with kernel:
        kernel.run(max_ticks=5)

    assert seen == [1]
    assert kernel.get("worker").state is AgentState.DONE


@pytest.mark.parametrize("backend", [SerialBackend, lambda: ThreadBackend(4)])
def test_sync_backends_reject_async_callables_too(backend):
    kernel = Kernel(backend=backend())

    async def worker(ctx):
        ctx.exit()

    kernel.spawn("worker", worker)

    with pytest.raises(TypeError, match="async step"):
        kernel.step()
