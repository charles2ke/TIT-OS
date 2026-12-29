import asyncio
import inspect
import threading

import pytest

from titoos import AgentState, AsyncBackend, Kernel, StepTimeout


def test_cancelled_sync_step_disposes_late_coroutine():
    release = threading.Event()
    started = threading.Event()
    returned = []

    def step(ctx):
        started.set()
        release.wait(5)

        async def late():
            ctx.exit()

        result = late()
        returned.append(result)
        return result

    async def exercise():
        kernel = Kernel(backend=AsyncBackend())
        agent = kernel.spawn("worker", step)
        agent.step_timeout = 10
        scheduler = asyncio.create_task(kernel._run_agent_async(agent, 1, []))
        try:
            while not started.is_set():
                await asyncio.sleep(0.001)
            scheduler.cancel()
            with pytest.raises(asyncio.CancelledError):
                await scheduler
            worker = agent._abandoned
            release.set()
            await asyncio.to_thread(worker.join, 2)
            assert not worker.is_alive()
            assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED
            kernel.snapshot()
        finally:
            release.set()
            kernel.shutdown()

    asyncio.run(asyncio.wait_for(exercise(), 5))


def test_cancelled_sync_step_hands_off_task_without_running_loop():
    backend = AsyncBackend()
    kernel = Kernel(backend=backend)
    loop = backend._get_loop()
    worker_started = threading.Event()
    worker_release = threading.Event()
    task_started = asyncio.Event()
    task_release = asyncio.Event()
    task_cancelled = asyncio.Event()
    saved = {}

    async def returned_task():
        task_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            task_cancelled.set()
            await task_release.wait()
        saved["ctx"].exit()

    def step(ctx):
        saved["ctx"] = ctx
        worker_started.set()
        worker_release.wait(5)
        return saved["task"]

    agent = kernel.spawn("worker", step)
    agent.step_timeout = 10

    async def cancel_scheduler():
        saved["task"] = asyncio.create_task(returned_task())
        await task_started.wait()
        scheduler = asyncio.create_task(kernel._run_agent_async(agent, 1, []))
        while not worker_started.is_set():
            await asyncio.sleep(0.001)
        scheduler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await scheduler

    try:
        loop.run_until_complete(asyncio.wait_for(cancel_scheduler(), 5))
        worker = agent._abandoned
        worker_release.set()
        worker.join(2)
        assert not worker.is_alive()
        assert agent._abandoned is saved["task"]
        assert agent.state is AgentState.READY
        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running: worker"):
            kernel.snapshot()

        async def finish_task():
            await asyncio.wait_for(task_cancelled.wait(), 2)
            task_release.set()
            with pytest.raises(StepTimeout):
                await saved["task"]

        loop.run_until_complete(finish_task())
        kernel.snapshot()
    finally:
        worker_release.set()
        task_release.set()
        kernel.shutdown()
