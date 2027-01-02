import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from titoos import Agent, AgentState, AsyncBackend, Kernel, StepTimeout


def test_step_timeouts_do_not_depend_on_the_default_executor():
    release = threading.Event()
    # Unblocks a regressed kernel so that the test fails instead of hanging.
    watchdog = threading.Timer(10, release.set)

    class Hog(Agent):
        step_timeout = 0.05

        async def step(self, ctx):
            asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
            await asyncio.to_thread(release.wait)

    class Quick(Agent):
        step_timeout = 1
        ran = False

        def step(self, ctx):
            self.ran = True
            ctx.exit()

    class Stuck(Agent):
        step_timeout = 0.05

        def step(self, ctx):
            release.wait()

    with Kernel(backend=AsyncBackend()) as kernel:
        watchdog.start()
        try:
            kernel.register(Hog("hog"))
            kernel.step()
            quick = kernel.register(Quick("quick"))
            stuck = kernel.register(Stuck("stuck"))
            kernel.step()
            assert quick.ran
            # A later tick joins the abandoned thread, also without the executor.
            stuck.state = AgentState.READY
            kernel.step()
            assert not release.is_set()
            assert [name for name, error in kernel.errors if isinstance(error, StepTimeout)] == [
                "hog",
                "stuck",
                "stuck",
            ]
        finally:
            watchdog.cancel()
            release.set()
