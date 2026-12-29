import threading

import pytest

from titoos import Agent, Kernel
from titoos.agent import Context, StepTimeout, _StepGuard
from titoos.bus import MessageBus


def context_for(kernel):
    parent = Agent("parent")
    parent.lineage = ("ancestor",)
    context = Context(kernel, parent, 1)
    context._guard = _StepGuard("step timed out")
    return context


def start_spawn(context, child):
    errors = []

    def spawn():
        try:
            context.spawn(child)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=spawn)
    thread.start()
    return thread, errors


def finish(thread):
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_spawn_revoked_while_waiting_for_kernel_lock():
    class ObservedKernel(Kernel):
        def _spawn(self, spawner, agent, guard=None):
            waiting.set()
            return super()._spawn(spawner, agent, guard)

    waiting = threading.Event()
    kernel = ObservedKernel()
    context = context_for(kernel)
    child = Agent("child")
    child.lineage = ("previous",)
    with kernel._lock:
        thread, errors = start_spawn(context, child)
        assert waiting.wait(timeout=2)
        assert context._guard.revoke()
    finish(thread)
    assert len(errors) == 1 and isinstance(errors[0], StepTimeout)
    assert kernel.agents == ()
    assert child.lineage == ("previous",)
    assert child.parent is None


def test_spawn_revoked_in_register_override_before_base_registration():
    entered = threading.Event()
    release = threading.Event()
    observed = []

    class PausingKernel(Kernel):
        def register(self, agent, parent=None):
            observed.append((agent.lineage, parent))
            entered.set()
            assert release.wait(timeout=2)
            return super().register(agent, parent)

    kernel = PausingKernel()
    context = context_for(kernel)
    child = Agent("child")
    child.lineage = ("previous",)
    thread, errors = start_spawn(context, child)
    try:
        assert entered.wait(timeout=2)
        assert context._guard.revoke()
    finally:
        release.set()
        finish(thread)
    assert len(errors) == 1 and isinstance(errors[0], StepTimeout)
    assert observed == [(("parent", "ancestor"), "parent")]
    assert kernel.agents == ()
    assert child.lineage == ("previous",)
    assert child.parent is None


def test_registration_committed_before_revocation_keeps_lineage():
    entered = threading.Event()
    release = threading.Event()

    class PausingBus(MessageBus):
        def register(self, name):
            entered.set()
            assert release.wait(timeout=2)
            super().register(name)

    kernel = Kernel()
    kernel.bus = PausingBus()
    context = context_for(kernel)
    child = Agent("child")
    thread, errors = start_spawn(context, child)
    try:
        assert entered.wait(timeout=2)
        assert context._guard.revoke()
    finally:
        release.set()
        finish(thread)
    assert errors == []
    assert kernel.get("child") is child
    assert child.parent == "parent"
    assert child.lineage == ("parent", "ancestor")
    assert kernel.bus.receive("child") == []


def test_guard_does_not_apply_to_other_registrations_in_override():
    class RegisteringKernel(Kernel):
        def register(self, agent, parent=None):
            if parent:
                context._guard.revoke()
                super().register(Agent("other"))
            return super().register(agent, parent)

    kernel = RegisteringKernel()
    context = context_for(kernel)
    child = Agent("child")
    with pytest.raises(StepTimeout):
        context.spawn(child)
    assert [agent.name for agent in kernel.agents] == ["other"]
    assert child.lineage == ()
