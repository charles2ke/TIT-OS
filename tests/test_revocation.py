import threading

from titoos import Agent
from titoos.agent import Context, StepTimeout, _StepGuard
from titoos.bus import MessageBus, _Outbox


class PausingStageBus(MessageBus):
    def __init__(self):
        super().__init__()
        self.stage_waiting = threading.Event()
        self.direct_waiting = threading.Event()
        self.allow_direct = threading.Event()

    def _stage_mailbox(self, to):
        self.stage_waiting.set()
        return super()._stage_mailbox(to)

    def _send_guarded(self, message, guard):
        self.direct_waiting.set()
        self.allow_direct.wait(timeout=2)
        return super()._send_guarded(message, guard)


def context_for(bus, *, outbox_open=True):
    class Kernel:
        pass

    kernel = Kernel()
    kernel.bus = bus
    context = Context(kernel=kernel, agent=Agent("sender"), tick=1)
    context._guard = _StepGuard("step timed out")
    context._outbox = _Outbox()
    if not outbox_open:
        context._outbox.close()
    return context


def test_send_does_not_stage_after_revocation_while_waiting_for_bus_lock():
    bus = PausingStageBus()
    bus.register("sink")
    context = context_for(bus)
    errors = []

    def send():
        try:
            context.send("sink", "late")
        except BaseException as exc:
            errors.append(exc)

    bus._lock.acquire()
    thread = threading.Thread(target=send)
    thread.start()
    try:
        assert bus.stage_waiting.wait(timeout=2)
        assert context._guard.revoke()
    finally:
        bus._lock.release()
    thread.join(timeout=2)

    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], StepTimeout)
    assert context._outbox.close() == []
    assert bus.receive("sink") == []


def test_send_fallback_does_not_deliver_after_revocation_while_waiting_for_bus_lock():
    bus = PausingStageBus()
    bus.register("sink")
    context = context_for(bus, outbox_open=False)
    errors = []

    def send():
        try:
            context.send("sink", "late")
        except BaseException as exc:
            errors.append(exc)

    bus._lock.acquire()
    thread = threading.Thread(target=send)
    thread.start()
    try:
        assert bus.stage_waiting.wait(timeout=2)
        bus._lock.release()
        assert bus.direct_waiting.wait(timeout=2)
        bus._lock.acquire()
        assert context._guard.revoke()
        bus.allow_direct.set()
    finally:
        bus._lock.release()
    thread.join(timeout=2)

    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], StepTimeout)
    assert bus.receive("sink") == []
