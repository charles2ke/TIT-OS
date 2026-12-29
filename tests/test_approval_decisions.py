import threading

import pytest

from titoos import AgentState, AuditLog, AuditSink, Kernel


def test_decision_is_not_published_until_its_audit_event_is_recorded():
    recording = threading.Event()
    release = threading.Event()

    class SlowAudit(AuditLog):
        def record(self, action, **kwargs):
            if action == "approval.decided":
                recording.set()
                assert release.wait(5)
            return super().record(action, **kwargs)

    audit = SlowAudit()
    kernel = Kernel(audit=audit)
    agent = kernel.spawn("a", lambda ctx: ctx.request_approval("go"))
    kernel.step()
    (request,) = kernel.approvals

    decision_thread = threading.Thread(target=lambda: kernel.approve(request.id))
    decision_thread.start()
    competing_result = []

    def deny_competing_decision():
        try:
            competing_result.append(kernel.deny(request.id))
        except KeyError as error:
            competing_result.append(error)

    competing_thread = threading.Thread(target=deny_competing_decision)
    competing_started = False
    try:
        assert recording.wait(5)
        competing_thread.start()
        competing_started = True
        assert agent.state is AgentState.WAITING
        assert not any(event.action == "approval.decided" for event in audit.recent())
    finally:
        release.set()
        decision_thread.join(5)
        if competing_started:
            competing_thread.join(5)

    assert not decision_thread.is_alive()
    assert not competing_thread.is_alive()
    assert not kernel.approvals
    assert agent.state is AgentState.READY
    assert len(competing_result) == 1 and isinstance(competing_result[0], KeyError)
    assert [event.action for event in audit.recent() if event.action == "approval.decided"] == [
        "approval.decided"
    ]


def test_record_error_leaves_decision_pending():
    class FailingAudit(AuditLog):
        def record(self, action, **kwargs):
            if action == "approval.decided":
                raise RuntimeError("record failed")
            return super().record(action, **kwargs)

    kernel = Kernel(audit=FailingAudit())
    agent = kernel.spawn("a", lambda ctx: ctx.request_approval("go"))
    kernel.step()
    (request,) = kernel.approvals

    with pytest.raises(RuntimeError, match="record failed"):
        kernel.approve(request.id)

    assert kernel.approvals == (request,)
    assert agent.state is AgentState.WAITING

    kernel.audit = None
    assert kernel.approve(request.id).granted


def test_audit_sink_can_read_approvals_while_decision_waits_for_audit():
    sink_entered = threading.Event()
    decision_recording = threading.Event()
    sink_read = threading.Event()
    release = threading.Event()
    seen = []

    class ReadingSink(AuditSink):
        def write(self, event):
            if event.action == "probe":
                sink_entered.set()
                if decision_recording.wait(5):
                    seen.append(kernel.approvals)
                    sink_read.set()
                    release.wait(5)

    class SignallingAudit(AuditLog):
        def record(self, action, **kwargs):
            if action == "approval.decided":
                decision_recording.set()
            return super().record(action, **kwargs)

    audit = SignallingAudit(ReadingSink())
    kernel = Kernel(audit=audit)
    agent = kernel.spawn("a", lambda ctx: ctx.request_approval("go"))
    kernel.step()
    (request,) = kernel.approvals

    audit_thread = threading.Thread(target=lambda: audit.record("probe", actor="test"), daemon=True)
    decision_thread = threading.Thread(target=lambda: kernel.approve(request.id), daemon=True)
    audit_thread.start()
    decision_started = False
    try:
        assert sink_entered.wait(5)
        decision_thread.start()
        decision_started = True
        assert sink_read.wait(5)
        assert seen == [(request,)]
        assert kernel.approvals == (request,)
        assert agent.state is AgentState.WAITING
    finally:
        release.set()
        audit_thread.join(5)
        if decision_started:
            decision_thread.join(5)

    assert not audit_thread.is_alive()
    assert not decision_thread.is_alive()
    assert not kernel.approvals


def test_unregistered_approval_is_not_published_after_audit():
    recording = threading.Event()
    release = threading.Event()
    errors = []

    class SlowAudit(AuditLog):
        def record(self, action, **kwargs):
            if action == "approval.decided":
                recording.set()
                assert release.wait(5)
            return super().record(action, **kwargs)

    kernel = Kernel(audit=SlowAudit())
    agent = kernel.spawn("a", lambda ctx: ctx.request_approval("go"))
    kernel.step()
    (request,) = kernel.approvals

    def decide():
        try:
            kernel.approve(request.id)
        except KeyError as error:
            errors.append(error)

    decision_thread = threading.Thread(target=decide)
    decision_thread.start()
    try:
        assert recording.wait(5)
        kernel.unregister("a")
        replacement = kernel.spawn("a", lambda ctx: ctx.wait())
    finally:
        release.set()
        decision_thread.join(5)

    assert not decision_thread.is_alive()
    assert len(errors) == 1
    assert not kernel.approvals
    assert agent.state is AgentState.WAITING
    assert replacement.state is AgentState.READY
