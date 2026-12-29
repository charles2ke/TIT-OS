"""Human-in-the-loop approvals."""

from __future__ import annotations

import threading

import pytest

from titoos import (
    Agent,
    AgentState,
    AsyncBackend,
    AuditLog,
    FunctionAgent,
    Kernel,
    Metrics,
    RestartPolicy,
    SerialBackend,
    Snapshot,
    SnapshotIntegrityError,
    StopReason,
    ThreadBackend,
)
from titoos.approvals import _make_request

BACKENDS = [SerialBackend, lambda: ThreadBackend(4), AsyncBackend]


class Deployer(Agent):
    """Deploys what it is told to, if somebody approves."""

    def __init__(self, name):
        super().__init__(name)
        self.log = []

    def step(self, ctx):
        if not ctx.inbox:
            return ctx.wait()
        jobs = [m.payload for m in ctx.inbox]
        ctx.send("other", "asked")
        decision = ctx.request_approval("deploy", "Deploy?", {"jobs": jobs})
        self.log.append((jobs, decision.granted, decision.approver, decision.reason))
        ctx.wait()

    def save_state(self):
        return {"log": self.log}

    def load_state(self, data):
        self.log = [tuple(entry) for entry in data["log"]]


def setup(kernel, other=lambda ctx: None):
    agent = kernel.register(Deployer("deployer"))
    kernel.spawn("other", other)
    kernel.bus.post("user", "deployer", "v2")
    return agent


def test_identical_replayed_requests_get_fresh_ids():
    first = _make_request("a", "go", "", None, 1)
    replay = _make_request("a", "go", "", None, 1)

    assert first.id != replay.id


@pytest.mark.parametrize("granted", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_only_the_asking_agent_pauses_and_gets_the_decision(backend, granted):
    seen = []
    with Kernel(backend=backend()) as kernel:
        agent = setup(kernel, lambda ctx: seen.append([m.payload for m in ctx.inbox]))
        report = kernel.step()
        assert (report.ran, report.paused) == (("deployer", "other"), ("deployer",))
        (request,) = kernel.approvals
        assert (request.agent, request.key, request.summary) == ("deployer", "deploy", "Deploy?")
        assert request.details == {"jobs": ["v2"]}
        # Mail does not wake it, and arrives only after the approved step.
        kernel.bus.post("user", "deployer", "v3")
        report = kernel.step()
        assert (report.ran, report.waiting) == (("other",), ("deployer",))
        decide = kernel.approve if granted else kernel.deny
        assert decide(request.id, approver="alice", reason="ok").granted is granted
        assert kernel.approvals == ()
        assert agent.log == []
        kernel.step()
        assert agent.log == [(["v2"], granted, "alice", "ok")]
        kernel.step()
        (request,) = kernel.approvals
        assert request.details == {"jobs": ["v3"]}
        # What the paused attempts sent was discarded: one "asked" per decision.
        kernel.step()
        assert sum(seen, []) == ["asked"]


def test_the_kernel_goes_quiescent_with_mail_pending_and_a_second_decision_is_refused():
    kernel = Kernel()
    agent = kernel.register(Deployer("deployer"))
    kernel.bus.post("user", "deployer", "v2")
    kernel.run()
    kernel.bus.post("user", "deployer", "v3")
    assert kernel.run() == []
    assert kernel.stop_reason is StopReason.QUIESCENT
    assert agent.state is AgentState.WAITING
    (request,) = kernel.approvals
    kernel.approve(request.id)
    with pytest.raises(KeyError):
        kernel.deny(request.id)
    with pytest.raises(ValueError):
        kernel.approve(request.id, approver="")


@pytest.mark.parametrize("decide_first", [True, False])
def test_an_approval_survives_a_signed_snapshot(decide_first):
    kernel = Kernel()
    setup(kernel, lambda ctx: ctx.wait())
    kernel.run()
    kernel.bus.post("user", "deployer", "v3")
    (request,) = kernel.approvals
    if decide_first:
        kernel.approve(request.id, approver="alice")
    data = kernel.snapshot().to_dict(key=b"k" * 32)
    forged = {**data, "approvals": [{**data["approvals"][0], "status": "granted"}]}
    if not decide_first:
        with pytest.raises(SnapshotIntegrityError):
            Snapshot.from_dict(forged, key=b"k" * 32)
    factories = {
        "Deployer": Deployer,
        "FunctionAgent": lambda name: FunctionAgent(name, lambda ctx: ctx.wait()),
    }
    restored = Kernel.restore(Snapshot.from_dict(data, key=b"k" * 32), factories)
    if not decide_first:
        assert restored.approvals == (request,)
        restored.step()
        assert restored.get("deployer").log == []
        restored.approve(request.id, approver="alice")
    restored.step()
    assert restored.get("deployer").log == [(["v2"], True, "alice", None)]


def test_replaying_a_pre_request_snapshot_rejects_delayed_ids_and_restores_current_ids():
    baseline = Kernel()
    baseline.spawn("a", lambda ctx: ctx.wait())
    pre_request = baseline.snapshot()

    def restore_with(details):
        return Kernel.restore(
            pre_request,
            {
                "FunctionAgent": lambda name: FunctionAgent(
                    name, lambda ctx: ctx.request_approval("deploy", details=details)
                )
            },
        )

    original = restore_with({"revision": "old"})
    original.step()
    old_id = original.approvals[0].id

    replay = restore_with({"revision": "new"})
    replay.step()
    current_id = replay.approvals[0].id

    assert current_id != old_id
    with pytest.raises(KeyError):
        replay.approve(old_id)
    assert replay.approve(current_id).granted

    pending_snapshot = original.snapshot()
    restored_pending = Kernel.restore(
        pending_snapshot,
        {
            "FunctionAgent": lambda name: FunctionAgent(
                name, lambda ctx: ctx.request_approval("deploy", details={"revision": "old"})
            )
        },
    )
    assert restored_pending.approvals[0].id == old_id
    assert restored_pending.approve(old_id).granted


def test_a_decision_survives_a_restart_but_not_the_step_it_was_for():
    attempts = []

    def step(ctx):
        approval = ctx.request_approval("go")
        attempts.append(approval.id)
        if len(attempts) == 1:
            raise RuntimeError("flaky")

    kernel = Kernel()
    kernel.spawn("a", step).restart_policy = RestartPolicy.ON_FAILURE
    kernel.step()
    original_id = kernel.approvals[0].id
    kernel.approve(original_id)
    assert kernel.step().restarted == ("a",)
    kernel.step()
    assert attempts == [original_id, original_id]
    kernel.step()
    assert len(kernel.approvals) == 1
    assert kernel.approvals[0].id != original_id


@pytest.mark.parametrize(
    ("before", "after"),
    [(True, 1), (False, 0), (1, True), (0, False)],
)
def test_boolean_and_numeric_details_require_separate_approvals(before, after):
    details = {"nested": [{"value": before}]}
    executed = []

    def step(ctx):
        approval = ctx.request_approval("deploy", details=details)
        if approval:
            executed.append(True)
        ctx.exit()

    with Kernel() as kernel:
        kernel.spawn("a", step)
        kernel.step()
        kernel.approve(kernel.approvals[0].id)
        details["nested"][0]["value"] = after
        report = kernel.step()
        assert report.paused == ("a",)
        assert executed == []
        assert type(kernel.approvals[0].details["nested"][0]["value"]) is type(after)
        kernel.approve(kernel.approvals[0].id)
        kernel.step()
        assert executed == [True]


def test_json_number_and_key_order_remain_equivalent():
    details = {"number": 1, "other": ["x"]}
    executed = []

    def step(ctx):
        if ctx.request_approval("go", details=details):
            executed.append(True)
        ctx.exit()

    with Kernel() as kernel:
        kernel.spawn("a", step)
        kernel.step()
        kernel.approve(kernel.approvals[0].id)
        details.clear()
        details.update({"other": ["x"], "number": 1.0})
        kernel.step()
        assert kernel.approvals == ()
        assert executed == [True]


def test_several_gates_in_one_step_and_a_changed_request_is_asked_again():
    target = ["staging"]
    done = []

    def step(ctx):
        try:
            ok = ctx.request_approval("build") and ctx.request_approval("ship", target[0])
        except Exception:  # must not swallow the pause
            pytest.fail("the pause was caught")
        done.append(bool(ok))
        ctx.exit()

    kernel = Kernel()
    kernel.spawn("a", step)
    kernel.step()
    kernel.approve(kernel.approvals[0].id)
    kernel.step()
    kernel.approve(kernel.approvals[0].id)
    target[0] = "production"
    kernel.step()
    assert [(a.key, a.summary) for a in kernel.approvals] == [("ship", "production")]
    assert done == []
    kernel.approve(kernel.approvals[0].id)
    kernel.step()
    assert done == [True]
    assert kernel.snapshot().approvals == ()


def test_colons_in_agent_names_and_keys_cannot_collide_in_approval_ids():
    kernel = Kernel()
    kernel.spawn("a:b", lambda ctx: ctx.request_approval("c"))
    kernel.spawn("a", lambda ctx: ctx.request_approval("b:c"))

    kernel.step()
    first, second = kernel.approvals
    assert first.id != second.id

    kernel.approve(second.id, approver="alice")
    assert [(approval.agent, approval.status) for approval in kernel.approvals] == [
        ("a:b", "pending")
    ]


def test_the_paused_step_gets_its_inbox_back_even_if_it_emptied_the_list():
    def step(ctx):
        jobs = [ctx.inbox.pop().payload for _ in range(len(ctx.inbox))]
        ctx.request_approval("go")
        seen.append(jobs)
        ctx.wait()

    seen = []
    kernel = Kernel()
    kernel.spawn("a", step)
    kernel.bus.post("user", "a", 1)
    kernel.step()
    kernel.approve(kernel.approvals[0].id)
    kernel.step()
    assert seen == [[1]]


def test_a_step_with_a_time_limit_can_ask():
    kernel = Kernel()
    setup(kernel).step_timeout = 5
    kernel.step()
    kernel.approve(kernel.approvals[0].id)
    kernel.step()
    assert len(kernel.get("deployer").log) == 1


def test_a_coroutine_can_ask():
    class Asks(Agent):
        async def step(self, ctx):
            granted.append(bool(ctx.request_approval("go")))
            ctx.exit()

    granted = []
    for timeout in (None, 5):
        with Kernel(backend=AsyncBackend()) as kernel:
            kernel.register(Asks("a")).step_timeout = timeout
            kernel.step()
            kernel.deny(kernel.approvals[0].id)
            kernel.step()
    assert granted == [False, False]


def test_unregistering_withdraws_the_request():
    kernel = Kernel()
    setup(kernel)
    kernel.step()
    kernel.unregister("deployer")
    assert kernel.approvals == ()
    assert kernel.snapshot().approvals == ()


def test_approval_is_not_transferred_when_name_is_reused_before_barrier():
    replacement_ran = []
    replacement_mail = []

    class Replacement(Agent):
        def step(self, ctx):
            replacement_ran.append(self.name)
            replacement_mail.extend(message.payload for message in ctx.inbox)
            ctx.exit()

    class Original(Agent):
        def step(self, ctx):
            ctx.kernel.unregister(self.name)
            ctx.kernel.register(Replacement(self.name))
            ctx.request_approval("go")

    kernel = Kernel()
    kernel.register(Original("worker"))
    kernel.bus.post("user", "worker", "old mail")

    report = kernel.step()

    assert kernel.approvals == ()
    assert report.paused == ()
    assert kernel.step().ran == ("worker",)
    assert replacement_ran == ["worker"]
    assert replacement_mail == []


def test_the_audit_trail_has_decision_and_approver_but_not_what_was_said():
    audit, metrics = AuditLog(), Metrics()
    kernel = Kernel(audit=audit, metrics=metrics)
    setup(kernel)
    kernel.step()
    assert "titoos_approvals_pending 1" in metrics.render()
    assert 'titoos_agent_steps_total{outcome="paused"} 1' in metrics.render()
    approval_id = kernel.approvals[0].id
    kernel.deny(kernel.approvals[0].id, approver="alice", reason="secret")
    asked, decided = [e for e in audit.recent() if e.action.startswith("approval.")]
    assert (asked.action, asked.actor, asked.target) == (
        "approval.requested", "deployer", "deploy"
    )
    assert (decided.action, decided.actor, decided.target, decided.outcome) == (
        "approval.decided", "alice", "deployer", "denied"
    )
    assert decided.details["approval"] == approval_id
    trail = str([e.to_dict() for e in audit.recent()])
    assert "secret" not in trail and "Deploy?" not in trail and "v2" not in trail


def test_request_is_not_decidable_until_its_audit_event_is_recorded():
    recording = threading.Event()
    release = threading.Event()

    class SlowAudit(AuditLog):
        def record(self, action, **kwargs):
            if action == "approval.requested":
                recording.set()
                assert release.wait(5)
            return super().record(action, **kwargs)

    audit = SlowAudit()
    kernel = Kernel(audit=audit)
    kernel.spawn("a", lambda ctx: ctx.request_approval("go"))
    worker = threading.Thread(target=kernel.step)
    worker.start()
    try:
        assert recording.wait(5)
        assert kernel.approvals == ()
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    kernel.approve(kernel.approvals[0].id)
    assert [event.action for event in audit.recent() if event.action.startswith("approval.")] == [
        "approval.requested", "approval.decided"
    ]


def test_misuse_is_an_error():
    contexts = []
    kernel = Kernel()
    kernel.spawn("a", contexts.append)
    kernel.step()
    with pytest.raises(RuntimeError, match="during a step"):
        contexts[0].request_approval("go")
    kernel.spawn("b", lambda ctx: ctx.request_approval("go", details={"x": object()}))
    kernel.step()
    assert isinstance(kernel.errors[-1][1], TypeError)
