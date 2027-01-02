"""Resource limits, dead letters and same-tick spawn addressing."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time

import pytest

from titoos import (
    CHILD_FAILED,
    Agent,
    AgentState,
    AsyncBackend,
    AuditLog,
    FunctionAgent,
    Kernel,
    MailboxFull,
    MailboxOverflow,
    Metrics,
    RestartPolicy,
    SerialBackend,
    StepTimeout,
    ThreadBackend,
)

BACKENDS = [SerialBackend, lambda: ThreadBackend(4), AsyncBackend]


def reasons(kernel):
    return [(d.message.payload, d.recipient, d.reason) for d in kernel.dead_letters]


# --- same-tick spawn addressing --------------------------------------------


@pytest.mark.parametrize("sender_first", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_mail_reaches_an_agent_spawned_in_the_same_tick(backend, sender_first):
    seen = []

    def child(ctx):
        seen.extend(m.payload for m in ctx.inbox)
        ctx.exit()

    def spawner(ctx):
        time.sleep(0.02 if sender_first else 0)
        ctx.spawn(FunctionAgent("child", child))
        ctx.exit()

    def sender(ctx):
        time.sleep(0 if sender_first else 0.02)
        ctx.send("child", "hello")
        ctx.exit()

    with Kernel(backend=backend()) as kernel:
        agents = [("sender", sender), ("spawner", spawner)]
        for name, fn in agents if sender_first else reversed(agents):
            kernel.spawn(name, fn)
        kernel.run()
        assert seen == ["hello"]
        assert not kernel.errors


def test_an_unknown_recipient_fails_the_sender_through_its_restart_policy():
    kernel = Kernel()
    parent = kernel.spawn("parent", lambda ctx: ctx.wait())
    agent = FunctionAgent("lost", lambda ctx: ctx.send("nobody", "x"))
    agent.restart_policy = RestartPolicy.ON_FAILURE
    agent.max_restarts = 1
    kernel.register(agent, parent="parent")
    first = kernel.step()
    assert (first.failed, first.restarted) == (("lost",), ("lost",))
    assert kernel.step().restarted == ()
    assert agent.state is AgentState.FAILED
    assert parent.is_alive
    assert [m.payload for m in kernel.bus.receive("parent")] == [CHILD_FAILED]
    assert reasons(kernel) == [("x", "nobody", "unknown_recipient")] * 2


@pytest.mark.parametrize("restart", [True, False])
def test_delivery_failure_preserves_the_original_inbox(restart):
    seen = []

    def step(ctx):
        seen.append([message.payload for message in ctx.inbox])
        ctx.inbox.clear()
        ctx.send("missing", "reply")

    kernel = Kernel()
    agent = kernel.spawn("worker", step)
    if restart:
        agent.restart_policy = RestartPolicy.ON_FAILURE
        agent.max_restarts = 1
    kernel.bus.post("user", "worker", "job")
    report = kernel.step()
    assert report.failed == ("worker",)
    if restart:
        assert [message.payload for message in kernel.bus.receive("worker")] == ["job"]
    else:
        assert ("job", "worker", "recipient_failed") in reasons(kernel)
    assert seen == [["job"]]


def test_mail_for_finished_and_failed_agents_becomes_dead_letters_but_broadcasts_do_not():
    kernel = Kernel()

    def quit(ctx):
        ctx.exit()

    def crash(ctx):
        raise RuntimeError("no")

    def talk(ctx):
        ctx.broadcast("news")
        ctx.send("quits", "a")
        ctx.exit()

    kernel.spawn("quits", quit)
    crashes = kernel.spawn("crashes", crash)
    crashes.state = AgentState.WAITING
    kernel.spawn("talks", talk)
    kernel.step()
    assert reasons(kernel) == [("a", "quits", "recipient_finished")]
    kernel.step()
    assert reasons(kernel)[1:] == [("news", "crashes", "recipient_failed")]


def test_unregistering_an_agent_turns_its_mail_into_dead_letters():
    kernel = Kernel()
    kernel.spawn("a", lambda ctx: None)
    kernel.bus.post("user", "a", 1)
    kernel.unregister("a")
    assert reasons(kernel) == [(1, "a", "recipient_gone")]


def test_dead_letters_are_audited_and_counted_without_payload():
    audit, metrics = AuditLog(), Metrics()
    kernel = Kernel(audit=audit, metrics=metrics)
    kernel.spawn("a", lambda ctx: ctx.send("nobody", "secret"))
    kernel.step()
    (event,) = [e for e in audit.recent() if e.action == "message.dead_lettered"]
    assert (event.actor, event.target) == ("a", "nobody")
    assert event.details == {"tick": 1, "reason": "unknown_recipient"}
    assert "secret" not in str([e.to_dict() for e in audit.recent()])
    assert 'titoos_dead_letters_total{reason="unknown_recipient"} 1' in metrics.render()


# --- mailbox bounds --------------------------------------------------------


@pytest.mark.parametrize("limit", ["max_mailbox", "step_timeout"])
def test_a_limit_must_be_positive(limit):
    agent = FunctionAgent("a", lambda ctx: None)
    setattr(agent, limit, 0)
    with pytest.raises(ValueError, match=limit):
        Kernel().register(agent)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("overflow", MailboxOverflow)
def test_overflow_fails_the_sender_or_only_drops_the_message(backend, overflow):
    with Kernel(backend=backend()) as kernel:
        box = kernel.spawn("box", lambda ctx: None)
        box.state = AgentState.DONE  # never drains its mailbox
        box.max_mailbox = 2
        box.mailbox_overflow = overflow
        for name in "ab":
            kernel.spawn(name, lambda ctx: [ctx.send("box", ctx.agent.name + n) for n in "12"])
        # "a" fills the mailbox, so "b" is over the limit, with any backend.
        kernel.register(FunctionAgent("late", lambda ctx: None))
        report = kernel.step()
        assert [m.payload for m in kernel.bus.receive("box")] == ["a1", "a2"]
        assert reasons(kernel) == [("b1", "box", "mailbox_full"), ("b2", "box", "mailbox_full")]
        fails = overflow is MailboxOverflow.FAIL_SENDER
        assert report.failed == (("b",) if fails else ())
        assert [type(e) for _, e in kernel.errors] == ([MailboxFull] if fails else [])


def test_a_full_mailbox_refuses_outside_mail_and_delivers_no_part_of_a_broadcast():
    kernel = Kernel()
    kernel.spawn("open", lambda ctx: None)
    kernel.spawn("full", lambda ctx: None).max_mailbox = 1
    kernel.bus.post("user", "full", 1)
    with pytest.raises(MailboxFull):
        kernel.bus.post("user", "full", 2)
    with pytest.raises(MailboxFull):
        kernel.bus.broadcast("user", 3)
    assert kernel.bus.pending("open") == 0


def test_requeued_mail_and_child_failed_ignore_the_limit():
    def parent(ctx):
        if ctx.tick == 1:
            ctx.agent.restart_policy = RestartPolicy.ON_FAILURE
            raise RuntimeError("again")
        seen.extend(m.payload for m in ctx.inbox)
        ctx.exit()

    def child(ctx):
        raise RuntimeError("for good")

    seen = []
    kernel = Kernel()
    kernel.spawn("parent", parent).max_mailbox = 1
    kernel.register(FunctionAgent("child", child), parent="parent")
    kernel.bus.post("user", "parent", "job")
    kernel.run()
    assert seen == ["job", CHILD_FAILED]


# --- step timeouts ---------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_hung_step_fails_and_does_not_hold_up_the_tick(backend):
    release = threading.Event()
    late = []

    def hang(ctx):
        ctx.send("other", "before")
        release.wait(10)
        for use in (
            lambda: ctx.send("other", "late"),
            ctx.exit,
            ctx.wait,
            lambda: ctx.spawn(FunctionAgent("late", lambda c: None)),
            lambda: ctx.call("clock", "now"),
            lambda: ctx.request_approval("x"),
        ):
            try:
                use()
            except StepTimeout:
                late.append(True)

    seen = []
    with Kernel(backend=backend()) as kernel:
        agent = kernel.spawn("hang", hang)
        agent.step_timeout = 0.1
        kernel.spawn("other", lambda ctx: seen.extend(m.payload for m in ctx.inbox))
        started = time.monotonic()
        report = kernel.step()
        assert time.monotonic() - started < 5
        assert (report.ran, report.failed) == (("other",), ("hang",))
        assert isinstance(kernel.errors[0][1], StepTimeout)
        release.set()
        agent._abandoned.join(5)
        kernel.step()
        assert late == [True] * 6
        assert agent.state is AgentState.FAILED
        assert seen == ["before"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_restarted_agent_never_overlaps_its_abandoned_step(backend):
    running = []
    overlaps = []
    release = threading.Event()

    def step(ctx):
        overlaps.append(len(running))
        running.append(1)
        if ctx.tick == 1:
            release.wait(10)
        running.pop()
        if ctx.tick > 1:
            ctx.exit()

    with Kernel(backend=backend()) as kernel:
        agent = kernel.spawn("a", step)
        agent.step_timeout = 0.1
        agent.restart_policy = RestartPolicy.ON_FAILURE
        assert kernel.step().restarted == ("a",)
        assert kernel.step().restarted == ("a",)  # still busy: it did not run
        assert overlaps == [0]
        release.set()
        kernel.run(5)
        assert overlaps == [0, 0]
        assert agent.state is AgentState.DONE


@pytest.mark.parametrize("backend", BACKENDS)
def test_clearing_timeout_does_not_overlap_an_abandoned_thread(backend):
    release = threading.Event()
    second_done = threading.Event()
    calls = []
    reports = []

    def step(ctx):
        calls.append(ctx.tick)
        if ctx.tick == 1:
            release.wait(5)
        else:
            ctx.exit()

    kernel = Kernel(backend=backend())
    agent = kernel.spawn("a", step)
    agent.step_timeout = 0.05
    agent.restart_policy = RestartPolicy.ON_FAILURE
    worker = None
    try:
        assert kernel.step().restarted == ("a",)
        abandoned = agent._abandoned
        agent.step_timeout = None

        def tick():
            try:
                reports.append(kernel.step())
            finally:
                second_done.set()

        worker = threading.Thread(target=tick)
        worker.start()
        assert second_done.wait(1), "retry blocked on abandoned work"
        worker.join()
        assert reports[0].failed == reports[0].restarted == ("a",)
        assert isinstance(kernel.errors[-1][1], StepTimeout)
        assert calls == [1]
        release.set()
        abandoned.join(5)
        assert not abandoned.is_alive()
        assert kernel.step().ran == ("a",)
        assert calls == [1, 3]
        assert agent.state is AgentState.DONE
    finally:
        release.set()
        if worker is not None:
            worker.join(5)
        if isinstance(agent._abandoned, threading.Thread):
            agent._abandoned.join(5)
        kernel.shutdown()


def test_clearing_timeout_does_not_overlap_an_abandoned_task():
    release = threading.Event()
    second_done = threading.Event()
    calls = []
    reports = []

    class Stubborn(Agent):
        async def step(self, ctx):
            calls.append(ctx.tick)
            if ctx.tick == 1:
                while not release.is_set():
                    try:
                        await asyncio.sleep(0.01)
                    except asyncio.CancelledError:
                        pass
            else:
                ctx.exit()

    backend = AsyncBackend()
    kernel = Kernel(backend=backend)
    agent = kernel.register(Stubborn("a"))
    agent.step_timeout = 0.05
    agent.restart_policy = RestartPolicy.ON_FAILURE
    worker = None
    try:
        assert kernel.step().restarted == ("a",)
        abandoned = agent._abandoned
        agent.step_timeout = None

        def tick():
            try:
                reports.append(kernel.step())
            finally:
                second_done.set()

        worker = threading.Thread(target=tick)
        worker.start()
        assert second_done.wait(1), "retry blocked on abandoned work"
        worker.join()
        assert reports[0].failed == reports[0].restarted == ("a",)
        assert isinstance(kernel.errors[-1][1], StepTimeout)
        assert calls == [1]
        release.set()
        backend._get_loop().run_until_complete(abandoned)
        assert kernel.step().ran == ("a",)
        assert calls == [1, 3]
        assert agent.state is AgentState.DONE
    finally:
        release.set()
        if worker is not None:
            worker.join(5)
        kernel.shutdown()


def test_restarted_step_gets_a_fresh_timeout_budget_after_waiting_for_abandoned_thread():
    release = threading.Event()
    calls = []

    def step(ctx):
        calls.append(ctx.tick)
        if ctx.tick == 1:
            release.wait(5)
            return
        time.sleep(0.25)
        ctx.exit()

    with Kernel() as kernel:
        agent = kernel.spawn("a", step)
        agent.step_timeout = 0.4
        agent.restart_policy = RestartPolicy.ON_FAILURE
        assert kernel.step().restarted == ("a",)
        release_timer = threading.Timer(0.25, release.set)
        release_timer.start()
        try:
            assert kernel.step().failed == ()
            assert calls == [1, 2]
            assert agent.state is AgentState.DONE
        finally:
            release.set()
            release_timer.join(1)
            if isinstance(agent._abandoned, threading.Thread):
                agent._abandoned.join(5)


def test_restarted_coroutine_gets_a_fresh_timeout_budget_after_waiting_for_abandoned_task():
    release = threading.Event()
    calls = []

    class Slow(Agent):
        async def step(self, ctx):
            calls.append(ctx.tick)
            if ctx.tick == 1:
                while not release.is_set():
                    try:
                        await asyncio.sleep(0.01)
                    except asyncio.CancelledError:
                        continue
            else:
                await asyncio.sleep(0.25)
                ctx.exit()

    with Kernel(backend=AsyncBackend()) as kernel:
        agent = kernel.register(Slow("a"))
        agent.step_timeout = 0.4
        agent.restart_policy = RestartPolicy.ON_FAILURE
        assert kernel.step().restarted == ("a",)
        release_timer = threading.Timer(0.25, release.set)
        release_timer.start()
        try:
            assert kernel.step().failed == ()
            assert calls == [1, 2]
            assert agent.state is AgentState.DONE
        finally:
            release.set()
            release_timer.join(1)


def test_async_backend_sync_step_gets_fresh_budget_after_abandoned_thread():
    release = threading.Event()
    calls = []

    def step(ctx):
        calls.append(ctx.tick)
        if ctx.tick == 1:
            release.wait(5)
            return None

        async def work():
            await asyncio.sleep(0.25)
            ctx.exit()

        return work()

    with Kernel(backend=AsyncBackend()) as kernel:
        agent = kernel.spawn("a", step)
        agent.step_timeout = 0.4
        agent.restart_policy = RestartPolicy.ON_FAILURE
        assert kernel.step().restarted == ("a",)
        release_timer = threading.Timer(0.25, release.set)
        release_timer.start()
        try:
            assert kernel.step().failed == ()
            assert calls == [1, 2]
            assert agent.state is AgentState.DONE
        finally:
            release.set()
            release_timer.join(1)
            if isinstance(agent._abandoned, threading.Thread):
                agent._abandoned.join(5)


def test_snapshot_refuses_to_save_a_still_running_timed_out_agent():
    release = threading.Event()
    saved = []

    class Stuck(Agent):
        step_timeout = 0.05

        def step(self, ctx):
            release.wait(5)

        def save_state(self):
            saved.append(True)
            return {}

    kernel = Kernel()
    agent = kernel.register(Stuck("a"))
    try:
        assert kernel.step().failed == ("a",)
        with pytest.raises(RuntimeError, match="cannot snapshot while agents are running: a"):
            kernel.snapshot()
        assert not saved
    finally:
        release.set()
        agent._abandoned.join(5)
        kernel.shutdown()
    kernel.snapshot()
    assert saved == [True]


def test_a_coroutine_that_refuses_to_be_cancelled_does_not_hold_up_the_tick():
    class Stubborn(Agent):
        step_timeout = 0.05

        async def step(self, ctx):
            while not stop:
                try:
                    await asyncio.sleep(0.01)
                except asyncio.CancelledError:
                    cancelled.append(True)

    stop, cancelled = [], []
    kernel = Kernel(backend=AsyncBackend())
    agent = kernel.register(Stubborn("a"))
    started = time.monotonic()
    assert kernel.step().failed == ("a",)
    assert time.monotonic() - started < 2
    stop.append(True)
    kernel.shutdown()
    assert cancelled
    assert agent.state is AgentState.FAILED


def test_sync_step_returning_coroutine_does_not_overlap_a_cancelled_turn():
    release = threading.Event()
    calls = []

    def step(ctx):
        calls.append(ctx.tick)

        async def work():
            while not release.is_set():
                try:
                    await asyncio.sleep(0.01)
                except asyncio.CancelledError:
                    pass

        return work()

    with Kernel(backend=AsyncBackend()) as kernel:
        agent = kernel.spawn("a", step)
        agent.step_timeout = 0.05
        agent.restart_policy = RestartPolicy.ON_FAILURE
        assert kernel.step().restarted == ("a",)
        assert kernel.step().restarted == ("a",)
        assert calls == [1]
        release.set()
        kernel.step()
        assert calls == [1, 3]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_step_within_its_limit_behaves_as_without_one(backend):
    var = contextvars.ContextVar("var", default=None)

    def ok(ctx):
        seen.append(var.get())
        ctx.exit()

    def bad(ctx):
        raise ValueError("mine")

    seen = []
    var.set("inherited")
    try:
        with Kernel(backend=backend()) as kernel:
            kernel.spawn("ok", ok).step_timeout = 5
            kernel.spawn("bad", bad).step_timeout = 5
            kernel.step()
            assert kernel.get("ok").state is AgentState.DONE
            assert [(n, str(e)) for n, e in kernel.errors] == [("bad", "mine")]
            if not isinstance(kernel.backend, ThreadBackend):
                assert seen == ["inherited"]
    finally:
        var.set(None)


def test_keyboard_interrupt_leaves_a_limited_step_unchanged():
    def step(ctx):
        raise KeyboardInterrupt

    kernel = Kernel()
    kernel.spawn("a", step).step_timeout = 5
    with pytest.raises(KeyboardInterrupt):
        kernel.step()
