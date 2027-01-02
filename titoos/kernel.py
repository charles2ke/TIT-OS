"""The TitoOS kernel: registers agents and runs them cooperatively."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import logging
import threading
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from time import monotonic, perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Iterator, Mapping, Sequence

from .agent import (
    Agent,
    AgentState,
    Context,
    FunctionAgent,
    RestartPolicy,
    StepTimeout,
    _StepGuard,
)
from .approvals import DENIED, GRANTED, Approval, _ApprovalPause, _same_json
from .backends import AsyncBackend, ExecutionBackend, SerialBackend, ThreadBackend
from .bus import DeadLetter, MailboxFull, MailboxOverflow, MessageBus, _Outbox
from .checkpoint import SnapshotBusyError
from .integrations import Integration, IntegrationRegistry
from .message import BROADCAST, Message, _make_message
from .metrics import _KernelInstruments
from .persistence import AgentFactory, AgentRecord, FinishedAgent, Snapshot
from .policy import AccessDenied, AccessPolicy
from .usage import Usage

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .audit import AuditLog
    from .checkpoint import Checkpointer
    from .metrics import Metrics
    from .tracing import Tracing


#: Payload of the message a supervisor receives when a child fails for good.
CHILD_FAILED = "titoos.child_failed"

#: How many dead letters a kernel remembers.
_MAX_DEAD_LETTERS = 1000

_FINISHED = (AgentState.DONE, AgentState.FAILED)
_logger = logging.getLogger(__name__)

_spawn_registration: contextvars.ContextVar[
    tuple["Kernel", Agent, _StepGuard] | None
] = contextvars.ContextVar("spawn_registration", default=None)


class _PlatformAdapterCloseError(RuntimeError):
    """Raised after every platform adapter has been given a chance to close."""

    def __init__(self, errors: list[Exception]) -> None:
        self.errors = tuple(errors)
        super().__init__(
            "failed to close platform adapter(s): "
            + "; ".join(str(error) for error in errors)
        )


class StopReason(str, Enum):
    """Why :meth:`Kernel.run` stopped."""

    #: Every agent reached DONE or FAILED.
    FINISHED = "finished"
    #: Live agents remain but all are waiting with empty mailboxes, so no
    #: further tick could change anything. Either the workflow is complete or
    #: the agents are deadlocked, or they need an approval: see
    #: :attr:`Kernel.approvals`.
    QUIESCENT = "quiescent"
    #: The ``max_ticks`` budget ran out while agents were still runnable.
    MAX_TICKS = "max_ticks"


@dataclass(frozen=True)
class TickReport:
    """Summary of a single scheduling tick."""

    tick: int
    ran: tuple[str, ...]
    failed: tuple[str, ...]
    #: Live agents skipped this tick because they were waiting for a message or
    #: an approval.
    waiting: tuple[str, ...] = ()
    #: Agents restarted by their supervisor after failing this tick.
    restarted: tuple[str, ...] = ()
    #: Those of ``ran`` that stopped to ask for an approval.
    paused: tuple[str, ...] = ()


class Kernel:
    """A cooperative scheduler for :class:`Agent` objects.

    Agents are scheduled round-robin in registration order. Each tick every
    live agent gets exactly one :meth:`Agent.step` call with its pending
    messages delivered in the context inbox.

    With ``max_workers=1`` (the default) agents run one after another on the
    calling thread. With ``max_workers > 1`` the agents of a tick run
    concurrently in a thread pool, which is useful when agents spend their
    time on I/O such as model or tool calls. Ticks stay as barriers: every
    agent of a tick finishes before the next tick begins, and the messages
    sent during a tick are delivered at that barrier, sender by sender in
    registration order — so they arrive in the following tick, in the same
    order, regardless of the worker count.

    The kernel can be used as a context manager to shut the pool down::

        with Kernel(max_workers=8) as kernel:
            kernel.run()

    ``policy`` limits which agents may call which integration operations,
    ``audit`` records who did what, ``metrics`` keeps Prometheus series about
    the kernel, ``tracing`` emits OpenTelemetry spans, and ``checkpoint`` saves
    the kernel as it runs; see :mod:`titoos.policy`, :mod:`titoos.audit`,
    :mod:`titoos.metrics`, :mod:`titoos.tracing` and :mod:`titoos.checkpoint`.
    Each is off unless given.
    """

    def __init__(
        self,
        max_workers: int = 1,
        backend: ExecutionBackend | None = None,
        *,
        policy: AccessPolicy | None = None,
        audit: "AuditLog | None" = None,
        metrics: "Metrics | None" = None,
        tracing: "Tracing | None" = None,
        checkpoint: "Checkpointer | None" = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if checkpoint is not None:
            checkpoint._check_fresh()
        if backend is None:
            backend = SerialBackend() if max_workers == 1 else ThreadBackend(max_workers)
        self.bus = MessageBus()
        self.bus._capacity = self._mailbox_limit
        #: Drivers agents use to reach the world outside the kernel.
        self.integrations = IntegrationRegistry()
        #: Which agents may call which integration operations. ``None``, the
        #: default, lets every agent call every installed integration.
        self.policy = policy
        #: Where agent lifecycle events and integration calls are recorded.
        #: The kernel never closes it; its owner does.
        self.audit = audit
        #: Emits a span per tick, agent step and integration call.
        self.tracing = tracing
        self._checkpointer = checkpoint
        self._metrics: Metrics | None = None
        self._instruments: _KernelInstruments | None = None
        if metrics is not None:
            self._bind_metrics(metrics)
        self.max_workers = max_workers
        self.backend = backend
        self._agents: dict[str, Agent] = {}
        self._tick = 0
        self.errors: list[tuple[str, BaseException]] = []
        self.stop_reason: StopReason | None = None
        #: Set by ``shutdown(wait=False)``: the thread closing the drivers once
        #: the workers are done.
        self.shutdown_thread: threading.Thread | None = None
        self._lock = threading.RLock()
        #: The outbox of each agent scheduled in the tick being run, by name;
        #: ``None`` between ticks.
        self._outboxes: dict[str, _Outbox] | None = None
        self._dead_letters: deque[DeadLetter] = deque(maxlen=_MAX_DEAD_LETTERS)
        #: The approvals each agent asked for in the step it has yet to
        #: complete. Only the last one can be pending, and then the agent is
        #: paused.
        self._approvals: dict[str, list[Approval]] = {}
        #: What the agents of the running tick asked for, published at the
        #: barrier.
        self._requests: dict[str, tuple[Agent, Approval]] = {}
        self._usage: dict[str, dict[str, Usage]] = {}
        self._pending_restarts: dict[int, Agent] = {}
        # Keep timed-out work alive in the snapshot guard even after unregister.
        self._abandoned_work: dict[
            int, tuple[threading.Thread | asyncio.Task[Any], str]
        ] = {}
        self._deciding_approvals: dict[str, object] = {}

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def metrics(self) -> "Metrics | None":
        """The registry holding this kernel's Prometheus series, if any."""
        return self._metrics

    def _bind_metrics(self, metrics: "Metrics") -> None:
        self._instruments = _KernelInstruments(metrics, self)
        self._metrics = metrics

    @property
    def dead_letters(self) -> tuple[DeadLetter, ...]:
        """The most recent messages no agent will handle, oldest first.

        At most 1000 are kept, and they are not part of a snapshot. Broadcasts
        to an agent that finished are not dead letters.
        """
        with self._lock:
            return tuple(self._dead_letters)

    @property
    def usage(self) -> dict[str, dict[str, Usage]]:
        """What agents reported with :meth:`Context.record_usage`, by agent and model.

        Kept after an agent finishes or is unregistered.
        """
        with self._lock:
            return {agent: dict(models) for agent, models in self._usage.items()}

    @property
    def approvals(self) -> tuple[Approval, ...]:
        """The approvals agents are waiting for, in registration order of the agents."""
        return tuple([approval._copy() for approval in self._pending_approvals()])

    def _pending_approvals(self) -> tuple[Approval, ...]:
        """The stored pending requests; callers outside the kernel get copies."""
        with self._lock:
            return tuple(
                [
                    held[-1]
                    for held in map(self._approvals.get, self._agents)
                    if held and held[-1].pending
                ]
            )

    @property
    def agents(self) -> tuple[Agent, ...]:
        with self._lock:
            return tuple(self._agents.values())

    def get(self, name: str) -> Agent:
        """The registered agent named ``name``.

        Raises :class:`KeyError` naming the registered agents, so a typo is
        obvious from the message alone.
        """
        with self._lock:
            agent = self._agents.get(name)
            if agent is None:
                known = ", ".join(sorted(self._agents)) or "none"
                raise KeyError(f"no agent named {name!r}; registered: {known}")
            return agent

    def register(self, agent: Agent, parent: str | None = None) -> Agent:
        """Add ``agent`` to the kernel. Names must be unique.

        Safe to call from a worker thread, e.g. via :meth:`Context.spawn`.
        Agents registered during a tick start running on the next one.
        ``parent`` links the agent to its supervisor. ``agent.lineage``, set
        by :meth:`Context.spawn`, names the agents that spawned it; the access
        policy uses it to keep the agent from holding more than they do.
        :meth:`Context.spawn` calls this with the kernel's lock held, so an
        override must not wait there for another thread that uses the kernel.
        """
        if agent.step_timeout is not None:
            _validate_step_timeout(agent.step_timeout)
        if agent.max_mailbox is not None and agent.max_mailbox < 1:
            raise ValueError("max_mailbox must be at least 1, or None for no limit")
        with self._lock:
            def register_agent() -> None:
                if agent.name in self._agents:
                    raise ValueError(f"agent already registered: {agent.name!r}")
                if parent is not None:
                    agent.parent = parent
                self._agents[agent.name] = agent
                if agent._restart_pending:
                    self._pending_restarts[id(agent)] = agent

            registration = _spawn_registration.get()
            if registration is not None and registration[0] is self and registration[1] is agent:
                registration[2].run_if_active(register_agent)
            else:
                register_agent()
            self.bus.register(agent.name)
        audit = self.audit
        if audit is not None:
            audit.record(
                "agent.registered",
                actor=agent.lineage[0] if agent.lineage else "operator",
                target=agent.name,
                kind=type(agent).__name__,
                parent=agent.parent,
                tick=self._tick,
            )
        return agent

    def _spawn(
        self, spawner: Agent, agent: Agent, guard: _StepGuard | None = None
    ) -> Agent:
        """Register ``agent`` as ``spawner``'s child, for :meth:`Context.spawn`.

        The lineage is set before :meth:`register` runs, so an override of it
        sees the lineage the policy checks. The lock is held throughout, so no
        other thread can register the agent in between, and the lineage of an
        agent that is already registered never changes, not even briefly.
        """
        with self._lock:  # re-entrant, so register() takes it too
            if guard is not None:
                guard.check()
            if agent.name in self._agents:
                raise ValueError(f"agent already registered: {agent.name!r}")
            previous = agent.lineage
            agent.lineage = (spawner.name, *spawner.lineage)
            token = _spawn_registration.set((self, agent, guard) if guard is not None else None)
            try:
                return self.register(agent, parent=spawner.name)
            except BaseException:
                # An override may fail after registering the agent; it then
                # runs, so it must keep its lineage.
                if self._agents.get(agent.name) is not agent:
                    agent.lineage = previous
                raise
            finally:
                _spawn_registration.reset(token)

    def _call_integration(
        self,
        agent: Agent,
        integration: str,
        operation: str,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        """Run one integration call for ``agent``, in a span of its own if traced."""
        tracing = self.tracing
        if tracing is None:
            return self._checked_call(agent, integration, operation, args, kwargs)
        with tracing._call_span(agent.name, integration, operation, self._tick):
            return self._checked_call(agent, integration, operation, args, kwargs)

    def _checked_call(
        self,
        agent: Agent,
        integration: str,
        operation: str,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        """Run one integration call for ``agent``: policy, then audit and metrics."""
        policy, audit, instruments = self.policy, self.audit, self._instruments
        if policy is None and audit is None and instruments is None:
            return self.integrations.call(integration, operation, *args, **kwargs)
        target = f"{integration}:{operation}"
        if policy is not None:
            refusal = _refusal(policy, agent, integration, operation)
            if refusal is not None:
                reason, denied_by = refusal
                if audit is not None:
                    audit.record(
                        "integration.call",
                        actor=agent.name,
                        target=target,
                        outcome="denied",
                        tick=self._tick,
                        denied_by=denied_by,
                    )
                if instruments is not None:
                    instruments.call(self.integrations, integration, operation, "denied", None)
                # Checked before the registry, so a refusal does not reveal
                # whether the integration is installed.
                raise AccessDenied(
                    reason, agent=agent.name, integration=integration, operation=operation
                )
        started = perf_counter()
        try:
            result = self.integrations.call(integration, operation, *args, **kwargs)
        except BaseException as exc:
            elapsed = perf_counter() - started
            if audit is not None:
                # The error's type only: its message may quote user data.
                audit.record(
                    "integration.call",
                    actor=agent.name,
                    target=target,
                    outcome="error",
                    tick=self._tick,
                    error=type(exc).__name__,
                )
            if instruments is not None:
                instruments.call(self.integrations, integration, operation, "error", elapsed)
            raise
        elapsed = perf_counter() - started
        if audit is not None:
            audit.record("integration.call", actor=agent.name, target=target, tick=self._tick)
        if instruments is not None:
            instruments.call(self.integrations, integration, operation, "ok", elapsed)
        return result

    def install(self, integration: Integration) -> Integration:
        """Install an integration agents can reach through ``ctx.call()``.

        Integrations are kernel-level, not agent-level, so the same agent code
        runs against a real endpoint or a fake one depending on what the
        operator installed. They are closed by :meth:`shutdown`.
        """
        return self.integrations.install(integration)

    def children_of(self, name: str) -> tuple[Agent, ...]:
        """Every registered agent spawned by ``name``."""
        with self._lock:
            return tuple(a for a in self._agents.values() if a.parent == name)

    def spawn(self, name: str, fn: Callable[[Context], None]) -> Agent:
        """Register a callable ``fn(ctx)`` as an agent named ``name``."""
        return self.register(FunctionAgent(name, fn))

    def unregister(self, name: str) -> None:
        with self._lock:
            agent = self._agents.pop(name, None)
            if agent is not None:
                self._pending_restarts.pop(id(agent), None)
                if hasattr(agent, "_platform_session"):
                    agent._platform_session = {}
            self._approvals.pop(name, None)
        for message in self.bus._reclaim(name):
            self._dead_letter(message, name, "recipient_gone")

    def approve(
        self, approval_id: str, *, approver: str = "operator", reason: str | None = None
    ) -> Approval:
        """Grant the pending approval ``approval_id``; its agent runs next tick.

        ``approver`` says who decided and is recorded in the audit trail;
        ``reason`` is only passed on to the agent. Raises :class:`KeyError` if
        no such approval is pending. Safe to call from any thread, also while
        a tick runs.
        """
        return self._decide(approval_id, GRANTED, approver, reason)

    def deny(
        self, approval_id: str, *, approver: str = "operator", reason: str | None = None
    ) -> Approval:
        """Refuse the pending approval ``approval_id``; see :meth:`approve`."""
        return self._decide(approval_id, DENIED, approver, reason)

    def _decide(
        self, approval_id: str, status: str, approver: str, reason: str | None
    ) -> Approval:
        if not isinstance(approver, str) or not approver:
            raise ValueError("approver must be a non-empty string")
        if reason is not None and not isinstance(reason, str):
            raise TypeError("reason must be a string")
        with self._lock:
            for approval in self._pending_approvals():
                if approval.id == approval_id:
                    break
            else:
                raise KeyError(f"no approval {approval_id!r} is pending")
            if approval_id in self._deciding_approvals:
                raise KeyError(f"approval {approval_id!r} already has a decision in progress")
            agent = self._agents[approval.agent]
            tick = self._tick
            decided = replace(approval, status=status, approver=approver, reason=reason)
            reservation = object()
            self._deciding_approvals[approval_id] = reservation
        audit = self.audit
        try:
            if audit is not None:
                audit.record(
                    "approval.decided",
                    actor=approver,
                    target=approval.agent,
                    outcome="ok" if decided.granted else "denied",
                    tick=tick,
                    approval=approval.id,
                    key=approval.key,
                )
        except BaseException:
            with self._lock:
                if self._deciding_approvals.get(approval_id) is reservation:
                    del self._deciding_approvals[approval_id]
            raise
        with self._lock:
            if self._deciding_approvals.get(approval_id) is reservation:
                del self._deciding_approvals[approval_id]
            held = self._approvals.get(approval.agent)
            if (
                self._agents.get(approval.agent) is not agent
                or not held
                or held[-1] is not approval
            ):
                invalidated = True
            else:
                held[-1] = decided
                agent.state = AgentState.READY
                invalidated = False
        if invalidated:
            if audit is not None:
                audit.record(
                    "approval.decision_discarded",
                    actor=approver,
                    target=approval.agent,
                    outcome="cancelled",
                    tick=tick,
                    approval=approval.id,
                    key=approval.key,
                )
            raise KeyError(f"no approval {approval_id!r} is pending")
        return decided._copy()

    def _request_approval(self, request: Approval) -> Approval:
        """The decision made on ``request``, or end the step to wait for one."""
        with self._lock:
            for held in self._approvals.get(request.agent, ()):
                if (
                    held.key == request.key
                    and held.summary == request.summary
                    and _same_json(held.details, request.details)
                ):
                    return held._copy()
        raise _ApprovalPause(request)

    def _publish_requests(
        self,
        requests: Mapping[str, tuple[Agent, Approval]],
        received: Mapping[str, Sequence[Message]],
    ) -> set[str]:
        """Make the requests of a tick known and give their agents the mail back."""
        audit = self.audit
        published: set[str] = set()
        for name, (requester, request) in requests.items():
            mail = received[name]
            with self._lock:
                if self._agents.get(name) is not requester:
                    continue
                agent = requester
                self.bus.requeue(name, mail)
            if audit is not None:
                audit.record(
                    "approval.requested",
                    actor=name,
                    target=request.key,
                    tick=request.tick,
                    approval=request.id,
                )
            with self._lock:
                if self._agents.get(name) is not agent:
                    continue
                held = self._approvals.setdefault(name, [])
                held[:] = [approval for approval in held if approval.key != request.key]
                held.append(replace(request, mail=len(mail)))
                published.add(name)
        return published

    def _record_usage(self, agent: str, model: str, usage: Usage) -> None:
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        with self._lock:
            models = self._usage.setdefault(agent, {})
            models[model] = models.get(model, Usage()) + usage

    def _mailbox_limit(self, name: str) -> int | None:
        # Called by the bus with its lock held, so it must not take the kernel's.
        agent = self._agents.get(name)
        return None if agent is None else agent.max_mailbox

    def _dead_letter(self, message: Message, recipient: str, reason: str) -> None:
        with self._lock:
            self._dead_letters.append(DeadLetter(message, recipient, reason, self._tick))
        audit, instruments = self.audit, self._instruments
        if audit is not None:
            audit.record(
                "message.dead_lettered",
                actor=message.sender,
                target=recipient,
                outcome="error",
                tick=self._tick,
                reason=reason,
            )
        if instruments is not None:
            instruments.dead_letters.labels(reason).inc()

    def _supervise(self, agent: Agent, inbox: Sequence[Message]) -> bool:
        """Apply ``agent``'s restart policy after a failure.

        Returns ``True`` if the agent was restarted. Runs at the tick barrier
        rather than inside a worker so the decision and the restart counter
        are deterministic. The messages handed to the failed step are put back
        so a crash mid-job does not lose work.
        """
        if agent.restart_policy is not RestartPolicy.ON_FAILURE:
            self._clear_restart_hook(agent)
            return False
        if agent.restarts >= agent.max_restarts:
            self._clear_restart_hook(agent)
            return False
        agent.restarts += 1
        if agent._restart_in_progress:
            pass
        elif agent._restart_pending or _abandoned_is_running(agent):
            with self._lock:
                agent._restart_pending = True
                if self._agents.get(agent.name) is agent:
                    self._pending_restarts[id(agent)] = agent
        else:
            agent.on_restart()
        agent.state = AgentState.READY
        self.bus.requeue(agent.name, inbox)
        return True

    def _run_restart_hook(self, agent: Agent) -> None:
        if agent._restart_pending:
            agent.on_restart()
            self._clear_restart_hook(agent)

    def _clear_restart_hook(self, agent: Agent) -> None:
        with self._lock:
            agent._restart_pending = False
            self._pending_restarts.pop(id(agent), None)

    def _timed_restart_hook(self, agent: Agent, guard: _StepGuard) -> None:
        guard.check()
        self._run_restart_hook(agent)
        guard.run_if_active(lambda: setattr(agent, "_restart_in_progress", False))

    def _escalate(self, agent: Agent) -> None:
        """Tell ``agent``'s parent that it failed for good, if it has one."""
        if agent.parent is None:
            return
        with self._lock:
            parent = self._agents.get(agent.parent)
        if parent is None or not parent.is_alive:
            return
        metadata = {"child": agent.name, "restarts": agent.restarts}
        # The notice must get through even if the parent's mailbox is full.
        with contextlib.suppress(KeyError):
            self.bus._send(
                _make_message(agent.name, agent.parent, CHILD_FAILED, metadata), bounded=False
            )

    def _unregister_finished_mailbox(self, agent: Agent) -> None:
        if agent.state in _FINISHED:
            done = agent.state is AgentState.DONE
            for message in self.bus._reclaim(agent.name):
                if done and message.to == BROADCAST:
                    continue
                reason = "recipient_finished" if done else "recipient_failed"
                self._dead_letter(message, agent.name, reason)

    def live_agents(self) -> Iterator[Agent]:
        """Every agent that may still run, including waiting ones."""
        return iter(self._live_snapshot())

    def _live_snapshot(self) -> tuple[Agent, ...]:
        """The live agents as of now, in registration order."""
        with self._lock:
            agents = tuple(self._agents.values())
        return tuple([agent for agent in agents if agent.is_alive])

    def is_quiescent(self) -> bool:
        """True when live agents remain but none of them can make progress.

        That is the case when every live agent is waiting and no message is
        pending for any of them, so running further ticks is pointless. Agents
        paused for an approval count as waiting, whatever mail they have.
        """
        return self._is_quiescent(self._live_snapshot())

    def _is_quiescent(self, live: Sequence[Agent]) -> bool:
        if not live:
            return False
        waiting = AgentState.WAITING
        paused = self._paused()
        names = []
        for agent in live:
            if agent.name in paused:
                continue
            if agent.state is not waiting:
                return False
            names.append(agent.name)
        return not self.bus.any_pending(names)

    def _paused(self) -> frozenset[str]:
        """The agents waiting for an approval."""
        if not self._approvals:
            return frozenset()
        return frozenset([approval.agent for approval in self._pending_approvals()])

    def _context(self, agent: Agent, tick: int, inbox: list[Message]) -> Context:
        ctx = Context(kernel=self, agent=agent, tick=tick, inbox=inbox)
        outboxes = self._outboxes
        if outboxes is not None:
            ctx._outbox = outboxes.get(agent.name)
        return ctx

    def _run_agent(
        self,
        agent: Agent,
        tick: int,
        inbox: list[Message],
        scope: Callable[[], ContextManager[Any]] | None = None,
    ) -> bool:
        """Run a single agent for one tick. Returns ``True`` if it succeeded.

        ``scope`` makes a context the step needs that is bound to the thread;
        the caller has entered one already, but a step with a time limit runs
        in another thread.
        """
        ctx = self._context(agent, tick, inbox)
        agent.state = AgentState.RUNNING
        try:
            with self._step_span(agent, tick):
                if agent.step_timeout is None:
                    _check_abandoned(agent)
                    agent._restart_in_progress = False
                    self._run_restart_hook(agent)
                    agent.step(ctx)
                else:
                    self._step_limited(agent, ctx, agent.step_timeout, scope)
        except _ApprovalPause as pause:
            return self._pause(agent, pause.request)
        except Exception as exc:  # noqa: BLE001 - a failing agent must not kill the OS
            return self._record_failure(agent, exc)
        if agent.state is AgentState.RUNNING:
            agent.state = AgentState.READY
        return True

    async def _run_agent_async(self, agent: Agent, tick: int, inbox: list[Message]) -> bool:
        """Await one tick of ``agent``, which may define a sync or async step."""
        ctx = self._context(agent, tick, inbox)
        agent.state = AgentState.RUNNING
        try:
            with self._step_span(agent, tick):
                if agent.step_timeout is None:
                    _check_abandoned(agent)
                    agent._restart_in_progress = False
                    self._run_restart_hook(agent)
                    result = agent.step(ctx)
                    if inspect.isawaitable(result):
                        await result
                else:
                    await self._step_limited_async(agent, ctx, agent.step_timeout)
        except _ApprovalPause as pause:
            return self._pause(agent, pause.request)
        except asyncio.CancelledError:
            if agent.state is AgentState.RUNNING:
                agent.state = AgentState.READY
            raise
        except Exception as exc:  # noqa: BLE001 - a failing agent must not kill the OS
            return self._record_failure(agent, exc)
        if agent.state is AgentState.RUNNING:
            agent.state = AgentState.READY
        return True

    def _step_span(self, agent: Agent, tick: int) -> ContextManager[None]:
        if self.tracing is None:
            return contextlib.nullcontext()
        return self.tracing._step_span(agent.name, tick)

    def _pause(self, agent: Agent, request: Approval) -> bool:
        agent.state = AgentState.WAITING
        with self._lock:
            self._requests[agent.name] = (agent, request)
        return True

    def _step_limited(
        self,
        agent: Agent,
        ctx: Context,
        timeout: float,
        scope: Callable[[], ContextManager[Any]] | None = None,
    ) -> Any:
        """Run ``agent.step(ctx)`` in a thread, giving up after ``timeout`` seconds.

        A plain daemon thread rather than a pool: a pool would wait for the
        abandoned step when the interpreter exits.
        """
        _validate_step_timeout(timeout)
        previous = agent._abandoned
        if isinstance(previous, threading.Thread):
            previous.join(timeout)
            if previous.is_alive():
                raise StepTimeout(_still_running(agent, timeout))
            agent._abandoned = None
        elif previous is not None:
            _check_abandoned(agent)
        deadline = monotonic() + timeout
        guard = ctx._guard = _StepGuard(_timed_out(agent, timeout))
        agent._restart_in_progress = agent._restart_pending
        finished = threading.Event()
        result: Any = None
        error: BaseException | None = None

        def target() -> None:
            nonlocal result, error
            try:
                guard.check()
                with contextlib.nullcontext() if scope is None else scope():
                    self._timed_restart_hook(agent, guard)
                    result = agent.step(ctx)
            except BaseException as exc:  # noqa: BLE001 - raised again by the waiting thread
                error = exc
            finally:
                guard.finish()
                finished.set()

        thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(target,),
            name=f"titoos-step-{agent.name}",
            daemon=True,
        )
        thread.start()
        tracked = False
        try:
            if not finished.wait(min(timeout, max(0.0, deadline - monotonic()))) and guard.revoke():
                self._track_abandoned(agent, thread)
                tracked = True
                raise StepTimeout(_timed_out(agent, timeout))
            finished.wait()
        except BaseException:
            if not tracked and guard.revoke():
                self._track_abandoned(agent, thread)
            raise
        if error is not None:
            try:
                raise error
            finally:
                error = None  # break the cycle through this frame
        return result

    def _track_abandoned(
        self, agent: Agent, worker: threading.Thread | asyncio.Task[Any]
    ) -> None:
        with self._lock:
            self._prune_abandoned_work_locked()
            agent._abandoned = worker
            self._abandoned_work[id(worker)] = (worker, agent.name)

    def _prune_abandoned_work_locked(self) -> None:
        for worker_id, (worker, _) in tuple(self._abandoned_work.items()):
            if not _abandoned_worker_is_running(worker):
                del self._abandoned_work[worker_id]

    async def _step_limited_async(self, agent: Agent, ctx: Context, timeout: float) -> None:
        """Await a step on the event loop, giving up after ``timeout`` seconds."""
        _validate_step_timeout(timeout)
        previous = agent._abandoned
        if isinstance(previous, threading.Thread):
            await _in_own_thread(previous.join, timeout)
            if previous.is_alive():
                raise StepTimeout(_still_running(agent, timeout))
            agent._abandoned = None
        elif isinstance(previous, asyncio.Task):
            if not previous.done():
                await asyncio.wait({previous}, timeout=timeout)
                if not previous.done():
                    raise StepTimeout(_still_running(agent, timeout))
            agent._abandoned = None
        deadline = monotonic() + timeout
        agent._restart_in_progress = agent._restart_pending
        if self.backend._is_async_agent(agent) and not agent._restart_pending:
            ctx._guard = _StepGuard(_timed_out(agent, timeout))
            result = agent.step(ctx)
        else:
            result = await self._sync_step_limited_async(agent, ctx, timeout, deadline)
        if not inspect.isawaitable(result):
            return
        task = asyncio.ensure_future(result)
        try:
            # Not wait_for(): that waits for the cancelled step to end, which
            # it may refuse to do.
            await asyncio.wait({task}, timeout=max(0.0, deadline - monotonic()))
        except asyncio.CancelledError:
            if task.done():
                if not task.cancelled():
                    task.exception()
            else:
                assert ctx._guard is not None
                ctx._guard._finished = False  # a sync step that returned an awaitable
                ctx._guard.revoke()
                self._track_abandoned(agent, task)
                task.cancel()
                # Mark its exception as seen, so asyncio does not log it as lost.
                task.add_done_callback(lambda done: done.cancelled() or done.exception())
            raise
        if task.done():
            task.result()
            return
        assert ctx._guard is not None
        ctx._guard._finished = False  # a sync step that returned an awaitable
        ctx._guard.revoke()
        self._track_abandoned(agent, task)
        task.cancel()
        # Mark its exception as seen, so asyncio does not log it as lost.
        task.add_done_callback(lambda done: done.cancelled() or done.exception())
        raise StepTimeout(_timed_out(agent, timeout))

    async def _sync_step_limited_async(
        self, agent: Agent, ctx: Context, timeout: float, deadline: float
    ) -> Any:
        """Run a timed sync step without leaving its startup detached on cancellation."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[tuple[Any, BaseException | None]] = loop.create_future()
        guard = ctx._guard = _StepGuard(_timed_out(agent, timeout))
        context = contextvars.copy_context()
        lock = threading.Lock()
        discarded = False
        outcome: tuple[Any, BaseException | None] | None = None

        def discard(result: Any) -> None:
            if inspect.iscoroutine(result):
                result.close()
            elif isinstance(result, asyncio.Future):
                if isinstance(result, asyncio.Task) and not result.done():
                    self._track_abandoned(agent, result)

                def cancel() -> None:
                    if isinstance(result, asyncio.Task):
                        result.add_done_callback(lambda done: done.cancelled() or done.exception())
                    result.cancel()

                with contextlib.suppress(RuntimeError):
                    result.get_loop().call_soon_threadsafe(cancel)

        def deliver(value: tuple[Any, BaseException | None]) -> None:
            with lock:
                if not discarded:
                    future.set_result(value)

        def target() -> None:
            nonlocal outcome
            try:
                guard.check()
            except StepTimeout:
                return
            try:
                def run() -> Any:
                    self._timed_restart_hook(agent, guard)
                    return agent.step(ctx)

                result, error = context.run(run), None
            except BaseException as exc:  # noqa: BLE001 - raised by the scheduler
                result, error = None, exc
            with lock:
                if discarded:
                    discard(result)
                    return
                outcome = (result, error)
                if not inspect.isawaitable(result):
                    guard.finish()
                try:
                    loop.call_soon_threadsafe(deliver, outcome)
                except RuntimeError:  # the loop has been closed
                    discard(result)

        thread = threading.Thread(target=target, name=f"titoos-step-{agent.name}", daemon=True)
        thread.start()

        def abandon(*, only_if_active: bool = False) -> bool:
            nonlocal discarded
            with lock:
                revoked = guard.revoke()
                if only_if_active and not revoked:
                    return False
                discarded = True
                if outcome is not None:
                    discard(outcome[0])
                elif revoked:
                    self._track_abandoned(agent, thread)
                return revoked

        try:
            await asyncio.wait({future}, timeout=max(0.0, deadline - monotonic()))
            if not future.done() and abandon(only_if_active=True):
                raise StepTimeout(_timed_out(agent, timeout))
            result, error = await asyncio.shield(future)
        except BaseException:
            if not discarded:
                abandon()
            raise
        if error is not None:
            try:
                raise error
            finally:
                error = None
        return result

    def _record_failure(self, agent: Agent, exc: BaseException) -> bool:
        agent.state = AgentState.FAILED
        with self._lock:
            self.errors.append((agent.name, exc))
        return False

    def step(self) -> TickReport:
        """Run one scheduling tick and return what happened.

        Mailboxes are drained before any agent runs, so a message sent during
        a tick is always delivered on the following one. Delivery happens at
        the end of the tick in registration order of the senders, and the
        report lists agents in registration order too, not completion order,
        so results stay deterministic regardless of the worker count.

        Waiting agents are skipped unless a message was pending for them at
        the tick boundary, in which case they wake and run with it.
        """
        return self._step(self._live_snapshot())

    def _step(self, live: tuple[Agent, ...]) -> TickReport:
        """One tick over ``live``, then a checkpoint of it if one is due."""
        tracing = self.tracing
        if tracing is None:
            report = self._run_tick(live)
        else:
            with tracing._tick_span(self._tick + 1):
                report = self._run_tick(live)
        if self._checkpointer is not None:
            self._checkpointer._after_tick(self)
        return report

    def _run_tick(self, live: tuple[Agent, ...]) -> TickReport:
        """One tick over ``live``, the live agents as of this tick boundary."""
        with self._lock:
            self._prune_abandoned_work_locked()
        instruments, audit = self._instruments, self.audit
        started = perf_counter() if instruments is not None else 0.0
        errors_before = len(self.errors)
        self._tick += 1
        tick = self._tick
        # Drain every mailbox up front so the set of messages an agent sees is
        # fixed before any agent runs. Without this both the delivery of a
        # message and the wake-up of a waiting agent would depend on the order
        # in which workers happen to be scheduled.
        scheduled: list[Agent] = []
        inboxes: list[list[Message]] = []
        waiting: list[str] = []
        waiting_state = AgentState.WAITING
        paused = self._paused()
        order = {agent.name: i for i, agent in enumerate(live)} if paused else {}
        if paused:
            waiting.extend([agent.name for agent in live if agent.name in paused])
            live = tuple([agent for agent in live if agent.name not in paused])
        # What each agent was given, for it to be given again on failure or approval.
        received: dict[str, Sequence[Message]] = {}
        for agent, inbox in zip(live, self.bus.receive_many([a.name for a in live])):
            held = self._approvals.get(agent.name)
            if held:
                mail = held[-1].mail
                self.bus.requeue(agent.name, inbox[mail:])
                inbox = inbox[:mail]
            if not inbox and agent.state is waiting_state:
                waiting.append(agent.name)
                continue
            scheduled.append(agent)
            inboxes.append(inbox)
            # A copy, as the step may change the list it is given.
            received[agent.name] = tuple(inbox)
        if paused:
            waiting.sort(key=order.__getitem__)

        recipients = self.bus._mailbox_identities()
        outboxes = {agent.name: _Outbox(recipients) for agent in scheduled}
        self._outboxes = outboxes
        self._requests = {}
        try:
            outcomes = list(self.backend.run_tick(self, scheduled, inboxes, tick))
        finally:
            self._outboxes = None
            # Deliver what the tick sent only now, sender by sender in
            # registration order, so every mailbox gets the same order however
            # the workers interleaved. Delivering before supervision keeps a
            # CHILD_FAILED notice behind the mail its parent got this tick.
            # A step that stopped for an approval runs again from the start, so
            # what it sent does not count.
            requests = self._requests
            sent = [
                message
                for agent in scheduled
                for message in outboxes[agent.name].close()
                if agent.name not in requests
            ]
            undelivered = self.bus.deliver(sent) if sent else []
            for message, recipient, reason in undelivered:
                self._dead_letter(message, recipient, reason)
        if undelivered:
            self._fail_senders(undelivered, scheduled, outcomes)
        if requests:
            # In registration order, not in the order the workers got there. An
            # agent failed since, by its device, asks again if it is restarted.
            requests = {
                agent.name: requests[agent.name]
                for agent, ok in zip(scheduled, outcomes)
                if ok and agent.name in requests
            }
            published = self._publish_requests(requests, received)
            requests = {name: request for name, request in requests.items() if name in published}

        # Supervision runs at the barrier, in registration order, so restarts
        # and escalation messages do not depend on worker timing. Restarts are
        # applied first and escalation second, so a parent that failed and was
        # restarted in this same tick is still notified about its children.
        casualties = [
            (agent, received[agent.name])
            for agent, ok in zip(scheduled, outcomes)
            if not ok
        ]
        restarted = tuple(
            agent.name for agent, inbox in casualties if self._supervise(agent, inbox)
        )
        for agent, inbox in casualties:
            if agent.state is AgentState.FAILED:
                self._escalate(agent)
                for message in inbox:
                    self._dead_letter(message, agent.name, "recipient_failed")
        if self._approvals:
            # A completed step has used its approvals; a restarted one has not.
            with self._lock:
                for agent, ok in zip(scheduled, outcomes):
                    if agent.state is AgentState.FAILED or (ok and agent.name not in requests):
                        self._approvals.pop(agent.name, None)

        # Reclaim mailboxes only once the whole tick is over: dropping them
        # mid-tick would make sending to an agent that finished concurrently
        # fail or not depending on thread timing. Restarted agents are alive
        # again by now, so they keep theirs.
        for agent in scheduled:
            self._unregister_finished_mailbox(agent)

        ran = tuple(a.name for a, ok in zip(scheduled, outcomes) if ok)
        failed = tuple(a.name for a, ok in zip(scheduled, outcomes) if not ok)
        if audit is not None or self.tracing is not None:
            error_types = self._error_types(errors_before)
            if audit is not None:
                self._audit_tick(audit, tick, scheduled, outcomes, restarted, error_types)
            if self.tracing is not None:
                self.tracing._finish_steps(
                    tick,
                    [
                        (a.name, "failed" if not ok else "paused" if a.name in requests else "ok")
                        for a, ok in zip(scheduled, outcomes)
                    ],
                    restarted,
                    error_types,
                )
        if instruments is not None:
            instruments.tick(
                perf_counter() - started,
                len(ran) - len(requests),
                len(failed),
                len(requests),
                len(restarted),
                len(sent),
            )
        return TickReport(
            tick=tick,
            ran=ran,
            failed=failed,
            waiting=tuple(waiting),
            restarted=restarted,
            paused=tuple(requests),
        )

    def _fail_senders(
        self,
        undelivered: Sequence[tuple[Message, str, str]],
        scheduled: Sequence[Agent],
        outcomes: list[bool],
    ) -> None:
        """Fail the agents that sent mail nobody could receive.

        ``outcomes`` is updated in place. An agent that failed anyway keeps its
        own error, and otherwise the first message at fault decides.
        """
        positions = {agent.name: i for i, agent in enumerate(scheduled)}
        for message, recipient, reason in undelivered:
            error: Exception
            if reason == "unknown_recipient":
                error = self.bus._unknown_recipient(recipient)
            elif reason == "mailbox_full":
                target = self._agents.get(recipient)
                if target is None or target.mailbox_overflow != MailboxOverflow.FAIL_SENDER:
                    continue
                error = MailboxFull(recipient)
            else:
                continue
            i = positions[message.sender]
            if outcomes[i]:
                outcomes[i] = self._record_failure(scheduled[i], error)

    def _error_types(self, errors_before: int) -> dict[str, str]:
        """The type of the first error of each agent since ``errors_before``."""
        with self._lock:
            new_errors = self.errors[errors_before:]
        error_types: dict[str, str] = {}
        for name, exc in new_errors:
            error_types.setdefault(name, type(exc).__name__)
        return error_types

    def _audit_tick(
        self,
        audit: "AuditLog",
        tick: int,
        scheduled: Sequence[Agent],
        outcomes: Sequence[bool],
        restarted: tuple[str, ...],
        error_types: Mapping[str, str],
    ) -> None:
        """Record the agents that failed or finished during ``tick``."""
        for agent, ok in zip(scheduled, outcomes):
            if not ok:
                audit.record(
                    "agent.failed",
                    actor=agent.name,
                    outcome="error",
                    tick=tick,
                    error=error_types.get(agent.name),
                    restarted=agent.name in restarted,
                    restarts=agent.restarts,
                )
            elif agent.state is AgentState.DONE:
                audit.record("agent.done", actor=agent.name, tick=tick)

    def run(self, max_ticks: int = 100) -> list[TickReport]:
        """Run until the agents finish, go quiescent, or ``max_ticks`` is hit.

        Check :attr:`stop_reason` afterwards to tell those cases apart. With a
        checkpointer, the kernel is saved when this returns. At a finished or
        quiescent boundary, ``AsyncBackend`` gives abandoned async tasks a
        bounded chance to finish before that save.
        """
        if max_ticks < 0:
            raise ValueError("max_ticks must not be negative")
        reports: list[TickReport] = []
        self.stop_reason = StopReason.MAX_TICKS
        for _ in range(max_ticks):
            live = self._live_snapshot()
            if not live:
                self.stop_reason = StopReason.FINISHED
                break
            if self._is_quiescent(live):
                self.stop_reason = StopReason.QUIESCENT
                break
            # Reuse the snapshot just taken for the stop checks, unless step()
            # was overridden, replaced on this kernel or patched: then call it.
            if "step" not in vars(self) and type(self).step is _KERNEL_STEP:
                reports.append(self._step(live))
            else:
                reports.append(self.step())
        else:
            live = self._live_snapshot()
            if not live:
                self.stop_reason = StopReason.FINISHED
            elif self._is_quiescent(live):
                self.stop_reason = StopReason.QUIESCENT
        if (
            self.stop_reason in (StopReason.FINISHED, StopReason.QUIESCENT)
            and isinstance(self.backend, AsyncBackend)
        ):
            self.backend._progress_abandoned(self)
        if self._checkpointer is not None:
            self._checkpointer._after_run(self)
        return reports

    def checkpoint(self) -> None:
        """Save a checkpoint now, between ticks.

        The kernel does so by itself as it runs. Call this to also keep what
        happened since the last tick: mail sent from outside, approvals decided,
        agents registered.
        """
        if self._checkpointer is None:
            raise RuntimeError("this kernel has no checkpointer; pass Kernel(checkpoint=...)")
        self._checkpointer.save(self)

    def snapshot(self) -> Snapshot:
        """Capture the kernel as of the current tick boundary.

        Must be called between ticks — never from inside an agent's
        ``step()``, where agents are mid-execution and the picture would be
        inconsistent. A registered agent's deferred restart hook must also
        have completed.
        """
        with self._lock:
            running = [a.name for a in self._agents.values() if a.state is AgentState.RUNNING]
            abandoned = set()
            for worker_id, (worker, name) in tuple(self._abandoned_work.items()):
                if _abandoned_worker_is_running(worker):
                    abandoned.add(name)
                else:
                    del self._abandoned_work[worker_id]
            abandoned.update(
                agent.name
                for agent in self._agents.values()
                if _abandoned_is_running(agent)
            )
            if running:
                raise RuntimeError(
                    "cannot snapshot while agents are running: "
                    f"{', '.join(sorted(running))}"
                )
            if abandoned:
                raise SnapshotBusyError(
                    "cannot snapshot while agents are running: "
                    f"{', '.join(sorted(abandoned))}"
                )
            pending = [a.name for a in self._pending_restarts.values() if a._restart_pending]
            if pending:
                raise SnapshotBusyError(
                    "cannot snapshot while restart hooks are pending: "
                    f"{', '.join(sorted(pending))}"
                )
            records = tuple(
                AgentRecord(
                    name=agent.name,
                    # Placeholders keep reporting the kind they stood in for,
                    # so snapshots stay stable across repeated save/restore.
                    kind=(
                        agent.kind
                        if isinstance(agent, FinishedAgent)
                        else type(agent).__name__
                    ),
                    state=agent.state.value,
                    parent=agent.parent,
                    restarts=agent.restarts,
                    data=agent.save_state(),
                    lineage=agent.lineage,
                )
                for agent in self._agents.values()
            )
            mailboxes = {
                name: tuple(messages)
                for name, messages in self.bus.dump().items()
                if messages
            }
            return Snapshot(
                tick=self._tick,
                agents=records,
                mailboxes=mailboxes,
                approvals=tuple(
                    [
                        a._copy()
                        for name in self._agents
                        for a in self._approvals.get(name, ())
                    ]
                ),
                usage=self.usage,
            )

    @classmethod
    def restore(
        cls,
        snapshot: Snapshot,
        factories: dict[str, AgentFactory],
        max_workers: int = 1,
        backend: "ExecutionBackend | None" = None,
        *,
        policy: AccessPolicy | None = None,
        audit: "AuditLog | None" = None,
        metrics: "Metrics | None" = None,
        tracing: "Tracing | None" = None,
    ) -> "Kernel":
        """Rebuild a kernel from ``snapshot``.

        ``factories`` maps the ``kind`` recorded for each agent (its class
        name) to a callable building a bare agent of that kind for a given
        name. Behaviour cannot be serialized, so supplying it is the caller's
        job. A factory is required for every agent that is still alive; a
        missing one is an error rather than a silently dropped agent. Agents
        that had already finished are restored as
        :class:`~titoos.persistence.FinishedAgent` placeholders when no
        factory is given, since they can never run again.

        ``policy``, ``audit``, ``metrics`` and ``tracing`` are as for
        :class:`Kernel`; none of them is part of a snapshot. Restoring is recorded as one
        ``kernel.restored`` audit event rather than an event per agent.
        """
        live_kinds = {
            r.kind for r in snapshot.agents if AgentState(r.state) not in _FINISHED
        }
        missing = sorted(live_kinds - set(factories))
        if missing:
            raise KeyError(f"no factory for agent kind(s): {', '.join(missing)}")

        kernel = cls(max_workers=max_workers, backend=backend)
        if policy is not None:
            kernel.policy = policy
        audit = kernel.audit if audit is None else audit
        kernel.audit = None
        if tracing is not None:
            kernel.tracing = tracing
        kernel._tick = snapshot.tick
        for record in snapshot.agents:
            factory = factories.get(record.kind)
            if factory is None:
                agent: Agent = FinishedAgent(record.name, kind=record.kind)
            else:
                agent = factory(record.name)
            if agent.name != record.name:
                raise ValueError(
                    f"factory for {record.kind!r} built agent named "
                    f"{agent.name!r}, expected {record.name!r}"
                )
            agent.parent = record.parent
            agent.restarts = record.restarts
            agent.lineage = tuple(record.lineage)
            agent.load_state(dict(record.data))
            kernel.register(agent)
            # Set the lifecycle state after registration so a restored WAITING
            # agent is not scheduled until a message actually arrives.
            agent.state = AgentState(record.state)
        kernel.bus.load(
            {name: list(messages) for name, messages in snapshot.mailboxes.items()}
        )
        # Mailbox load replaces the registry wholesale, so re-add empty
        # mailboxes for live agents that had no pending messages. Finished
        # agents stay without one, exactly as when they were reclaimed.
        for agent in kernel.agents:
            if agent.is_alive:
                kernel.bus.register(agent.name)
            elif not kernel.bus.pending(agent.name):
                kernel.bus.unregister(agent.name)
        for approval in snapshot.approvals:
            if approval.agent not in kernel._agents:
                raise ValueError(f"approval {approval.id!r} is for an unknown agent")
            kernel._approvals.setdefault(approval.agent, []).append(approval._copy())
        kernel._usage = {agent: dict(models) for agent, models in snapshot.usage.items()}
        # Bound last: a registry tied to a kernel that failed to restore could
        # never be given to another one.
        if metrics is not None:
            kernel._bind_metrics(metrics)
        kernel.audit = audit
        if audit is not None:
            audit.record(
                "kernel.restored",
                actor="operator",
                tick=snapshot.tick,
                agents=len(snapshot.agents),
            )
        return kernel

    @classmethod
    def resume(
        cls,
        checkpointer: "Checkpointer",
        factories: dict[str, AgentFactory],
        *,
        setup: "Callable[[Kernel], object] | None" = None,
        max_workers: int = 1,
        backend: "ExecutionBackend | None" = None,
        policy: AccessPolicy | None = None,
        audit: "AuditLog | None" = None,
        metrics: "Metrics | None" = None,
        tracing: "Tracing | None" = None,
    ) -> "Kernel":
        """Carry on from the newest checkpoint, or start afresh if there is none.

        ``setup`` is given the new kernel to register the first agents, and
        only called when there is no checkpoint. Everything that is not part
        of a snapshot, such as integrations, has to be set up either way.
        ``checkpointer`` goes on saving the kernel returned; the other
        arguments are as for :meth:`restore`.
        """
        snapshot = checkpointer.load()
        if snapshot is None:
            checkpointer._check_fresh()
            kernel = cls(max_workers=max_workers, backend=backend)
            if policy is not None:
                kernel.policy = policy
            if audit is not None:
                kernel.audit = audit
            if tracing is not None:
                kernel.tracing = tracing
            if metrics is not None:
                kernel._bind_metrics(metrics)
            kernel._checkpointer = checkpointer
            if setup is not None:
                setup(kernel)
            return kernel
        kernel = cls.restore(
            snapshot,
            factories,
            max_workers=max_workers,
            backend=backend,
            policy=policy,
            audit=audit,
            metrics=metrics,
            tracing=tracing,
        )
        checkpointer._resumed_from(snapshot.tick)
        kernel._checkpointer = checkpointer
        return kernel

    def shutdown(self, wait: bool = True) -> None:
        """Release resources held by the backend, integrations, and adapters.

        Integrations are always closed after the workers of the backend have
        finished: a step still inside ``ctx.call()`` would otherwise race with
        a driver closing under it. With ``wait=False`` the caller returns
        immediately and that wait-then-close happens on a background thread,
        whose handle is :attr:`shutdown_thread` for anyone that needs to join.
        A second ``wait=False`` call while that thread is still running is a
        no-op rather than a second concurrent close.
        """
        if wait:
            with self._lock:
                pending, self.shutdown_thread = self.shutdown_thread, None
            if pending is not None and pending.is_alive():
                # The deferred shutdown does the whole job; waiting for it is
                # the wait the caller asked for, and closing again on top of
                # it would close drivers twice.
                pending.join()
                return
            try:
                self.backend.shutdown(wait=True)
            except BaseException:
                self._close_resources(suppress_errors=True)
                raise
            else:
                self._close_resources()
            return
        with self._lock:
            pending = self.shutdown_thread
            if pending is not None and pending.is_alive():
                return
            thread = threading.Thread(
                target=self._shutdown_blocking,
                name=f"titoos-shutdown-{id(self):x}",
                daemon=True,
            )
            self.shutdown_thread = thread
            thread.start()

    def _shutdown_blocking(self) -> None:
        try:
            self.backend.shutdown(wait=True)
        except BaseException:
            self._close_resources(suppress_errors=True)
            raise
        else:
            self._close_resources()

    def _close_resources(self, *, suppress_errors: bool = False) -> None:
        if suppress_errors:
            for close in (self.integrations.close, self._close_platform_adapters):
                try:
                    close()
                except BaseException:
                    _logger.exception("failed to close kernel resources")
            return
        try:
            self.integrations.close()
        except BaseException:
            try:
                self._close_platform_adapters()
            except Exception:
                _logger.exception("failed to close platform adapters")
            raise
        self._close_platform_adapters()

    def _close_platform_adapters(self) -> None:
        """Close shared adapters once per shutdown and raise after all attempts."""
        with self._lock:
            adapters: dict[int, object] = {}
            for agent in self._agents.values():
                adapter = getattr(agent, "adapter", None)
                adapter_id = id(adapter)
                if (
                    callable(getattr(adapter, "close", None))
                    and adapter_id not in adapters
                ):
                    adapters[adapter_id] = adapter
        errors: list[Exception] = []
        for adapter in adapters.values():
            try:
                adapter.close()
            except Exception as exc:
                errors.append(exc)
                _logger.exception("failed to close platform adapter %r", adapter)
        if errors:
            raise _PlatformAdapterCloseError(errors) from errors[0]

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        with self._lock:
            total = len(self._agents)
            live = sum(1 for agent in self._agents.values() if agent.is_alive)
        return (
            f"<Kernel tick={self._tick} agents={live}/{total} live "
            f"backend={type(self.backend).__name__} "
            f"stop_reason={self.stop_reason.value if self.stop_reason else None}>"
        )

    def __enter__(self) -> "Kernel":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.shutdown()


#: The original Kernel.step, so run() can tell when it has been overridden,
#: replaced or patched.
_KERNEL_STEP = Kernel.step


def _validate_step_timeout(timeout: float) -> None:
    if not 0 < timeout <= threading.TIMEOUT_MAX:
        raise ValueError(
            f"step_timeout must be positive and at most {threading.TIMEOUT_MAX:g}, "
            "or None for no limit"
        )


def _timed_out(agent: Agent, timeout: float) -> str:
    return f"agent {agent.name!r} exceeded its step_timeout of {timeout:g} s"


async def _in_own_thread(fn: Callable[..., Any], *args: Any) -> Any:
    """Like :func:`asyncio.to_thread`, but never waits for a free worker.

    The loop's default executor is shared with agents' own code, which can
    leave all its workers blocked; a step's deadline must not depend on it.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[tuple[Any, BaseException | None]] = loop.create_future()
    context = contextvars.copy_context()

    def deliver(outcome: tuple[Any, BaseException | None]) -> None:
        if not future.done():
            future.set_result(outcome)

    def target() -> None:
        try:
            outcome = (context.run(fn, *args), None)
        except BaseException as exc:  # noqa: BLE001 - raised again by the awaiter
            outcome = (None, exc)
        with contextlib.suppress(RuntimeError):  # the loop has been closed
            loop.call_soon_threadsafe(deliver, outcome)

    threading.Thread(target=target, name="titoos-step-wait", daemon=True).start()
    result, error = await future
    if error is not None:
        try:
            raise error
        finally:
            error = None  # break the cycle through this frame
    return result


def _abandoned_is_running(agent: Agent) -> bool:
    return _abandoned_worker_is_running(agent._abandoned)


def _abandoned_worker_is_running(worker: Any) -> bool:
    return (
        isinstance(worker, threading.Thread) and worker.is_alive()
    ) or (
        isinstance(worker, asyncio.Task) and not worker.done()
    )


def _check_abandoned(agent: Agent) -> None:
    if _abandoned_is_running(agent):
        raise StepTimeout(
            f"agent {agent.name!r} could not step: "
            "an earlier step that timed out is still running"
        )
    agent._abandoned = None


def _still_running(agent: Agent, timeout: float) -> str:
    return (
        f"agent {agent.name!r} could not step within its step_timeout of {timeout:g} s: "
        "an earlier step that timed out is still running"
    )


def _refusal(
    policy: AccessPolicy, agent: Agent, integration: str, operation: str
) -> tuple[str, str] | None:
    """Why ``policy`` refuses the call and whose permissions refused it, if it does.

    A spawned agent needs its own permission and that of each ancestor in its
    spawn lineage, so it never holds more than the agents that created it.
    """
    call = f"{integration}:{operation}"
    if not policy.allows(agent.name, integration, operation):
        return f"agent {agent.name!r} is not allowed to call {call}", agent.name
    for depth, ancestor in enumerate(agent.lineage):
        if not policy.allows(ancestor, integration, operation):
            how = "was spawned by" if depth == 0 else "descends from"
            return (
                f"agent {agent.name!r} is not allowed to call {call}: "
                f"it {how} {ancestor!r}, which is not"
            ), ancestor
    return None
