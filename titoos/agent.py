"""Agent primitives: the base :class:`Agent` and its execution context."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Mapping

from .approvals import Approval, _make_request
from .bus import MailboxOverflow
from .integrations.base import IntegrationProxy
from .message import BROADCAST, Message, _make_message
from .usage import Usage

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .bus import _Outbox
    from .kernel import Kernel


class RestartPolicy(str, Enum):
    """What the kernel does when an agent raises out of :meth:`Agent.step`."""

    #: Leave the agent FAILED. The default, and the historical behaviour.
    NEVER = "never"
    #: Reset the agent to READY and run it again, up to ``max_restarts``.
    ON_FAILURE = "on_failure"


class AgentState(str, Enum):
    """Lifecycle state of an agent inside the kernel."""

    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    DONE = "done"
    FAILED = "failed"


#: States in which an agent may still run. A tuple rather than a set: the
#: membership test then succeeds on identity without hashing the enum member.
_LIVE_STATES = (AgentState.READY, AgentState.RUNNING, AgentState.WAITING)


class StepTimeout(TimeoutError):
    """A step ran longer than its agent's :attr:`Agent.step_timeout`.

    Also raised inside the overrunning step, which cannot be interrupted, once
    it next uses its context.
    """


class _StepGuard:
    """Settles whether a step with a time limit finished or timed out."""

    __slots__ = ("_finished", "_lock", "_message", "_revoked")

    def __init__(self, message: str) -> None:
        self._lock = threading.Lock()
        self._message = message
        self._finished = False
        self._revoked = False

    def finish(self) -> None:
        with self._lock:
            self._finished = True

    def revoke(self) -> bool:
        """Cut the step off from the kernel; ``False`` if it finished first."""
        with self._lock:
            if self._finished:
                return False
            self._revoked = True
            return True

    def check(self) -> None:
        with self._lock:
            self._check_locked()

    def _check_locked(self) -> None:
        if self._revoked:
            raise StepTimeout(self._message)

    def run_if_active(self, action: Callable[[], Any]) -> Any:
        """Run one short kernel mutation only if revocation has not won."""
        with self._lock:
            self._check_locked()
            return action()

    def set_state(self, agent: "Agent", state: AgentState) -> None:
        # Under the lock, so a late call cannot overwrite the FAILED state.
        with self._lock:
            self._check_locked()
            agent.state = state


@dataclass
class Context:
    """Everything an agent needs during a single scheduling tick."""

    kernel: "Kernel"
    agent: "Agent"
    tick: int
    inbox: list[Message] = field(default_factory=list)
    #: Set by the kernel for the duration of a tick: where :meth:`send` and
    #: :meth:`broadcast` hold messages until the tick barrier.
    _outbox: "_Outbox | None" = field(default=None, init=False, repr=False, compare=False)
    #: Set by the kernel if the step has a time limit.
    _guard: "_StepGuard | None" = field(default=None, init=False, repr=False, compare=False)
    _platform_session: dict[str, Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._platform_session = getattr(self.agent, "_platform_session", None)

    def send(self, to: str, payload: Any = None, **metadata: Any) -> Message:
        """Send ``payload`` to the agent named ``to``; it arrives next tick.

        Messages sent during a tick are delivered at the barrier, sender by
        sender in registration order and in the order each agent sent them, so
        the order of a mailbox is the same with any backend. The recipient may
        be an agent that another one spawns in the same tick. If there is no
        such agent at the barrier, or its mailbox is full
        (:attr:`Agent.max_mailbox`), the sender fails there, as if its step
        had raised, and the message is kept in :attr:`Kernel.dead_letters
        <titoos.kernel.Kernel.dead_letters>`. Outside a tick the message is
        delivered at once, and those errors are raised here.
        """
        self._check()
        message = _make_message(self.agent.name, to, payload, metadata)
        bus = self.kernel.bus
        outbox = self._outbox
        if outbox is None:
            if self._guard is None:
                bus.send(message)
            else:
                bus._send_guarded(message, self._guard)
            return message
        recipient = bus._stage_mailbox(to)
        self._check()
        if not outbox.stage(message, recipient, self._guard):
            self._check()
            if self._guard is None:
                bus.send(message)
            else:
                bus._send_guarded(message, self._guard)
        return message

    def broadcast(self, payload: Any = None, **metadata: Any) -> Message:
        """Send ``payload`` to every other agent, arriving next tick.

        Recipients are fixed at the tick barrier, so the broadcast also
        reaches agents spawned during the same tick.
        """
        return self.send(BROADCAST, payload, **metadata)

    def spawn(self, agent: "Agent") -> "Agent":
        """Register ``agent`` as a child of the running agent.

        The child is supervised by its parent: if it fails and exhausts its
        restarts, the parent is notified (see :meth:`Kernel.register`). Under
        an :class:`~titoos.policy.AccessPolicy` the child may only make the
        integration calls that the running agent may make too.
        """
        self._check()
        return self.kernel._spawn(self.agent, agent, self._guard)

    def children(self) -> tuple["Agent", ...]:
        """The agents spawned by the running agent that still exist."""
        return self.kernel.children_of(self.agent.name)

    def call(self, integration: str, operation: str, /, *args: Any, **kwargs: Any) -> Any:
        """Invoke ``operation`` on the installed integration ``integration``.

        This is how an agent touches the world outside the kernel: HTTP, the
        filesystem, a subprocess, the clock. The call happens inside the
        running step, so it stays inside the tick barrier like any other work.
        Unknown integrations and operations raise
        :class:`~titoos.integrations.base.IntegrationError`, and calls the
        kernel's access policy refuses raise its subclass
        :class:`~titoos.policy.AccessDenied`.
        """
        self._check()
        return self.kernel._call_integration(self.agent, integration, operation, args, kwargs)

    def integration(self, name: str) -> "IntegrationProxy":
        """A restricted handle on the installed integration named ``name``.

        The handle exposes only the operations the integration advertises, as
        methods, so ``ctx.integration("http").get(url)`` is another spelling of
        ``ctx.call("http", "get", url)`` and nothing more: an agent cannot
        reach an unadvertised method or close a resource other agents share.
        """
        return IntegrationProxy(self.kernel.integrations.get(name), partial(self.call, name))

    def request_approval(
        self, key: str, summary: str = "", details: Mapping[str, Any] | None = None
    ) -> Approval:
        """Pause until somebody approves or denies ``key``; true if approved.

        The step ends here: what it sent so far is discarded, and the agent
        stays paused, whatever mail arrives, until :meth:`Kernel.approve
        <titoos.kernel.Kernel.approve>` or :meth:`Kernel.deny
        <titoos.kernel.Kernel.deny>`. Then the step runs again *from the
        start* with the same inbox, and this call returns the decision. Ask
        before doing anything that must not happen twice: integration calls,
        spawned agents and changes to the agent itself are not undone.

        A decision counts only for the same ``key``, ``summary`` and
        ``details``, and only until the step completes; anything else is asked
        anew. ``details`` must be JSON-able. A step may ask for several
        approvals, each under its own key. Call this from the step itself, not
        from a thread or task it started.
        """
        self._check()
        if self._outbox is None or self._outbox.closed:
            raise RuntimeError("approval can only be requested during a step")
        return self.kernel._request_approval(
            _make_request(self.agent.name, key, summary, details, self.tick)
        )

    def record_usage(
        self, model: str, *, input_tokens: int = 0, output_tokens: int = 0, cost: float = 0.0
    ) -> None:
        """Account for one call this agent made to ``model``.

        Counts even if the step fails or times out, since the tokens are spent.
        See :attr:`Kernel.usage <titoos.kernel.Kernel.usage>`.
        """
        self.kernel._record_usage(
            self.agent.name, model, Usage(1, input_tokens, output_tokens, cost)
        )

    def wait(self) -> None:
        """Block the agent until a message arrives.

        The agent stays alive but is skipped on subsequent ticks until its
        mailbox is non-empty, so an idle agent costs neither a scheduler slot
        nor a worker thread. Calling :meth:`exit` afterwards still ends it.
        """
        self._set_state(AgentState.WAITING)

    def exit(self) -> None:
        """Mark the running agent as finished; it will not be scheduled again."""
        self._set_state(AgentState.DONE)

    def _set_state(self, state: AgentState) -> None:
        if self._guard is None:
            self.agent.state = state
        else:
            self._guard.set_state(self.agent, state)

    def _check(self) -> None:
        if self._guard is not None:
            self._guard.check()


class Agent:
    """Base class for every unit of work scheduled by the kernel."""

    #: How the kernel reacts when this agent raises. Override per subclass or
    #: per instance.
    restart_policy: "RestartPolicy" = RestartPolicy.NEVER
    #: Maximum number of restarts before the failure becomes permanent.
    max_restarts: int = 3
    #: Names of the agents that spawned this one at runtime, nearest first;
    #: empty for agents the application registered itself. Set by
    #: :meth:`Context.spawn`.
    lineage: tuple[str, ...] = ()
    #: Seconds a step may take before the agent fails with
    #: :class:`StepTimeout`; ``None`` for no limit. Python cannot kill a
    #: thread, so an overrunning step keeps running in the background, cut off
    #: from the kernel, and a restarted agent waits for it before it steps
    #: again. A synchronous step with a limit runs in a thread of its own.
    step_timeout: float | None = None
    #: The most messages that may be pending for this agent; ``None`` for no
    #: limit. What the kernel itself puts back or sends is exempt.
    max_mailbox: int | None = None
    #: What happens to an agent whose message does not fit in this mailbox.
    mailbox_overflow: MailboxOverflow = MailboxOverflow.FAIL_SENDER
    #: The thread or asyncio task of a step that timed out, while it may run.
    _abandoned: Any = None

    def __init__(self, name: str) -> None:
        if not name:
            raise ValueError("agent name must be a non-empty string")
        self.name = name
        self.state = AgentState.READY
        #: Name of the agent that spawned this one, if any.
        self.parent: str | None = None
        #: How often the kernel has restarted this agent so far.
        self.restarts = 0
        self._restart_pending = False
        self._restart_in_progress = False

    def on_restart(self) -> None:
        """Hook called before a restarted agent's next step.

        Override to reset any internal state the failed step may have left
        inconsistent. A timed-out step must finish before the hook runs. The
        default does nothing.
        """

    @property
    def is_alive(self) -> bool:
        """True while the agent may still run; waiting agents are alive."""
        return self.state in _LIVE_STATES

    def step(self, ctx: Context) -> None:
        """Perform one unit of work. Subclasses must override this.

        May also be declared ``async def``; such agents require the asyncio
        execution backend.
        """
        raise NotImplementedError

    def save_state(self) -> dict[str, Any]:
        """Return this agent's durable state as a plain, serializable dict.

        The default saves nothing: an agent is restored with its lifecycle
        state and supervision counters, but no internal attributes. Override
        together with :meth:`load_state` to persist real work.
        """
        return {}

    def load_state(self, data: dict[str, Any]) -> None:
        """Restore the state previously returned by :meth:`save_state`."""

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{type(self).__name__} {self.name} {self.state.value}>"


class FunctionAgent(Agent):
    """Adapts a plain callable ``fn(ctx)`` into an :class:`Agent`.

    The callable may be ``async def``; the coroutine is returned so the
    asyncio backend can await it rather than dropping it on the floor.
    """

    def __init__(self, name: str, fn: Callable[[Context], Any]) -> None:
        super().__init__(name)
        self._fn = fn

    @property
    def wrapped(self) -> Callable[[Context], Any]:
        """The callable this agent adapts."""
        return self._fn

    def step(self, ctx: Context) -> Any:
        return self._fn(ctx)
