"""OpenTelemetry tracing: a span per tick, agent step and integration call.

::

    kernel = Kernel(tracing=Tracing())

Needs the ``opentelemetry-api`` package. Where spans go is up to the
application's OpenTelemetry setup, for example to a collector over OTLP. The
span of a step is current while the agent runs, so spans from instrumented
libraries and the agent's own spans become its children.

Spans carry names and outcomes, never payloads, call arguments, results or
exception messages, like the audit trail.
"""

from __future__ import annotations

import contextlib
import threading
from time import time_ns
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

from .policy import AccessDenied

if TYPE_CHECKING:  # pragma: no cover - typing only
    from opentelemetry.trace import Span, Tracer, TracerProvider


class Tracing:
    """Emits a kernel's spans through ``provider``, by default the global one.

    Give each kernel its own instance; they may share a provider.
    """

    def __init__(self, provider: "TracerProvider | None" = None) -> None:
        try:
            from opentelemetry import trace
        except ImportError as exc:
            raise ImportError(
                "tracing needs the 'opentelemetry-api' package; install it "
                'with: pip install "titoos[otel]"'
            ) from exc
        from . import __version__

        self._trace = trace
        self._tracer: Tracer = trace.get_tracer("titoos", __version__, provider)
        self._lock = threading.Lock()
        self._tick: Span | None = None
        #: The span of each step of this tick and when the step ended, by agent.
        self._steps: dict[str, tuple[Span, int]] = {}

    @contextlib.contextmanager
    def _tick_span(self, tick: int) -> Iterator[None]:
        span = self._tracer.start_span("titoos.tick", attributes={"titoos.tick": tick})
        self._tick = span
        try:
            with self._current(span):
                yield
        except BaseException as exc:
            self._fail(span, type(exc).__name__)
            raise
        finally:
            with self._lock:
                steps, self._steps = self._steps, {}
            # Left over only if the backend itself raised.
            for step, ended in steps.values():
                step.end(ended)
            self._tick = None
            span.end()

    @contextlib.contextmanager
    def _step_span(self, agent: str, tick: int) -> Iterator[None]:
        span = self._start_step(agent, tick)
        try:
            with self._current(span):
                yield
        finally:
            # Ended at the barrier, which can still turn success into failure.
            with self._lock:
                self._steps[agent] = (span, time_ns())

    def _start_step(self, agent: str, tick: int) -> "Span":
        parent = self._tick
        return self._tracer.start_span(
            "titoos.agent.step",
            context=None if parent is None else self._trace.set_span_in_context(parent),
            attributes={"titoos.agent.name": agent, "titoos.tick": tick},
        )

    def _finish_steps(
        self,
        tick: int,
        outcomes: Sequence[tuple[str, str]],
        restarted: Sequence[str],
        error_types: Mapping[str, str],
    ) -> None:
        """End the steps of ``tick`` with their final ``(agent, outcome)``."""
        failed = 0
        for agent, outcome in outcomes:
            with self._lock:
                entry = self._steps.pop(agent, None)
            # An agent the backend failed without running it has no span yet.
            span, ended = entry or (self._start_step(agent, tick), time_ns())
            span.set_attribute("titoos.outcome", outcome)
            if outcome == "failed":
                failed += 1
                span.set_attribute("titoos.agent.restarted", agent in restarted)
                self._fail(span, error_types.get(agent))
            span.end(ended)
        if self._tick is not None:
            self._tick.set_attribute("titoos.agents.ran", len(outcomes))
            self._tick.set_attribute("titoos.agents.failed", failed)

    @contextlib.contextmanager
    def _call_span(
        self, agent: str, integration: str, operation: str, tick: int
    ) -> Iterator[None]:
        span = self._tracer.start_span(
            "titoos.integration.call",
            attributes={
                "titoos.agent.name": agent,
                "titoos.integration.name": integration,
                "titoos.integration.operation": operation,
                "titoos.tick": tick,
            },
        )
        outcome = "ok"
        try:
            with self._current(span):
                yield
        except BaseException as exc:
            outcome = "denied" if isinstance(exc, AccessDenied) else "error"
            self._fail(span, type(exc).__name__)
            raise
        finally:
            span.set_attribute("titoos.outcome", outcome)
            span.end()

    def _current(self, span: "Span") -> Any:
        # OpenTelemetry would record the exception with its message, which may
        # quote user data; _fail() records the type only.
        return self._trace.use_span(
            span, end_on_exit=False, record_exception=False, set_status_on_exception=False
        )

    def _fail(self, span: "Span", error_type: str | None) -> None:
        span.set_status(self._trace.Status(self._trace.StatusCode.ERROR))
        if error_type is not None:
            span.set_attribute("error.type", error_type)
