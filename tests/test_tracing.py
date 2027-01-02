"""OpenTelemetry spans."""

from __future__ import annotations

import pytest

from titoos import (
    AccessPolicy,
    AsyncBackend,
    ClockIntegration,
    Kernel,
    RestartPolicy,
    SerialBackend,
    ThreadBackend,
    Tracing,
)

pytest.importorskip("opentelemetry.sdk")
from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)


@pytest.fixture
def exporter():
    return InMemorySpanExporter()


@pytest.fixture
def tracing(exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return Tracing(provider)


def by_agent(exporter, name):
    return {
        s.attributes["titoos.agent.name"]: s
        for s in exporter.get_finished_spans()
        if s.name == name
    }


@pytest.mark.parametrize("timeout", [None, 5])
@pytest.mark.parametrize("backend", [SerialBackend, lambda: ThreadBackend(4), AsyncBackend])
def test_spans_nest_tick_step_call(backend, timeout, exporter, tracing):
    def caller(ctx):
        ctx.call("clock", "now")
        current.append(trace.get_current_span().get_span_context().span_id)

    current = []
    with Kernel(backend=backend(), tracing=tracing) as kernel:
        kernel.install(ClockIntegration())
        for name in "ab":
            kernel.spawn(name, caller).step_timeout = timeout
        kernel.step()
        kernel.step()
    spans = exporter.get_finished_spans()
    assert len(spans) == 2 * (1 + 2 + 2)
    ids = {s.context.span_id: s for s in spans}
    for span in spans:
        assert span.attributes["titoos.tick"] in (1, 2)
        if span.name == "titoos.tick":
            assert span.parent is None
            assert span.attributes["titoos.agents.ran"] == 2
            continue
        parent = ids[span.parent.span_id]
        assert parent.attributes["titoos.tick"] == span.attributes["titoos.tick"]
        assert span.attributes["titoos.outcome"] == "ok"
        if span.name == "titoos.integration.call":
            assert parent.name == "titoos.agent.step"
            assert parent.attributes["titoos.agent.name"] == span.attributes["titoos.agent.name"]
            assert span.attributes["titoos.integration.operation"] == "now"
        else:
            assert parent.name == "titoos.tick"
    assert set(current) == {s.context.span_id for s in spans if s.name == "titoos.agent.step"}


def test_failures_are_marked_by_type_and_leak_nothing(exporter, tracing):
    def crash(ctx):
        raise ValueError("secret")

    def denied(ctx):
        ctx.call("clock", "sleep", "secret")

    kernel = Kernel(tracing=tracing, policy=AccessPolicy({}))
    kernel.install(ClockIntegration())
    kernel.spawn("crash", crash).restart_policy = RestartPolicy.ON_FAILURE
    kernel.spawn("denied", denied)
    kernel.spawn("lost", lambda ctx: ctx.send("nobody", "secret"))
    kernel.spawn("asks", lambda ctx: ctx.request_approval("go", "secret"))
    kernel.step()
    steps = by_agent(exporter, "titoos.agent.step")
    outcomes = {name: s.attributes["titoos.outcome"] for name, s in steps.items()}
    assert outcomes == {"crash": "failed", "denied": "failed", "lost": "failed", "asks": "paused"}
    assert steps["crash"].attributes["titoos.agent.restarted"] is True
    assert steps["crash"].attributes["error.type"] == "ValueError"
    # Found out at the barrier, after the step itself had returned.
    assert steps["lost"].attributes["error.type"] == "KeyError"
    assert steps["crash"].status.status_code is trace.StatusCode.ERROR
    assert steps["asks"].status.status_code is trace.StatusCode.UNSET
    call = by_agent(exporter, "titoos.integration.call")["denied"]
    assert call.attributes["titoos.outcome"] == "denied"
    assert "secret" not in "".join(s.to_json() for s in exporter.get_finished_spans())


def test_a_backend_that_raises_leaves_no_span_open(exporter, tracing):
    async def step(ctx):
        pass

    kernel = Kernel(tracing=tracing)
    kernel.spawn("a", step)
    with pytest.raises(TypeError):
        kernel.step()
    (span,) = exporter.get_finished_spans()
    assert (span.name, span.attributes["error.type"]) == ("titoos.tick", "TypeError")


def test_without_opentelemetry_the_error_says_what_to_install(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    with pytest.raises(ImportError, match=r"titoos\[otel\]"):
        Tracing()
