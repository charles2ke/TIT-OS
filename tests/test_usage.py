"""Token and cost accounting."""

from __future__ import annotations

import pytest

from titoos import FunctionAgent, Kernel, Metrics, Snapshot, Usage


def spend(ctx):
    ctx.record_usage("big", input_tokens=10, output_tokens=5, cost=0.25)
    ctx.record_usage("small", input_tokens=1)
    if ctx.agent.name == "fails":
        raise RuntimeError("after spending")


def test_usage_adds_up_per_agent_and_model_even_if_the_step_fails():
    metrics = Metrics()
    kernel = Kernel(max_workers=2, metrics=metrics)
    kernel.spawn("works", spend)
    kernel.spawn("fails", spend)
    with kernel:
        kernel.run(2)
    assert kernel.usage == {
        "works": {"big": Usage(2, 20, 10, 0.5), "small": Usage(2, 2, 0)},
        "fails": {"big": Usage(1, 10, 5, 0.25), "small": Usage(1, 1, 0)},
    }
    text = metrics.render()
    assert 'titoos_model_input_tokens_total{agent="works",model="big"} 20' in text
    assert 'titoos_model_output_tokens_total{agent="works",model="big"} 10' in text
    assert 'titoos_model_calls_total{agent="fails",model="small"} 1' in text
    assert 'titoos_model_cost_total{agent="works",model="big"} 0.5' in text
    assert "# TYPE titoos_model_cost_total counter" in text


def test_usage_survives_a_snapshot():
    kernel = Kernel()
    kernel.spawn("a", spend)
    kernel.step()
    snapshot = Snapshot.from_json(kernel.snapshot().to_json(key=b"k" * 32), key=b"k" * 32)
    restored = Kernel.restore(snapshot, {"FunctionAgent": lambda n: FunctionAgent(n, spend)})
    restored.step()
    assert restored.usage["a"]["big"] == Usage(2, 20, 10, 0.5)


@pytest.mark.parametrize(
    "bad",
    [{"input_tokens": -1}, {"output_tokens": 1.5}, {"cost": float("nan")}, {"cost": -1}],
)
def test_nonsense_is_refused(bad):
    kernel = Kernel()
    kernel.spawn("a", lambda ctx: ctx.record_usage("m", **bad))
    kernel.step()
    assert isinstance(kernel.errors[0][1], ValueError)
    assert kernel.usage == {}
