"""Snapshot state tests for the OpenAI Agents adapter, without the SDK."""

from __future__ import annotations

from dataclasses import replace
import asyncio
import threading
from types import SimpleNamespace

import pytest

from titoos import AsyncBackend, Context, Kernel
from titoos.platforms.openai_agents import OpenAIAgentsAdapter


def _adapter(monkeypatch):
    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=object()),
    )
    return OpenAIAgentsAdapter(object())


def test_snapshot_state_is_scoped_to_each_openai_agent(monkeypatch):
    adapter = _adapter(monkeypatch)
    kernel = Kernel()
    for name in ("alpha", "beta"):
        agent = adapter.agent(name)
        agent.load_state({"platform": {"history": [f"{name} conversation"]}})
        kernel.register(agent)

    snapshot = kernel.snapshot()
    records = {record.name: record for record in snapshot.agents}
    assert records["alpha"].data["platform"] == {"history": ["alpha conversation"]}
    assert records["beta"].data["platform"] == {"history": ["beta conversation"]}

    restored_adapter = _adapter(monkeypatch)

    def restore_agent(name):
        return restored_adapter.agent(name)

    Kernel.restore(snapshot, {"PlatformAgent": restore_agent})
    assert restored_adapter._history == {
        "alpha": ["alpha conversation"],
        "beta": ["beta conversation"],
    }


def test_default_agent_snapshot_does_not_iterate_other_agents(monkeypatch):
    class NonIterableHistory(dict):
        def items(self):
            raise AssertionError("all-agent history was copied")

    adapter = _adapter(monkeypatch)
    adapter._history = NonIterableHistory(
        {"alpha": ["alpha conversation"], "beta": ["beta conversation"]}
    )
    assert adapter.save_agent_state("alpha") == {"history": ["alpha conversation"]}


def test_restore_accepts_legacy_adapter_wide_openai_history(monkeypatch):
    adapter = _adapter(monkeypatch)
    kernel = Kernel()
    for name in ("alpha", "beta"):
        agent = adapter.agent(name)
        agent.load_state({"platform": {"history": [f"{name} conversation"]}})
        kernel.register(agent)
    snapshot = kernel.snapshot()
    legacy_history = {"alpha": ["alpha conversation"], "beta": ["beta conversation"]}
    legacy_snapshot = replace(
        snapshot,
        agents=tuple(
            replace(record, data={**record.data, "platform": {"history": legacy_history}})
            for record in snapshot.agents
        ),
    )

    restored_adapter = _adapter(monkeypatch)

    def restore_agent(name):
        return restored_adapter.agent(name)

    Kernel.restore(legacy_snapshot, {"PlatformAgent": restore_agent})
    assert restored_adapter._history == {
        "alpha": ["alpha conversation"],
        "beta": ["beta conversation"],
    }


def test_openai_state_overrides_keep_their_snapshot_hooks(monkeypatch):
    class ExtendedAdapter(OpenAIAgentsAdapter):
        def __init__(self):
            super().__init__(object())
            self.marker = "saved"

        def save_state(self):
            return {**super().save_state(), "marker": self.marker}

        def load_state(self, data):
            super().load_state(data)
            self.marker = data["marker"]

    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=object()),
    )
    adapter = ExtendedAdapter()
    kernel = Kernel()
    for name in ("alpha", "beta"):
        agent = adapter.agent(name)
        agent.load_state({"platform": {"history": [f"{name} conversation"], "marker": "saved"}})
        kernel.register(agent)

    snapshot = kernel.snapshot()
    assert all(record.data["platform"]["marker"] == "saved" for record in snapshot.agents)
    restored_adapter = ExtendedAdapter()
    restored_adapter.marker = "initial"

    def restore_agent(name):
        return restored_adapter.agent(name)

    Kernel.restore(snapshot, {"PlatformAgent": restore_agent})
    assert restored_adapter.marker == "saved"
    assert restored_adapter._history == {
        "alpha": ["alpha conversation"],
        "beta": ["beta conversation"],
    }


def test_reused_name_does_not_inherit_history_or_late_results(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    requests = []

    class Runner:
        @staticmethod
        def run_sync(agent, request, **kwargs):
            requests.append(list(request))
            if len(requests) == 1:
                started.set()
                release.wait(5)
            return SimpleNamespace(
                interruptions=[], final_output=None,
                to_input_list=lambda: [*request, {"role": "assistant", "content": "answer"}],
            )

    adapter = _adapter(monkeypatch)
    adapter._runner = Runner
    kernel = Kernel()
    original = kernel.register(adapter.agent("assistant", seed="old"))
    original.step_timeout = 0.05
    try:
        assert kernel.step().failed == ("assistant",)
        assert started.is_set()
        kernel.unregister("assistant")
        replacement = kernel.register(adapter.agent("assistant", seed="new"))
        assert kernel.step().ran == ("assistant",)
        release.set()
        original._abandoned.join(2)
        assert not original._abandoned.is_alive()
        kernel.bus.post("user", "assistant", "next")
        assert kernel.step().ran == ("assistant",)
        assert requests == [
            [{"role": "user", "content": "old"}],
            [{"role": "user", "content": "new"}],
            [
                {"role": "user", "content": "new"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "next"},
            ],
        ]
        assert replacement.save_state()["platform"]["history"] == [
            *requests[-1], {"role": "assistant", "content": "answer"}
        ]
    finally:
        release.set()
        if original._abandoned is not None:
            original._abandoned.join(2)
        kernel.shutdown()


def test_reregistering_same_agent_starts_new_conversation(monkeypatch):
    adapter = _adapter(monkeypatch)
    agent = adapter.agent("assistant")
    agent.load_state({"platform": {"history": ["old"]}})
    kernel = Kernel()
    kernel.register(agent)
    kernel.unregister("assistant")
    kernel.register(agent)
    assert agent.save_state()["platform"]["history"] == []


def test_old_context_cannot_write_into_reregistered_agent(monkeypatch):
    adapter = _adapter(monkeypatch)
    adapter._runner = SimpleNamespace(run_sync=lambda *args, **kwargs: SimpleNamespace(
        interruptions=[], final_output=None, to_input_list=lambda: ["old result"],
    ))
    agent = adapter.agent("assistant", seed="old")
    kernel = Kernel()
    kernel.register(agent)
    old_context = Context(kernel, agent, 1)
    kernel.unregister("assistant")
    kernel.register(agent)
    agent.step(old_context)
    assert agent.save_state()["platform"]["history"] == []
    assert agent.turns == 0


def test_restore_empty_history_over_existing_adapter_state(monkeypatch):
    adapter = _adapter(monkeypatch)
    adapter.load_state({"history": {"assistant": ["old"]}})
    agent = adapter.agent("assistant")
    agent.load_state({"platform": {}})
    kernel = Kernel()
    kernel.register(agent)
    assert kernel.snapshot().agents[0].data["platform"]["history"] == []


@pytest.mark.parametrize("load_first", [False, True])
def test_adapter_wide_load_and_save_follow_agent_history(monkeypatch, load_first):
    adapter = _adapter(monkeypatch)
    if load_first:
        adapter.load_state({"history": {"assistant": ["old"]}})
    agent = adapter.agent("assistant")
    if not load_first:
        adapter.load_state({"history": {"assistant": ["old"]}})
    assert agent.save_state()["platform"]["history"] == ["old"]
    assert adapter.save_state()["history"]["assistant"] == ["old"]
    kernel = Kernel()
    kernel.register(agent)
    kernel.unregister("assistant")
    kernel.register(adapter.agent("assistant"))
    assert adapter.save_state()["history"]["assistant"] == []


def test_async_replacement_does_not_inherit_history(monkeypatch):
    requests = []

    class Runner:
        @staticmethod
        async def run(agent, request, **kwargs):
            requests.append(list(request))
            await asyncio.sleep(0)
            return SimpleNamespace(
                interruptions=[], final_output=None,
                to_input_list=lambda: [*request, "answer"],
            )

    adapter = _adapter(monkeypatch)
    adapter._runner = Runner
    adapter.is_async = True
    with Kernel(backend=AsyncBackend()) as kernel:
        kernel.register(adapter.agent("assistant", seed="old"))
        kernel.step()
        kernel.unregister("assistant")
        kernel.register(adapter.agent("assistant", seed="new"))
        kernel.step()
    assert requests == [
        [{"role": "user", "content": "old"}],
        [{"role": "user", "content": "new"}],
    ]
