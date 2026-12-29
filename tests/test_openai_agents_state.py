"""Snapshot state tests for the OpenAI Agents adapter, without the SDK."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from titoos import Kernel
from titoos.platforms.openai_agents import OpenAIAgentsAdapter


def _adapter(monkeypatch):
    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=object()),
    )
    return OpenAIAgentsAdapter(object())


def test_snapshot_state_is_scoped_to_each_openai_agent(monkeypatch):
    adapter = _adapter(monkeypatch)
    adapter._history.update({"alpha": ["alpha conversation"], "beta": ["beta conversation"]})
    kernel = Kernel()
    kernel.register(adapter.agent("alpha"))
    kernel.register(adapter.agent("beta"))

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
    adapter._history.update({"alpha": ["alpha conversation"], "beta": ["beta conversation"]})
    kernel = Kernel()
    kernel.register(adapter.agent("alpha"))
    kernel.register(adapter.agent("beta"))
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
    adapter._history.update({"alpha": ["alpha conversation"], "beta": ["beta conversation"]})
    kernel = Kernel()
    kernel.register(adapter.agent("alpha"))
    kernel.register(adapter.agent("beta"))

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
