"""The LangGraph, OpenAI Agents SDK and CrewAI adapters, against the real SDKs.

Each test is skipped unless its SDK is installed. Models are fakes, so nothing
needs a key or the network.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from titoos import AsyncBackend, Kernel, Snapshot, Usage
from titoos.platforms import PlatformError, available_platforms, create_platform


def talk(kernel, *payloads):
    """Send each payload from ``user`` in a run of its own; the replies."""
    replies = []
    kernel.spawn("user", lambda ctx: (replies.extend(m.payload for m in ctx.inbox), ctx.wait()))
    for payload in payloads:
        kernel.bus.post("user", "assistant", payload)
        kernel.run()
        assert not kernel.errors, kernel.errors
    return replies


def test_the_adapters_are_published_without_importing_an_sdk():
    assert {"a2a", "crewai", "langgraph", "openai-agents"} <= set(available_platforms())


@pytest.mark.parametrize("name", ["crewai", "langgraph"])
def test_something_that_is_not_from_the_framework_is_refused(name):
    with pytest.raises(TypeError):
        create_platform(name, object())


# --- LangGraph -------------------------------------------------------------


def langgraph_graph(node, **compile_options):
    pytest.importorskip("langgraph")
    from langgraph.graph import END, START, MessagesState, StateGraph

    graph = StateGraph(MessagesState)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    return graph.compile(**compile_options)


def count_messages(state):
    from langchain_core.messages import AIMessage

    return {
        "messages": [
            AIMessage(
                f"{len(state['messages'])}:{state['messages'][-1].content}",
                usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
                response_metadata={"model_name": "fake-model"},
            )
        ]
    }


def test_langgraph_answers_and_reports_usage():
    kernel = Kernel()
    adapter = create_platform("langgraph", langgraph_graph(count_messages))
    kernel.register(adapter.agent("assistant"))
    assert talk(kernel, "hi", "again") == ["1:hi", "1:again"]
    assert kernel.usage == {"assistant": {"fake-model": Usage(2, 6, 4)}}


def test_langgraph_remembers_with_a_checkpointer_and_counts_each_turn_once():
    graph = langgraph_graph(count_messages, checkpointer=_memory_saver())
    kernel = Kernel()
    kernel.register(create_platform("langgraph", graph).agent("assistant"))
    assert talk(kernel, "hi", "again") == ["1:hi", "3:again"]
    assert kernel.usage == {"assistant": {"fake-model": Usage(2, 6, 4)}}


def _memory_saver():
    pytest.importorskip("langgraph")
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()


def test_langgraph_async():
    async def node(state):
        await asyncio.sleep(0)
        return count_messages(state)

    adapter = create_platform("langgraph", langgraph_graph(node), is_async=True)
    with Kernel(backend=AsyncBackend()) as kernel:
        kernel.register(adapter.agent("assistant"))
        assert talk(kernel, "hi") == ["1:hi"]


def test_langgraph_interrupt_is_an_error_not_an_answer():
    def node(state):
        from langgraph.types import interrupt

        interrupt("sure?")

    graph = langgraph_graph(node, checkpointer=_memory_saver())
    kernel = Kernel()
    kernel.register(create_platform("langgraph", graph).agent("assistant", reply_to="assistant"))
    kernel.bus.post("user", "assistant", "hi")
    kernel.run()
    assert isinstance(kernel.errors[0][1], PlatformError)
    assert "request_approval" in str(kernel.errors[0][1])


# --- OpenAI Agents SDK -----------------------------------------------------


def openai_agent(**options):
    agents = pytest.importorskip("agents")
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    agents.set_tracing_disabled(True)

    class FakeModel(agents.Model):
        model = "fake-model"

        async def get_response(self, system_instructions, input, *args, **kwargs):
            last = input if isinstance(input, str) else input[-1]["content"]
            text = options.get("answer") or f"{len(input)}:{last}"
            return agents.ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id="m",
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[ResponseOutputText(text=text, type="output_text", annotations=[])],
                    )
                ],
                usage=agents.Usage(requests=1, input_tokens=3, output_tokens=2, total_tokens=5),
                response_id=None,
            )

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError

    return agents.Agent(
        name="helper", model=FakeModel(), output_type=options.get("output_type")
    )


def test_openai_agents_remembers_and_reports_usage_and_survives_a_snapshot():
    sdk_agent = openai_agent()
    kernel = Kernel()
    kernel.register(create_platform("openai-agents", sdk_agent).agent("assistant"))
    assert talk(kernel, "hi") == ["1:hi"]
    snapshot = Snapshot.from_json(kernel.snapshot().to_json())
    kernel.unregister("user")
    assert talk(kernel, "again") == ["3:again"]
    assert kernel.usage == {"assistant": {"fake-model": Usage(2, 6, 4)}}

    def assistant(name):
        return create_platform("openai-agents", sdk_agent).agent(name)

    from titoos import FunctionAgent

    restored = Kernel.restore(
        snapshot,
        {
            "PlatformAgent": assistant,
            "FunctionAgent": lambda name: FunctionAgent(name, lambda ctx: ctx.wait()),
        },
    )
    restored.unregister("user")
    assert talk(restored, "again") == ["3:again"]


def test_openai_agents_without_memory_in_threads():
    adapter = create_platform("openai-agents", openai_agent(), remember=False)
    with Kernel(max_workers=2) as kernel:
        kernel.register(adapter.agent("assistant"))
        kernel.register(adapter.agent("other", seed="x", reply_to="user"))
        assert sorted(talk(kernel, "hi", "again")) == ["1:again", "1:hi", "1:x"]


def test_openai_agents_async_and_structured_output():
    pydantic = pytest.importorskip("pydantic")

    class Answer(pydantic.BaseModel):
        value: int

    sdk_agent = openai_agent(answer=json.dumps({"value": 7}), output_type=Answer)
    adapter = create_platform("openai-agents", sdk_agent, is_async=True)
    with Kernel(backend=AsyncBackend()) as kernel:
        kernel.register(adapter.agent("assistant"))
        assert talk(kernel, "hi") == [{"value": 7}]


def test_openai_agents_tool_approval_is_an_error_not_silence():
    adapter = create_platform("openai-agents", openai_agent())

    class Result:
        interruptions = [object()]

    with pytest.raises(PlatformError, match="request_approval"):
        adapter.from_platform(adapter._done(Result(), None), None)


def test_openai_interrupted_run_records_usage_without_saving_history(monkeypatch):
    from types import SimpleNamespace

    from titoos.platforms.openai_agents import OpenAIAgentsAdapter

    result = SimpleNamespace(
        interruptions=[object()],
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=3, output_tokens=2)
        ),
        last_agent=SimpleNamespace(model="fake-model"),
    )
    runner = SimpleNamespace(run_sync=lambda *args, **kwargs: result)
    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=runner),
    )
    adapter = OpenAIAgentsAdapter(SimpleNamespace(model="fake-model"))
    adapter.load_state({"history": {"assistant": ["previous"]}})
    kernel = Kernel()
    kernel.register(adapter.agent("assistant", seed="start"))
    assert kernel.step().failed == ("assistant",)
    assert isinstance(kernel.errors[0][1], PlatformError)
    assert kernel.usage["assistant"]["fake-model"] == Usage(1, 3, 2)
    assert adapter.save_state() == {"history": {"assistant": ["previous"]}}


def test_openai_remember_false_discards_restored_history(monkeypatch):
    from titoos.platforms.openai_agents import OpenAIAgentsAdapter
    from titoos.platforms.base import PlatformTurn

    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=object()),
    )
    adapter = OpenAIAgentsAdapter(object(), remember=False)
    adapter.load_state({"history": {"assistant": ["old", "conversation"]}})
    assert adapter.to_platform(
        PlatformTurn(agent="assistant", tick=1, seed="hello")
    ) == [{"role": "user", "content": "hello"}]

    adapter.remember = True
    assert adapter.to_platform(
        PlatformTurn(agent="assistant", tick=2, seed="again")
    ) == [
        "old",
        "conversation",
        {"role": "user", "content": "again"},
    ]


def test_openai_usage_uses_run_totals_with_deterministic_participants(monkeypatch):
    from types import SimpleNamespace

    from titoos.platforms.openai_agents import OpenAIAgentsAdapter

    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=object()),
    )
    adapter = OpenAIAgentsAdapter(SimpleNamespace(model="model-b"))
    result = SimpleNamespace(
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(requests=2, input_tokens=6, output_tokens=4)
        ),
        new_items=[
            SimpleNamespace(agent=SimpleNamespace(model="model-c")),
        ],
        last_agent=SimpleNamespace(model="model-a"),
    )
    assert dict(adapter.usage(result, None)) == {
        "model-a+model-b+model-c": Usage(2, 6, 4),
    }


def test_openai_usage_labels_unknown_models_as_default(monkeypatch):
    from types import SimpleNamespace

    from titoos.platforms.openai_agents import OpenAIAgentsAdapter

    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=object()),
    )
    adapter = OpenAIAgentsAdapter(object())
    result = SimpleNamespace(
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=3, output_tokens=2)
        ),
    )
    assert dict(adapter.usage(result, None)) == {
        "default": Usage(1, 3, 2),
    }


def test_openai_usage_includes_default_with_named_participants(monkeypatch):
    from types import SimpleNamespace

    from titoos.platforms.openai_agents import OpenAIAgentsAdapter

    monkeypatch.setattr(
        "titoos.platforms.openai_agents.require",
        lambda *args, **kwargs: SimpleNamespace(Runner=object()),
    )
    adapter = OpenAIAgentsAdapter(SimpleNamespace(model=None))
    result = SimpleNamespace(
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(requests=2, input_tokens=5, output_tokens=3)
        ),
        new_items=[
            SimpleNamespace(agent=SimpleNamespace(model="model-a")),
        ],
        last_agent=SimpleNamespace(model=None),
    )
    assert dict(adapter.usage(result, None)) == {
        "default+model-a": Usage(2, 5, 3),
    }

# --- CrewAI ----------------------------------------------------------------


def test_crewai_answers_and_reports_usage_per_turn(monkeypatch, tmp_path):
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    crewai = pytest.importorskip("crewai")

    class FakeLLM(crewai.BaseLLM):
        def call(self, messages, *args, **kwargs):
            self._track_token_usage_internal(
                {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
            )
            text = messages if isinstance(messages, str) else messages[-1]["content"]
            word = "again" if "again" in text else "hi"
            return f"Thought: I now can give a great answer\nFinal Answer: echo {word}"

    agent = crewai.Agent(
        role="Echo", goal="Echo", backstory="Echoes.", llm=FakeLLM(model="fake-model")
    )
    task = crewai.Task(description="Echo {message}", expected_output="An echo", agent=agent)
    crew = crewai.Crew(agents=[agent], tasks=[task], verbose=False)
    kernel = Kernel()
    kernel.register(create_platform("crewai", crew).agent("assistant"))
    assert talk(kernel, "hi", {"message": "again"}) == ["echo hi", "echo again"]
    assert kernel.usage == {"assistant": {"fake-model": Usage(2, 6, 4)}}
