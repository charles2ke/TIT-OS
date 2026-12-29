"""Run an OpenAI Agents SDK agent as a kernel agent."""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

from ..usage import Usage
from .base import Outbound, PlatformAdapter, PlatformTurn, require


class OpenAIAgentsAdapter(PlatformAdapter):
    """Run ``agent``, an ``agents.Agent``, one ``Runner`` run per turn.

    Each turn's mail becomes user messages, and the run's final output is the
    answer: text as it is, structured output as plain data. The conversation
    is remembered from turn to turn, per kernel agent, and saved in snapshots;
    ``remember=False`` makes every turn stand alone. ``run_options`` go to the
    ``Runner``, e.g. ``{"max_turns": 5}``.

    A run that stops for a tool approval raises
    :class:`~titoos.platforms.base.PlatformError`, since nothing here could
    resume it; :meth:`~titoos.agent.Context.request_approval` is the kernel's
    own approval gate. With ``is_async=True`` the run is awaited, which needs
    :class:`~titoos.backends.AsyncBackend`; otherwise use another backend, as
    the SDK cannot run synchronously inside an event loop.
    """

    name = "openai-agents"

    def __init__(
        self,
        agent: Any,
        *,
        name: str | None = None,
        remember: bool = True,
        run_options: Mapping[str, Any] | None = None,
        is_async: bool = False,
    ) -> None:
        super().__init__(name)
        sdk = require("agents", extra="openai-agents", platform="openai-agents")
        self._runner = sdk.Runner
        self.sdk_agent = agent
        self.remember = remember
        self.run_options = dict(run_options or {})
        self.is_async = is_async
        #: The conversation so far, by kernel agent.
        self._history: dict[str, list[Any]] = {}

    def to_platform(self, turn: PlatformTurn) -> list[Any]:
        payloads = turn.payloads or (() if turn.seed is None else (turn.seed,))
        history = self._history.get(turn.agent, ()) if self.remember else ()
        return [
            *history,
            *({"role": "user", "content": _content(payload)} for payload in payloads),
        ]

    def invoke(self, request: Any, turn: PlatformTurn) -> Any:
        return self._done(
            self._runner.run_sync(self.sdk_agent, request, **self.run_options), turn
        )

    async def ainvoke(self, request: Any, turn: PlatformTurn) -> Any:
        return self._done(
            await self._runner.run(self.sdk_agent, request, **self.run_options), turn
        )

    def _done(self, result: Any, turn: PlatformTurn) -> Any:
        if self.remember and not result.interruptions:
            self._history[turn.agent] = result.to_input_list()
        return result

    def from_platform(self, result: Any, turn: PlatformTurn) -> Sequence[Outbound]:
        if result.interruptions:
            raise self._fail(
                f"agent {self.name!r} stopped for a tool approval, which this adapter "
                "cannot resume; use ctx.request_approval() in a kernel agent instead",
                "invoke",
            )
        output = result.final_output
        if output is None:
            return ()
        dump = getattr(output, "model_dump", None)
        return (Outbound(payload=dump(mode="json") if callable(dump) else output),)

    def usage(self, result: Any, turn: PlatformTurn) -> Iterable[tuple[str, Usage]]:
        usage = getattr(getattr(result, "context_wrapper", None), "usage", None)
        if usage is not None and getattr(usage, "requests", 0):
            name = _participating_model_name(self.sdk_agent, result)
            yield name, Usage(usage.requests, usage.input_tokens, usage.output_tokens)

    def save_state(self) -> dict[str, Any]:
        return {"history": {agent: list(items) for agent, items in self._history.items()}}

    def load_state(self, data: dict[str, Any]) -> None:
        # Merged, as agents sharing the adapter each load what was saved.
        for agent, items in (data.get("history") or {}).items():
            self._history[agent] = list(items)

    def save_agent_state(self, agent: str) -> dict[str, Any]:
        save_state = self.save_state
        # Keep the built-in path proportional to this agent's history. A
        # subclass override still runs so it can add its own snapshot fields.
        if getattr(save_state, "__func__", None) is OpenAIAgentsAdapter.save_state:
            state = {}
        else:
            state = dict(save_state())
        state["history"] = list(self._history.get(agent, ()))
        return state

    def load_agent_state(self, agent: str, data: dict[str, Any]) -> None:
        state = dict(data)
        history = state.get("history")
        if isinstance(history, Mapping):
            # Snapshots written before per-agent state was introduced kept the
            # adapter-wide mapping in every agent record.
            history = history.get(agent, ())
        if not isinstance(history, (list, tuple)):
            history = ()
        state["history"] = {agent: list(history)}
        self.load_state(state)


def _content(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload)
    except (TypeError, ValueError):
        return str(payload)


def _model_name(agent_or_model: Any) -> str | None:
    if agent_or_model is None:
        return "default"
    if isinstance(agent_or_model, str):
        text = agent_or_model.strip()
        return text or "default"
    name = getattr(agent_or_model, "model", None)
    if name is None:
        return "default"
    name = getattr(name, "model", None) or name
    text = str(name).strip()
    return text or "default"


def _participating_model_name(initial_agent: Any, result: Any) -> str:
    names: set[str] = set()
    initial = _model_name(initial_agent)
    if initial:
        names.add(initial)
    for item in getattr(result, "new_items", ()) or ():
        agent = getattr(item, "agent", None)
        name = _model_name(agent)
        if name:
            names.add(name)
    last_agent = getattr(result, "last_agent", None)
    name = _model_name(last_agent)
    if name:
        names.add(name)
    return "+".join(sorted(names)) if names else "default"
