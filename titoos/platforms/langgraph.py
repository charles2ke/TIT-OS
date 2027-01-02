"""Run a LangGraph graph as a kernel agent."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from ..usage import Usage
from .base import Outbound, PlatformAdapter, PlatformTurn


class LangGraphAdapter(PlatformAdapter):
    """Run a compiled LangGraph ``graph``, one invocation per turn.

    Each turn's mail becomes user messages under ``messages_key`` of the graph's
    state, except that a lone mapping is taken as the graph's input as it is.
    The answer is the text of the last message, or the whole final state for a
    graph without messages.

    A graph compiled with a LangGraph checkpointer remembers the conversation:
    every turn runs in the thread ``thread_id``, by default the name of the
    kernel agent. That memory is LangGraph's and not part of a kernel snapshot.
    Any other graph sees each turn on its own.

    A graph that stops at a LangGraph ``interrupt()`` raises
    :class:`~titoos.platforms.base.PlatformError`, since nothing here could
    resume it; :meth:`~titoos.agent.Context.request_approval` is the kernel's
    own approval gate. With ``is_async=True`` the graph is awaited, which needs
    :class:`~titoos.backends.AsyncBackend`.
    """

    name = "langgraph"

    def __init__(
        self,
        graph: Any,
        *,
        name: str | None = None,
        messages_key: str = "messages",
        thread_id: str | None = None,
        config: Mapping[str, Any] | None = None,
        is_async: bool = False,
    ) -> None:
        super().__init__(name)
        if not callable(getattr(graph, "invoke", None)):
            raise TypeError("graph must be a compiled LangGraph graph; call .compile() first")
        self.graph = graph
        self.messages_key = messages_key
        self.thread_id = thread_id
        self.config = dict(config or {})
        self.is_async = is_async

    def to_platform(self, turn: PlatformTurn) -> Any:
        payloads = turn.payloads or (() if turn.seed is None else (turn.seed,))
        if len(payloads) == 1 and isinstance(payloads[0], Mapping):
            return dict(payloads[0])
        return {self.messages_key: [{"role": "user", "content": str(p)} for p in payloads]}

    def _config(self, turn: PlatformTurn) -> dict[str, Any]:
        configurable = {
            "thread_id": self.thread_id or turn.agent,
            **(self.config.get("configurable") or {}),
        }
        return {**self.config, "configurable": configurable}

    def invoke(self, request: Any, turn: PlatformTurn) -> Any:
        return self.graph.invoke(request, self._config(turn))

    async def ainvoke(self, request: Any, turn: PlatformTurn) -> Any:
        return await self.graph.ainvoke(request, self._config(turn))

    def from_platform(self, result: Any, turn: PlatformTurn) -> Sequence[Outbound]:
        if not isinstance(result, Mapping):
            return super().from_platform(result, turn)
        if result.get("__interrupt__"):
            raise self._fail(
                f"graph {self.name!r} stopped at an interrupt(), which this adapter "
                "cannot resume; use ctx.request_approval() in a kernel agent instead",
                "invoke",
            )
        messages = result.get(self.messages_key)
        if not messages:
            return (Outbound(payload=dict(result)),)
        return (Outbound(payload=_text(messages[-1])),)

    def usage(self, result: Any, turn: PlatformTurn) -> Iterable[tuple[str, Usage]]:
        messages = result.get(self.messages_key) if isinstance(result, Mapping) else None
        # Only what this turn added: a remembered conversation comes back whole.
        for message in reversed(messages or ()):
            if getattr(message, "type", None) == "human":
                break
            usage = getattr(message, "usage_metadata", None)
            if usage:
                model = (getattr(message, "response_metadata", None) or {}).get("model_name")
                yield (
                    str(model or "unknown"),
                    Usage(1, usage.get("input_tokens", 0), usage.get("output_tokens", 0)),
                )


def _text(message: Any) -> str:
    content = message.get("content") if isinstance(message, Mapping) else message.content
    if isinstance(content, str):
        return content
    # Content blocks: keep the text, leave out reasoning, images and the like.
    return "".join(
        block if isinstance(block, str) else str(block.get("text", ""))
        for block in content or ()
        if isinstance(block, str) or block.get("type") == "text"
    )
