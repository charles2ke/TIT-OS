"""Run a CrewAI crew as a kernel agent."""

from __future__ import annotations

import threading
from typing import Any, Iterable, Mapping, Sequence

from ..usage import Usage
from .base import Outbound, PlatformAdapter, PlatformTurn


class CrewAIAdapter(PlatformAdapter):
    """Run ``crew``, a ``crewai.Crew``, one kickoff per turn.

    The text of each turn's mail is the crew's ``input_key`` input, for
    ``{message}`` in its tasks and agents, except that a lone mapping becomes
    the inputs as it is. The answer is the crew's structured output as plain
    data if it has any, and its raw text otherwise.

    Turns stand alone unless the crew has a memory of its own, which is not
    part of a kernel snapshot. A crew runs one kickoff at a time, so agents
    sharing an adapter take turns. Kickoffs block: use
    :class:`~titoos.backends.ThreadBackend` to run several crews at once.
    """

    name = "crewai"

    def __init__(
        self, crew: Any, *, name: str | None = None, input_key: str = "message"
    ) -> None:
        super().__init__(name)
        if not callable(getattr(crew, "kickoff", None)):
            raise TypeError("crew must be a crewai.Crew")
        self.crew = crew
        self.input_key = input_key
        self._lock = threading.Lock()

    def to_platform(self, turn: PlatformTurn) -> dict[str, Any]:
        payloads = turn.payloads or (() if turn.seed is None else (turn.seed,))
        if len(payloads) == 1 and isinstance(payloads[0], Mapping):
            return dict(payloads[0])
        return {self.input_key: turn.text}

    def invoke(self, request: Any, turn: PlatformTurn) -> tuple[Any, Usage]:
        with self._lock:
            # The crew counts tokens over its lifetime, not per kickoff.
            before = self.crew.calculate_usage_metrics()
            output = self.crew.kickoff(inputs=request)
            after = output.token_usage
        spent = Usage(
            *(
                max(0, getattr(after, field) - getattr(before, field))
                for field in ("successful_requests", "prompt_tokens", "completion_tokens")
            )
        )
        return output, spent

    def from_platform(self, result: Any, turn: PlatformTurn) -> Sequence[Outbound]:
        output, _ = result
        if output.json_dict is not None:
            return (Outbound(payload=output.json_dict),)
        if output.pydantic is not None:
            return (Outbound(payload=output.pydantic.model_dump(mode="json")),)
        return (Outbound(payload=output.raw),)

    def usage(self, result: Any, turn: PlatformTurn) -> Iterable[tuple[str, Usage]]:
        _, spent = result
        if spent != Usage():
            # CrewAI reports one total, so a crew using several models is
            # accounted for under all their names together.
            models = {
                str(getattr(agent.llm, "model", None) or "unknown") for agent in self.crew.agents
            }
            yield "+".join(sorted(models)) or "unknown", spent
