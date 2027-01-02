"""Token and cost accounting: what each agent spent on which model.

The kernel cannot see model calls made inside a step, so agents report them
with :meth:`Context.record_usage <titoos.agent.Context.record_usage>`. Totals
are in :attr:`Kernel.usage <titoos.kernel.Kernel.usage>`, in the kernel's
metrics, and in snapshots.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class Usage:
    """Model usage added up over ``calls`` reports."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    #: In whatever currency the agents report; the kernel only adds it up.
    cost: float = 0.0

    def __post_init__(self) -> None:
        for name in ("calls", "input_tokens", "output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, not {value!r}")
        cost = self.cost
        if (
            isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(cost)
            or cost < 0
        ):
            raise ValueError(f"cost must be a finite, non-negative number, not {cost!r}")

    def __add__(self, other: "Usage") -> "Usage":
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            self.calls + other.calls,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost + other.cost,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Usage":
        return cls(
            calls=data.get("calls", 0),
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            cost=data.get("cost", 0.0),
        )
