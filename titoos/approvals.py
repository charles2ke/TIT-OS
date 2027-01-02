"""Human-in-the-loop approvals: an agent pauses until somebody decides.

:meth:`Context.request_approval <titoos.agent.Context.request_approval>` ends
the step there and then. The kernel keeps the agent paused, whatever mail it
gets, until :meth:`Kernel.approve <titoos.kernel.Kernel.approve>` or
:meth:`Kernel.deny <titoos.kernel.Kernel.deny>` is called, and then runs the
same step again with the same mail. This time the call returns the decision::

    def step(ctx):
        if ctx.request_approval("deploy", "Deploy v2 to production?"):
            ctx.call("shell", "run", ["deploy", "v2"])
        ctx.exit()
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

PENDING = "pending"
GRANTED = "granted"
DENIED = "denied"


@dataclass(frozen=True)
class Approval:
    """A request for approval and, once made, the decision. True only if granted."""

    #: Uniquely names this request, including across replayed steps.
    id: str
    agent: str
    #: What is being approved, e.g. ``"deploy"``. Recorded in the audit trail.
    key: str
    #: The question put to the approver.
    summary: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)
    tick: int = 0
    #: ``"pending"``, ``"granted"`` or ``"denied"``.
    status: str = PENDING
    approver: str | None = None
    reason: str | None = None
    #: How many messages the paused step had been given, so that it gets
    #: exactly those again.
    mail: int = 0

    @property
    def pending(self) -> bool:
        return self.status == PENDING

    @property
    def granted(self) -> bool:
        return self.status == GRANTED

    def __bool__(self) -> bool:
        return self.granted

    def _copy(self) -> "Approval":
        """A copy whose ``details`` share nothing with this one's."""
        return replace(self, details=copy.deepcopy(dict(self.details)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent": self.agent,
            "key": self.key,
            "summary": self.summary,
            "details": copy.deepcopy(dict(self.details)),
            "tick": self.tick,
            "status": self.status,
            "approver": self.approver,
            "reason": self.reason,
            "mail": self.mail,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Approval":
        if data["status"] not in (PENDING, GRANTED, DENIED):
            raise ValueError(f"unknown approval status {data['status']!r}")
        return cls(
            id=data["id"],
            agent=data["agent"],
            key=data["key"],
            summary=data.get("summary", ""),
            details=copy.deepcopy(data.get("details") or {}),
            tick=data.get("tick", 0),
            status=data["status"],
            approver=data.get("approver"),
            reason=data.get("reason"),
            mail=data.get("mail", 0),
        )


class _ApprovalPause(BaseException):
    """Ends a step that has to wait for a decision.

    Not an :class:`Exception`, so an agent's own ``except Exception`` cannot
    swallow it and carry on without the approval.
    """

    def __init__(self, request: Approval) -> None:
        super().__init__(f"waiting for approval {request.id!r}")
        self.request = request


def _same_json(left: Any, right: Any) -> bool:
    """Compare normalized JSON without treating booleans as numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_json(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same_json(a, b) for a, b in zip(left, right)
        )
    return left == right


def _make_request(
    agent: str, key: str, summary: str, details: Mapping[str, Any] | None, tick: int
) -> Approval:
    if not isinstance(key, str) or not key:
        raise ValueError("an approval key must be a non-empty string")
    if not isinstance(summary, str):
        raise TypeError("an approval summary must be a string")
    # In the form a snapshot gives back, so that a decision made after a
    # restore still matches the request.
    plain = json.loads(json.dumps(dict(details or {}), allow_nan=False))
    # Keep the agent, key and tick visible for diagnostics, while the nonce
    # distinguishes separately created requests with otherwise identical data.
    return Approval(
        id=f"{len(agent)}:{agent}{len(key)}:{key}@{tick}:{uuid.uuid4().hex}",
        agent=agent,
        key=key,
        summary=summary,
        details=plain,
        tick=tick,
    )
