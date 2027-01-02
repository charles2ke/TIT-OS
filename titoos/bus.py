"""In-memory message bus used by the kernel to route agent messages.

All operations are thread-safe so agents running concurrently in a worker
pool can send and receive messages without external locking.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from .message import BROADCAST, Message, _make_message

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .agent import _StepGuard

#: Stands for a recipient to be looked up at the tick barrier.
_UNRESOLVED: "deque[Message]" = deque(maxlen=0)


class MailboxFull(RuntimeError):
    """A message did not fit in its recipient's mailbox.

    See :attr:`Agent.max_mailbox <titoos.agent.Agent.max_mailbox>`.
    """

    def __init__(self, recipient: str) -> None:
        super().__init__(f"mailbox of {recipient!r} is full")
        self.recipient = recipient


class MailboxOverflow(str, Enum):
    """What happens when an agent sends to a mailbox that is full.

    The message becomes a dead letter either way.
    """

    #: Fail the sender with :class:`MailboxFull`, through its restart policy.
    FAIL_SENDER = "fail_sender"
    #: Let the sender carry on.
    DEAD_LETTER = "dead_letter"


@dataclass(frozen=True)
class DeadLetter:
    """A message no agent will handle, and why."""

    message: Message
    #: The mailbox it was meant for; for a broadcast, one of several.
    recipient: str
    #: ``"unknown_recipient"``, ``"recipient_gone"``, ``"recipient_finished"``,
    #: ``"recipient_failed"`` or ``"mailbox_full"``.
    reason: str
    tick: int


class MessageBus:
    """Routes :class:`~titoos.message.Message` objects between mailboxes."""

    def __init__(self) -> None:
        self._mailboxes: dict[str, deque[Message]] = defaultdict(deque)
        self._lock = threading.RLock()
        #: Returns the most messages a mailbox may hold, or ``None``. Set by
        #: the kernel. Called with the lock held, so it must not take locks.
        self._capacity: Callable[[str], int | None] | None = None

    def register(self, name: str) -> None:
        """Create an (empty) mailbox for ``name`` if it does not exist yet."""
        with self._lock:
            self._mailboxes[name]  # noqa: B018 - defaultdict creates the mailbox

    def unregister(self, name: str) -> None:
        self._reclaim(name)

    def _reclaim(self, name: str) -> list[Message]:
        """Remove the mailbox of ``name`` and return what was still in it."""
        with self._lock:
            return list(self._mailboxes.pop(name, ()))

    def send(self, message: Message) -> None:
        """Deliver ``message`` to its recipient, or to everyone if broadcast.

        Raises :class:`MailboxFull`, delivering nothing, if a recipient's
        mailbox is at its limit.
        """
        self._send(message)

    def _send(
        self, message: Message, *, bounded: bool = True, guard: "_StepGuard | None" = None
    ) -> None:
        to = message.to
        with self._lock:
            if guard is not None:
                guard.check()
            if to == BROADCAST:
                sender = message.sender
                targets = [item for item in self._mailboxes.items() if item[0] != sender]
            else:
                mailbox = self._mailboxes.get(to)
                if mailbox is None:
                    raise self._unknown_recipient(to)
                targets = [(to, mailbox)]
            if bounded and self._capacity is not None:
                for name, mailbox in targets:
                    if self._is_full(name, mailbox):
                        raise MailboxFull(name)

            def deliver() -> None:
                for _, mailbox in targets:
                    mailbox.append(message)

            if guard is None:
                deliver()
            else:
                guard.run_if_active(deliver)

    def _send_guarded(self, message: Message, guard: "_StepGuard") -> None:
        """Deliver only if a timed-out step has not been revoked meanwhile."""
        self._send(message, guard=guard)

    def _is_full(self, name: str, mailbox: deque[Message]) -> bool:
        limit = None if self._capacity is None else self._capacity(name)
        return limit is not None and len(mailbox) >= limit

    def check_recipient(self, to: str) -> None:
        """Raise the :class:`KeyError` :meth:`send` would for an unknown ``to``."""
        self._recipient_mailbox(to)

    def _recipient_mailbox(self, to: str) -> deque[Message] | None:
        if to == BROADCAST:
            return None
        with self._lock:
            mailbox = self._mailboxes.get(to)
            if mailbox is None:
                raise self._unknown_recipient(to)
            return mailbox

    def _stage_mailbox(self, to: str) -> deque[Message] | None:
        """The mailbox to stage a message for, :data:`_UNRESOLVED` if there is none yet."""
        if to == BROADCAST:
            return None
        with self._lock:
            return self._mailboxes.get(to, _UNRESOLVED)

    def _mailbox_identities(self) -> dict[str, deque[Message]]:
        with self._lock:
            return dict(self._mailboxes)

    def _unknown_recipient(self, to: str) -> KeyError:
        with self._lock:
            known = ", ".join(sorted(self._mailboxes)) or "none"
        return KeyError(f"unknown recipient: {to!r}; mailboxes: {known}")

    def deliver(
        self, messages: Iterable[Message | tuple[Message, deque[Message] | None]]
    ) -> list[tuple[Message, str, str]]:
        """Deliver ``messages`` in order, taking the lock once for the batch.

        The kernel uses this at the tick barrier for the messages agents sent
        during the tick. A recipient absent at the tick boundary is looked up
        now. A message whose boundary recipient's mailbox was removed or
        replaced is not delivered. Broadcasts reach every mailbox other than
        the sender's that exists *now*.

        Returns what could not be delivered, as ``(message, recipient,
        reason)`` with a reason of :class:`DeadLetter`.
        """
        undelivered: list[tuple[Message, str, str]] = []
        with self._lock:
            mailboxes = self._mailboxes
            bounded = self._capacity is not None
            for item in messages:
                if isinstance(item, Message):
                    message, recipient = item, _UNRESOLVED
                else:
                    message, recipient = item
                to = message.to
                if to == BROADCAST:
                    sender = message.sender
                    for name, mailbox in mailboxes.items():
                        if name == sender:
                            continue
                        if bounded and self._is_full(name, mailbox):
                            undelivered.append((message, name, "mailbox_full"))
                        else:
                            mailbox.append(message)
                    continue
                mailbox = mailboxes.get(to)
                if recipient is _UNRESOLVED:
                    if mailbox is None:
                        undelivered.append((message, to, "unknown_recipient"))
                        continue
                elif mailbox is not recipient:
                    undelivered.append((message, to, "recipient_gone"))
                    continue
                if bounded and self._is_full(to, mailbox):
                    undelivered.append((message, to, "mailbox_full"))
                else:
                    mailbox.append(message)
        return undelivered

    def post(self, sender: str, to: str, payload: Any = None, **metadata: Any) -> Message:
        """Build and send a message in one call."""
        message = _make_message(sender, to, payload, metadata)
        self.send(message)
        return message

    def broadcast(self, sender: str, payload: Any = None, **metadata: Any) -> Message:
        return self.post(sender, BROADCAST, payload, **metadata)

    def receive(self, name: str) -> list[Message]:
        """Drain and return every pending message for ``name``."""
        with self._lock:
            mailbox = self._mailboxes.get(name)
            if not mailbox:
                return []
            messages = list(mailbox)
            mailbox.clear()
            return messages

    def pending(self, name: str) -> int:
        with self._lock:
            return len(self._mailboxes.get(name, ()))

    def pending_total(self) -> int:
        """Messages pending across every mailbox."""
        with self._lock:
            return sum(map(len, self._mailboxes.values()))

    def receive_many(self, names: Sequence[str]) -> list[list[Message]]:
        """Drain the mailboxes of ``names`` in one pass, in the same order.

        Equivalent to calling :meth:`receive` on each name, but takes the lock
        once for the whole batch, which is what the kernel needs at a tick
        boundary.
        """
        with self._lock:
            get = self._mailboxes.get
            drained: list[list[Message]] = []
            append = drained.append
            for name in names:
                mailbox = get(name)
                if mailbox:
                    append(list(mailbox))
                    mailbox.clear()
                else:
                    append([])
            return drained

    def any_pending(self, names: Iterable[str]) -> bool:
        """True if at least one of ``names`` has a pending message."""
        with self._lock:
            get = self._mailboxes.get
            for name in names:
                if get(name):
                    return True
            return False

    def mailboxes(self) -> Iterable[str]:
        with self._lock:
            return tuple(self._mailboxes)

    def requeue(self, name: str, messages: Sequence[Message]) -> None:
        """Put ``messages`` back at the front of ``name``'s mailbox.

        Used when an agent fails mid-tick and is restarted: the messages it
        was handed must be redelivered rather than lost.
        """
        if not messages:
            return
        with self._lock:
            mailbox = self._mailboxes.get(name)
            if mailbox is None:
                return
            mailbox.extendleft(reversed(messages))

    def dump(self) -> dict[str, list[Message]]:
        """A copy of every mailbox, without consuming anything."""
        with self._lock:
            return {name: list(box) for name, box in self._mailboxes.items()}

    def load(self, mailboxes: dict[str, list[Message]]) -> None:
        """Replace all mailboxes with ``mailboxes``."""
        with self._lock:
            self._mailboxes.clear()
            for name, messages in mailboxes.items():
                self._mailboxes[name] = deque(messages)

    def has_traffic(self) -> bool:
        with self._lock:
            return any(self._mailboxes.values())


class _Outbox:
    """What one agent sends during a tick, held back until the tick barrier.

    The kernel delivers every outbox at the barrier in registration order, so
    the order of a mailbox does not depend on which worker finished first.
    """

    __slots__ = ("_lock", "_messages", "_recipients")

    def __init__(self, recipients: dict[str, deque[Message]] | None = None) -> None:
        self._lock = threading.Lock()
        self._messages: list[tuple[Message, deque[Message] | None]] | None = []
        self._recipients = recipients

    def stage(
        self,
        message: Message,
        recipient: deque[Message] | None,
        guard: "_StepGuard | None" = None,
    ) -> bool:
        """Hold ``message`` for the barrier; ``False`` once the outbox closed.

        A context used after its tick, e.g. from a thread the step started,
        finds the outbox closed, and the caller sends directly instead.
        """
        with self._lock:
            messages = self._messages
            if messages is None:
                return False
            if self._recipients is not None and message.to != BROADCAST:
                recipient = self._recipients.get(message.to, _UNRESOLVED)
            if guard is None:
                messages.append((message, recipient))
            else:
                guard.run_if_active(lambda: messages.append((message, recipient)))
            return True

    @property
    def closed(self) -> bool:
        return self._messages is None

    def close(self) -> list[tuple[Message, deque[Message] | None]]:
        """Stop staging and return the held messages in the order sent."""
        with self._lock:
            messages, self._messages = self._messages, None
        return messages or []
