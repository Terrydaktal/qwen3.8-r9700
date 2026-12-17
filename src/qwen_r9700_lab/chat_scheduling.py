"""Response-boundary policy for schedulers that admit work one chat at a time."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet

_CHAT_ID = re.compile(r"[0-9a-f]{64}")
_OWNER_ID = re.compile(r"[0-9a-f]{32}")
OUTCOME_ACK_SECONDS = 0.25


def _monotonic() -> float:
    return time.monotonic()


def overdue_chats(
    oldest_wait: Mapping[str, float], *, now: float, max_wait_seconds: float
) -> set[str]:
    return {
        chat for chat, since in oldest_wait.items() if now - since >= max_wait_seconds
    }


def rank_ready_chats(
    candidates: Iterable[str],
    *,
    active: str | None,
    priority: Callable[[str], int],
    overdue: AbstractSet[str],
    oldest_wait: Mapping[str, float],
    last_served: Mapping[str, float],
) -> list[str]:
    """Order candidates for a natural boundary, before the engine checks capacity."""
    return sorted(
        candidates,
        key=lambda chat: (
            -priority(chat),
            chat not in overdue,
            oldest_wait[chat] if chat in overdue else last_served.get(chat, 0),
            chat == active,
            chat,
        ),
    )


class ToolHandover:
    """Track the parser outcome and grace deadline for one selected response."""

    def __init__(self, grace_seconds=2.0, *, clock=_monotonic):
        if not 0 <= grace_seconds <= 5:
            raise ValueError("invalid tool handover grace")
        self.grace_seconds = grace_seconds
        self.clock = clock
        self.token = None
        self.finished_at = None
        self.is_tool = None

    def select(self, token):
        """Begin tracking a newly selected response with an opaque outcome token."""
        self.token = (
            token if isinstance(token, str) and _OWNER_ID.fullmatch(token) else None
        )
        self.finished_at = None
        self.is_tool = None

    def finish(self):
        if self.finished_at is None:
            self.finished_at = self.clock()

    def acknowledge(self, token, is_tool, *, finished=False):
        if self.token is None or token != self.token or type(is_tool) is not bool:
            return False
        if finished:
            self.finish()
        if self.is_tool is None:
            self.is_tool = is_tool
        return True

    def remaining(self, *, stopped: bool) -> float:
        if (
            self.token is None
            or self.finished_at is None
            or not stopped
            or self.is_tool is False
            or self.grace_seconds == 0
        ):
            return 0.0
        # A delayed or duplicate parser outcome never moves the completion timestamp.
        deadline = self.finished_at + (
            self.grace_seconds if self.is_tool else OUTCOME_ACK_SECONDS
        )
        return max(0.0, deadline - self.clock())


class AnswerPriorities:
    """Lease a chat's scheduling priority to the client that owns its answer."""

    lease_seconds = 60.0
    owner_conflict_error = "this chat has an active answer in another client"

    def __init__(self, *, clock=_monotonic):
        self.clock = clock
        self.chats = {}
        self.owners = {}

    @staticmethod
    def validate(value):
        if not isinstance(value, dict) or set(value) != {
            "chat_id",
            "client",
            "answer",
            "sequence",
            "priority",
            "active",
        }:
            raise ValueError("invalid priority control fields")
        if not isinstance(value["chat_id"], str) or not _CHAT_ID.fullmatch(
            value["chat_id"]
        ):
            raise ValueError("invalid priority chat identity")
        for field in ("client", "answer"):
            if not isinstance(value[field], str) or not _OWNER_ID.fullmatch(
                value[field]
            ):
                raise ValueError("invalid priority owner identity")
        if type(value["sequence"]) is not int or not 0 < value["sequence"] < 2**53:
            raise ValueError("invalid priority sequence")
        if type(value["priority"]) is not int or value["priority"] not in (0, 1, 2):
            raise ValueError("priority must be 0, 1 or 2")
        if type(value["active"]) is not bool:
            raise ValueError("invalid answer activity")

    def update(self, value):
        self.validate(value)
        now = self.clock()
        chat = value["chat_id"]
        owner = chat, value["client"]
        self.owners = {key: row for key, row in self.owners.items() if row["expires"] + 3600 > now}
        self.chats = {key: row for key, row in self.chats.items() if row["expires"] > now}
        old = self.owners.get(owner)
        if old is None and value["sequence"] != 1:
            raise ValueError("stale priority update")
        if old is not None and value["sequence"] <= old["sequence"]:
            if all(old[key] == field for key, field in value.items()) and (
                not old["active"] or old["expires"] > now
            ):
                return {"applied": True, "priority": old["priority"]}
            raise ValueError("stale priority update")
        if old is not None and value["active"] and value["answer"] == old["answer"] and (
            not old["active"] or old["expires"] <= now
        ):
            raise ValueError("expired answer lease")
        if old is not None and old["active"] and old["expires"] > now and old["answer"] != value["answer"]:
            raise ValueError("stale priority update")
        current = self.chats.get(chat)
        holding = value["active"] and value["priority"] > 0
        matches = current is not None and all(current[key] == value[key] for key in ("client", "answer"))
        if holding and current is not None and not matches:
            raise ValueError(self.owner_conflict_error)
        if owner not in self.owners and len(self.owners) >= 4096:
            raise ValueError("priority registry is full")
        row = {**value, "expires": now + self.lease_seconds}
        self.owners[owner] = row
        if holding:
            self.chats[chat] = row
        elif matches:
            self.chats.pop(chat)
        return {"applied": True, "priority": value["priority"]}

    def level(self, chat_id: str | None, answer: str | None) -> int:
        row = self.chats.get(chat_id)
        return (
            row["priority"]
            if row and row["answer"] == answer and row["expires"] > self.clock()
            else 0
        )

    def cancel(self, chat_id: str, answer: str):
        """Tombstone the cancelled answer so a delayed heartbeat cannot revive it."""
        for (chat, _client), row in self.owners.items():
            if chat == chat_id and row["answer"] == answer:
                row["active"] = False
                if self.chats.get(chat_id) is row:
                    self.chats.pop(chat_id)

    def remaining(self) -> float:
        now = self.clock()
        return max((max(0, row["expires"] - now) for row in self.chats.values()), default=0)
