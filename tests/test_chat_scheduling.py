import pytest

from qwen_r9700_lab.chat_scheduling import (
    AnswerPriorities,
    ToolHandover,
    overdue_chats,
    rank_ready_chats,
)


def test_response_boundary_ranks_priority_then_wait_then_recent_service():
    oldest_wait = {"oldest": 5, "overdue": 10, "ordinary": 25}
    overdue = overdue_chats(oldest_wait, now=40, max_wait_seconds=30)
    assert overdue == {"oldest", "overdue"}
    candidates = {"oldest", "overdue", "ordinary", "active", "idle", "urgent"}
    assert rank_ready_chats(
        candidates,
        active="active",
        priority=lambda chat: 2 if chat == "urgent" else 0,
        overdue=overdue,
        oldest_wait=oldest_wait,
        last_served={"ordinary": 25, "active": 10, "idle": 10},
    ) == ["urgent", "oldest", "overdue", "idle", "active", "ordinary"]


def test_tool_grace_uses_completion_and_first_matching_parser_outcome():
    now = [10.0]
    token = "a" * 32
    handover = ToolHandover(clock=lambda: now[0])
    handover.select(token)
    handover.finish()
    assert handover.remaining(stopped=True) == 0.25
    assert not handover.acknowledge("b" * 32, False)
    now[0] = 10.125
    assert handover.acknowledge(token, True)
    assert handover.acknowledge(token, False)
    assert handover.remaining(stopped=True) == 1.875
    assert handover.remaining(stopped=False) == 0.0
    now[0] = 12.0
    assert handover.acknowledge(token, True, finished=True)
    assert handover.remaining(stopped=True) == 0.0


def test_priority_lease_requires_the_answer_owner_and_duplicate_updates_do_not_renew_it():
    now = [10.0]
    leases = AnswerPriorities(clock=lambda: now[0])
    start = {
        "chat_id": "a" * 64,
        "client": "b" * 32,
        "answer": "c" * 32,
        "sequence": 1,
        "priority": 2,
        "active": True,
    }
    contender = {**start, "client": "d" * 32, "answer": "e" * 32, "priority": 1}
    leases.update(start)
    now[0] = 69.0
    leases.update(start)
    with pytest.raises(ValueError, match="another client"):
        leases.update(contender)
    assert leases.level(start["chat_id"], start["answer"]) == 2
    assert leases.level(start["chat_id"], contender["answer"]) == 0
    now[0] = 70.0
    assert leases.level(start["chat_id"], start["answer"]) == 0
    assert leases.update(contender) == {"applied": True, "priority": 1}
    assert leases.level(start["chat_id"], contender["answer"]) == 1


def test_priority_lease_tombstones_survive_other_windows_and_lease_expiry():
    now = [10.0]
    leases = AnswerPriorities(clock=lambda: now[0])
    owner = {"chat_id": "a" * 64, "client": "b" * 32, "answer": "c" * 32,
             "sequence": 1, "priority": 2, "active": True}
    other = {**owner, "client": "d" * 32, "answer": "e" * 32}
    leases.update(owner)
    leases.update({**owner, "sequence": 3, "active": False})
    leases.update(other)
    leases.update({**other, "sequence": 2, "active": False})
    with pytest.raises(ValueError, match="stale"):
        leases.update({**owner, "sequence": 2})
    assert leases.level(owner["chat_id"], owner["answer"]) == 0

    replacement = {**owner, "answer": "f" * 32, "sequence": 4}
    leases.update(replacement)
    now[0] += 61
    with pytest.raises(ValueError, match="expired"):
        leases.update({**replacement, "sequence": 5})
    assert leases.level(owner["chat_id"], replacement["answer"]) == 0
