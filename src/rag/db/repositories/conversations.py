"""Data access for conversations and their messages (Phase 4.5)."""

from typing import Any
from uuid import UUID

from sqlalchemy import Connection, func, insert, select, update

from rag.db.models import conversations, messages


def create_conversation(
    conn: Connection, access_groups: list[str], title: str, owner_id: UUID | None = None
) -> UUID:
    return conn.execute(
        insert(conversations)
        .values(access_groups=sorted(set(access_groups)), title=title[:200], owner_id=owner_id)
        .returning(conversations.c.id)
    ).scalar_one()


def get_conversation(conn: Connection, conversation_id: UUID):
    q = select(conversations).where(conversations.c.id == conversation_id)
    return conn.execute(q).mappings().first()


def same_scope(conversation, groups: list[str], owner_id: UUID | None = None) -> bool:
    """A conversation may only be continued or read by its owner, with exactly the groups it
    started with (if an admin later removes a group, the old conversation becomes unreadable:
    its stored answers may quote documents the user can no longer see)."""
    if conversation["owner_id"] != owner_id:
        return False
    return sorted(set(conversation["access_groups"])) == sorted(set(groups))


def turn_count(conn: Connection, conversation_id: UUID) -> int:
    q = select(func.coalesce(func.max(messages.c.turn), 0)).where(
        messages.c.conversation_id == conversation_id
    )
    return int(conn.execute(q).scalar_one())


def turns(conn: Connection, conversation_id: UUID, after: int = 0, upto: int | None = None):
    """[(turn, question, answer)] in order, for turns in (after, upto]."""
    q = (
        select(messages.c.turn, messages.c.role, messages.c.content)
        .where(messages.c.conversation_id == conversation_id, messages.c.turn > after)
        .order_by(messages.c.turn, messages.c.id)
    )
    if upto is not None:
        q = q.where(messages.c.turn <= upto)
    by_turn: dict[int, dict[str, str]] = {}
    for r in conn.execute(q).mappings():
        by_turn.setdefault(r["turn"], {})[r["role"]] = r["content"]
    return [(t, m.get("user", ""), m.get("assistant", "")) for t, m in sorted(by_turn.items())]


def add_turn(
    conn: Connection,
    conversation_id: UUID,
    question: str,
    answer: str,
    verdict: str,
    citations: list[dict[str, Any]],
    meta: dict[str, Any],
) -> int:
    """Store question + answer as the next turn; returns the assistant message id."""
    turn = turn_count(conn, conversation_id) + 1
    conn.execute(
        insert(messages).values(
            conversation_id=conversation_id, turn=turn, role="user", content=question
        )
    )
    message_id = conn.execute(
        insert(messages)
        .values(
            conversation_id=conversation_id,
            turn=turn,
            role="assistant",
            content=answer,
            verdict=verdict,
            citations=citations,
            meta=meta,
        )
        .returning(messages.c.id)
    ).scalar_one()
    conn.execute(
        update(conversations)
        .where(conversations.c.id == conversation_id)
        .values(updated_at=func.now())
    )
    return message_id


def set_summary(conn: Connection, conversation_id: UUID, summary: str, upto_turn: int) -> None:
    conn.execute(
        update(conversations)
        .where(conversations.c.id == conversation_id)
        .values(summary=summary, summarized_turns=upto_turn)
    )


def list_messages(conn: Connection, conversation_id: UUID):
    q = (
        select(
            messages.c.id,
            messages.c.turn,
            messages.c.role,
            messages.c.content,
            messages.c.verdict,
            messages.c.citations,
            messages.c.created_at,
        )
        .where(messages.c.conversation_id == conversation_id)
        .order_by(messages.c.turn, messages.c.id)
    )
    return list(conn.execute(q).mappings())
