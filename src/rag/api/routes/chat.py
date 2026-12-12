"""/chat: ask a question, get a streamed, cited answer (Phase 4.3); /conversations: history.

    POST /chat            {"question": "...", "conversation_id": null}
                          -> text/event-stream (event: meta | token | replace | done | error)
    POST /chat?stream=false  -> the `done` event as JSON (scripts, tests)
    GET  /conversations/{id}

Both need a bearer token (any role). The access groups come from the user's database record,
never from the request (Phase 5.2): retrieval only ever sees chunks of those groups. A
conversation belongs to the user who started it; anyone else gets 404.
Rate-limited per user (RATE_LIMIT_CHAT per minute; T8 cost abuse).
"""

import json
import logging
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag.auth.dependencies import CurrentUser, EngineDep, Viewer
from rag.auth.rate_limit import limiter
from rag.config import Settings, get_settings
from rag.conversation.memory import MAX_QUESTION_CHARS
from rag.db.repositories import conversations as conv_repo
from rag.db.session import get_engine
from rag.generation.answer import AnswerService, ConversationScopeError, Event

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    # extra="forbid": a client still sending "access_groups" gets a 422, not silently ignored
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    conversation_id: UUID | None = None


@lru_cache
def get_answer_service() -> AnswerService:
    """Built once per process: loads the embedding and reranker models."""
    from rag.generation.llm_client import get_llm_client
    from rag.ingestion.embed import get_embedder
    from rag.ingestion.tokens import get_token_counter
    from rag.retrieval.retriever import RetrievalConfig, Retriever

    s = get_settings()
    retriever = Retriever(
        RetrievalConfig.from_settings(s), get_embedder(s.embed_model, s.embed_batch_size)
    )
    return AnswerService(
        s,
        get_engine(),
        retriever,
        get_llm_client(s, "answer"),
        get_llm_client(s, "rewrite"),
        get_token_counter(s.embed_model).count,
    )


ServiceDep = Annotated[AnswerService, Depends(get_answer_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def _sse(event: Event) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], default=str)}\n\n"


def _start(
    service: AnswerService, req: ChatRequest, user: CurrentUser
) -> tuple[Event, Iterator[Event]]:
    """Run up to the first event before responding, so a bad conversation id is a 404 status,
    not an error inside a 200 stream."""
    events = service.stream(req.question, list(user.groups), req.conversation_id, owner_id=user.id)
    try:
        first = next(events)
    except ConversationScopeError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
    if first["event"] == "error":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, first["data"]["message"])
    return first, events


@router.post("/chat")
def chat(
    req: ChatRequest, user: Viewer, service: ServiceDep, settings: SettingsDep, stream: bool = True
):
    if not user.groups:  # nothing to search: answer without spending a model call
        raise HTTPException(status.HTTP_403_FORBIDDEN, "your account has no access groups")
    limiter.check(f"chat:{user.id}", settings.rate_limit_chat)
    first, events = _start(service, req, user)
    if not stream:
        done = next((e for e in events if e["event"] == "done"), None)
        if done is None:
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "no answer produced")
        return done["data"]

    def body() -> Iterator[str]:
        yield _sse(first)
        try:
            for event in events:
                yield _sse(event)
        except Exception:
            log.exception("answer stream failed")
            yield _sse({"event": "error", "data": {"message": "internal error"}})

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: UUID, user: Viewer, engine: EngineDep):
    with engine.connect() as conn:
        conv = conv_repo.get_conversation(conn, conversation_id)
        if conv is None or not conv_repo.same_scope(conv, list(user.groups), user.id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found")
        messages = conv_repo.list_messages(conn, conversation_id)
    return {
        "id": str(conv["id"]),
        "title": conv["title"],
        "created_at": conv["created_at"],
        "messages": [dict(m) for m in messages],
    }
