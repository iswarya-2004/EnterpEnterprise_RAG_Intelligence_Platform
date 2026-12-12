"""/chat: ask a question, get a streamed, cited answer (Phase 4.3); /conversations: history.

    POST /chat            {"question": "...", "conversation_id": null, "access_groups": ["hr"]}
                          -> text/event-stream (event: meta | token | replace | done | error)
    POST /chat?stream=false  -> the `done` event as JSON (scripts, tests)
    GET  /conversations/{id}?access_groups=hr

TEMPORARY (until Phase 5): the caller states its own access groups in the request. That is
only acceptable on a developer machine, so it is refused when ENVIRONMENT=prod; Phase 5 takes
the groups from a verified JWT instead and removes the field.
"""

import json
import logging
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag.api.routes.documents import GROUP_PATTERN
from rag.config import Settings, get_settings
from rag.conversation.memory import MAX_QUESTION_CHARS
from rag.db.repositories import conversations as conv_repo
from rag.db.session import get_engine
from rag.generation.answer import AnswerService, ConversationScopeError, Event

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

Group = Annotated[str, Field(pattern=GROUP_PATTERN)]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    conversation_id: UUID | None = None
    access_groups: list[Group] = Field(min_length=1, max_length=20)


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


def _check_dev_only(settings: Settings) -> None:
    if settings.environment == "prod":
        raise HTTPException(
            status.HTTP_501_NOT_IMPLEMENTED,
            "self-declared access groups are disabled in prod; authentication arrives in Phase 5",
        )


def _sse(event: Event) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], default=str)}\n\n"


def _start(service: AnswerService, req: ChatRequest) -> tuple[Event, Iterator[Event]]:
    """Run up to the first event before responding, so a bad conversation id is a 404 status,
    not an error inside a 200 stream."""
    events = service.stream(req.question, req.access_groups, req.conversation_id)
    try:
        first = next(events)
    except ConversationScopeError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
    if first["event"] == "error":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, first["data"]["message"])
    return first, events


@router.post("/chat")
def chat(req: ChatRequest, service: ServiceDep, settings: SettingsDep, stream: bool = True):
    _check_dev_only(settings)
    first, events = _start(service, req)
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
def get_conversation(
    conversation_id: UUID,
    access_groups: Annotated[list[Group], Query(min_length=1)],
    settings: SettingsDep,
):
    _check_dev_only(settings)
    with get_engine().connect() as conn:
        conv = conv_repo.get_conversation(conn, conversation_id)
        if conv is None or not conv_repo.same_scope(conv, access_groups):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation not found")
        messages = conv_repo.list_messages(conn, conversation_id)
    return {
        "id": str(conv["id"]),
        "title": conv["title"],
        "created_at": conv["created_at"],
        "messages": [dict(m) for m in messages],
    }
