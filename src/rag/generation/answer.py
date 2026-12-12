"""Answering a question (Phase 4): rewrite -> retrieve -> context -> LLM -> check -> log.

`AnswerService.stream()` yields events, which the API sends as Server-Sent Events:

    meta     {conversation_id, question, standalone_query, sources: [{n, title, page, link}]}
    token    {text}                       zero or more, as the model writes
    replace  {text}                       the checked text, when it differs from what streamed
    done     {message_id, verdict, answer, citations, usage, timings_ms, ...}
    error    {message}                    invalid request (nothing was generated)

Refusals cost nothing: when retrieval finds nothing relevant (no chunk, or the top rerank score
below RERANK_MIN_SCORE) the refusal is returned without calling the LLM.

Post-checks (citations.py) run on the complete text: invalid [n] removed, unknown links removed,
an answer without any valid citation replaced by the refusal. Tokens already streamed cannot be
taken back, so the UI must show the `replace` text when it arrives.

If the LLM fails (timeout, provider down, retries exhausted), the answer falls back to the most
relevant passages themselves, cited, with a notice: the user still gets the sources.
"""

import logging
import time
from collections.abc import Iterator
from dataclasses import asdict
from typing import Any
from uuid import UUID

from sqlalchemy import Engine

from rag.config import Settings
from rag.conversation.memory import History, rewrite_query, summarize
from rag.db.repositories import conversations as conv_repo
from rag.generation.citations import check_answer, document_link
from rag.generation.llm_client import LLMClient, LLMDelta, LLMError, LLMResponse
from rag.generation.prompts import REFUSAL, load_prompt, neutralize_sources_tags
from rag.retrieval.context import Context, build_context
from rag.retrieval.retriever import Retriever

log = logging.getLogger(__name__)

FALLBACK_NOTICE = (
    "The answer service is unavailable right now. These passages from your documents look "
    "most relevant:"
)
FALLBACK_PASSAGES = 3
FALLBACK_CHARS = 300

Event = dict[str, Any]  # {"event": name, "data": {...}}


class ConversationScopeError(PermissionError):
    """The conversation does not exist for this caller (or was started with other groups)."""


def _event(name: str, **data: Any) -> Event:
    return {"event": name, "data": data}


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def fallback_answer(context: Context, texts: list[str]) -> str:
    lines = [FALLBACK_NOTICE, ""]
    for src, text in list(zip(context.sources, texts, strict=True))[:FALLBACK_PASSAGES]:
        snippet = " ".join(text.split())
        if len(snippet) > FALLBACK_CHARS:
            snippet = snippet[:FALLBACK_CHARS].rsplit(" ", 1)[0] + "…"
        where = f"{src.title}" + (f", p. {src.page}" if src.page else "")
        lines.append(f'- {where}: "{snippet}" [{src.n}]')
    return "\n".join(lines)


class AnswerService:
    def __init__(
        self,
        settings: Settings,
        engine: Engine,
        retriever: Retriever,
        llm: LLMClient,
        rewriter: LLMClient,
        count_tokens,
    ):
        self.settings = settings
        self.engine = engine
        self.retriever = retriever
        self.llm = llm
        self.rewriter = rewriter
        self.count_tokens = count_tokens
        self.prompt = load_prompt(settings.answer_prompt)

    # -- conversation -----------------------------------------------------------------------

    def _open_conversation(
        self, conversation_id: UUID | None, groups: list[str], question: str, owner_id
    ):
        with self.engine.begin() as conn:
            if conversation_id is None:
                cid = conv_repo.create_conversation(conn, groups, question, owner_id)
                return cid, History("", [])
            conv = conv_repo.get_conversation(conn, conversation_id)
            # Same error for missing / someone else's / other groups: no probing for ids.
            if conv is None or not conv_repo.same_scope(conv, groups, owner_id):
                raise ConversationScopeError("conversation not found")
            total = conv_repo.turn_count(conn, conversation_id)
            start = max(conv["summarized_turns"], total - self.settings.history_turns)
            recent = conv_repo.turns(conn, conversation_id, after=start)
            return conversation_id, History(conv["summary"], recent)

    def _maintain_summary(self, conversation_id: UUID) -> None:
        """Fold turns that left the history window into the summary (after the answer is
        sent, so it never adds to the user's wait)."""
        keep = self.settings.history_turns
        with self.engine.begin() as conn:
            conv = conv_repo.get_conversation(conn, conversation_id)
            total = conv_repo.turn_count(conn, conversation_id)
            upto = total - keep
            if conv is None or upto <= conv["summarized_turns"]:
                return
            old = conv_repo.turns(conn, conversation_id, after=conv["summarized_turns"], upto=upto)
        try:
            summary = summarize(self.rewriter, conv["summary"], old)
        except LLMError as e:
            log.warning("summary update failed for %s: %s", conversation_id, e)
            return
        with self.engine.begin() as conn:
            conv_repo.set_summary(conn, conversation_id, summary, upto)

    # -- answering --------------------------------------------------------------------------

    def stream(
        self,
        question: str,
        groups: list[str],
        conversation_id: UUID | None = None,
        *,
        owner_id: UUID | None = None,  # the authenticated user (None: CLI and evaluation)
        persist: bool = True,  # False: evaluation runs, nothing written to the database
    ) -> Iterator[Event]:
        t0 = time.perf_counter()
        timings: dict[str, Any] = {}
        question = " ".join(question.split())
        if not question:
            yield _event("error", message="question is empty")
            return

        if persist:
            conversation_id, history = self._open_conversation(
                conversation_id, groups, question, owner_id
            )
        else:
            history = History("", [])

        t = time.perf_counter()
        standalone, rewrite_info = rewrite_query(self.rewriter, question, history)
        timings["rewrite"] = _ms(time.perf_counter() - t)

        with self.engine.connect() as conn:
            result = self.retriever.retrieve(conn, standalone, groups)
        timings["retrieval"] = result.timings_ms
        context = build_context(result.hits, self.count_tokens, self.settings.context_max_tokens)
        hit_text = {h.chunk_id: h.content for h in result.hits}
        texts = [hit_text[s.chunk_id] for s in context.sources]

        yield _event(
            "meta",
            conversation_id=str(conversation_id) if conversation_id else None,
            question=question,
            standalone_query=standalone,
            sources=[
                {
                    "n": s.n,
                    "title": s.title,
                    "filename": s.filename,
                    "page": s.page,
                    "section": s.section,
                    "link": document_link(s.document_id, s.page),
                }
                for s in context.sources
            ],
        )

        ttft = None
        usage = None
        model = None
        reason = None
        streamed = ""
        if not context.sources or result.low_confidence:
            text, reason = REFUSAL, "no relevant passages"
            ttft = time.perf_counter() - t0
            yield _event("token", text=text)
            streamed = text
        else:
            messages = self.prompt.render(
                context=neutralize_sources_tags(context.text), question=standalone
            )
            parts: list[str] = []
            final: LLMResponse | None = None
            try:
                for ev in self.llm.stream(messages, max_tokens=self.settings.answer_max_tokens):
                    if isinstance(ev, LLMDelta):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(ev.text)
                        yield _event("token", text=ev.text)
                    else:
                        final = ev
            except LLMError as e:
                log.error("generation failed, answering with passages: %s", e)
                reason = f"llm error: {str(e)[:200]}"
            streamed = "".join(parts)
            if final is not None:
                usage = asdict(final.usage)
                model = final.model
                timings["llm_ttft"] = _ms(final.ttft_s) if final.ttft_s is not None else None
                timings["llm_total"] = _ms(final.latency_s)
                if final.stop_reason == "refusal":  # provider safety decline
                    reason = "provider refusal"
            text = streamed if final is not None else fallback_answer(context, texts)

        checked = check_answer(text, context.sources, texts)
        verdict = checked.verdict
        if reason and reason.startswith("llm error"):
            verdict = "fallback"
        elif reason == "provider refusal" or verdict == "ungrounded":
            checked.text, checked.citations = REFUSAL, []
            verdict = "refusal" if reason == "provider refusal" else "ungrounded"
        if checked.text != streamed:
            yield _event("replace", text=checked.text)

        timings["ttft"] = _ms(ttft) if ttft is not None else None
        timings["total"] = _ms(time.perf_counter() - t0)
        citations = [asdict(c) for c in checked.citations]
        meta = {
            "standalone_query": standalone,
            "rewrite": rewrite_info,
            "retrieval": {
                "config": self.retriever.config.describe(),
                "low_confidence": result.low_confidence,
                "top_score": result.top_score,
                "chunks": [
                    {"chunk_id": h.chunk_id, "score": round(h.score, 4)} for h in result.hits
                ],
            },
            "context": {
                "sources": [s.chunk_id for s in context.sources],
                "tokens": context.tokens,
                "dropped_duplicates": context.dropped_duplicates,
                "dropped_budget": context.dropped_budget,
            },
            "prompt": {"name": self.prompt.name, "sha": self.prompt.sha},
            "model": model,
            "usage": usage,
            "reason": reason,
            "raw_answer": streamed if streamed != checked.text else None,
            "checks": {
                "invalid_citations": checked.invalid_citations,
                "removed_links": checked.removed_links,
                "sentences": checked.sentences,
                "cited_sentences": checked.cited_sentences,
            },
            "timings_ms": timings,
        }
        message_id = None
        if persist:
            with self.engine.begin() as conn:
                message_id = conv_repo.add_turn(
                    conn, conversation_id, question, checked.text, verdict, citations, meta
                )
        yield _event(
            "done",
            message_id=message_id,
            conversation_id=str(conversation_id) if conversation_id else None,
            verdict=verdict,
            answer=checked.text,
            citations=citations,
            standalone_query=standalone,
            usage=usage,
            model=model,
            timings_ms=timings,
            sources=[{"n": src.n, "chunk_id": src.chunk_id} for src in context.sources],
            source_texts=texts if not persist else None,  # eval only: what the model read
        )
        if not persist:
            return
        try:
            self._maintain_summary(conversation_id)
        except Exception:  # never fail a delivered answer on housekeeping
            log.exception("summary maintenance failed for %s", conversation_id)
