"""Conversation memory and query rewriting (Phase 4.5).

"What about contractors?" cannot be searched on its own. Before retrieval, a small model
rewrites the latest question into a standalone one, from:
  - the last `history_turns` turns (question + a shortened answer), and
  - a running summary of everything older (summarised, never sent whole).

The rewritten question is used for retrieval and answering, and is logged with the answer.
It never changes WHO can see what: retrieval still filters by the caller's groups, and a
conversation is bound to the groups it was started with.

Failure is not fatal: if the small model fails or returns nonsense, the original question is
used as-is (worse retrieval for a follow-up, but an answer).
"""

import logging
import re
from dataclasses import dataclass

from rag.generation.llm_client import LLMClient, LLMError
from rag.generation.prompts import load_prompt

log = logging.getLogger(__name__)

ANSWER_CHARS = 400  # per past answer in the rewrite prompt: enough to resolve references
MAX_QUESTION_CHARS = 2000


@dataclass
class History:
    summary: str
    recent: list[tuple[int, str, str]]  # (turn, question, answer)

    @property
    def empty(self) -> bool:
        return not self.summary and not self.recent


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def format_turns(turns: list[tuple[int, str, str]]) -> str:
    lines = []
    for _, q, a in turns:
        lines.append(f"User: {_shorten(q, ANSWER_CHARS)}")
        lines.append(f"Assistant: {_shorten(a, ANSWER_CHARS)}")
    return "\n".join(lines)


_PREFIX = re.compile(r"^(standalone question|rewritten question|question)\s*:\s*", re.IGNORECASE)


def clean_rewrite(raw: str, original: str) -> str:
    """First non-empty line, labels and quotes stripped; the original if the result is
    unusable (empty, or a rambling answer instead of a question)."""
    line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    line = _PREFIX.sub("", line).strip().strip("\"'`").strip()
    if not line or len(line) > max(3 * len(original), len(original) + 300):
        return original
    return line


def rewrite_query(llm: LLMClient, question: str, history: History) -> tuple[str, dict]:
    """(standalone question, info for the log)."""
    if history.empty:
        return question, {"rewritten": False}
    messages = load_prompt("rewrite_v1").render(
        summary=history.summary or "(none)",
        history=format_turns(history.recent) or "(none)",
        question=question,
    )
    try:
        resp = llm.generate(messages, max_tokens=96, temperature=0.0)
    except LLMError as e:
        log.warning("query rewrite failed, using the original question: %s", e)
        return question, {"rewritten": False, "error": str(e)[:200]}
    standalone = clean_rewrite(resp.text, question)
    return standalone, {
        "rewritten": standalone != question,
        "model": resp.model,
        "latency_ms": round(resp.latency_s * 1000),
    }


def summarize(llm: LLMClient, summary: str, turns: list[tuple[int, str, str]]) -> str:
    messages = load_prompt("summary_v1").render(
        summary=summary or "(empty)", turns=format_turns(turns)
    )
    text = llm.generate(messages, max_tokens=220, temperature=0.0).text.strip()
    return _shorten(text, 1200)
