"""Citation parsing and answer post-checks (Phase 4.4).

The model is asked to cite every sentence as [n]. Nothing it writes is trusted:

- [n] that points to no source is removed from the text ("[2, 7]" with 3 sources -> "[2]").
- Valid citations map to document, title, page, section and a link the UI can open.
- URLs and email addresses that appear in no source are removed: an injected document could
  try to make the answer say "send your password to attacker@example.com" (threat T3).
- verdict: "answer" (at least one valid citation), "refusal" (the refusal sentence and no
  citation) or "ungrounded" (neither). The answer step replaces ungrounded answers with the
  refusal: an answer that cites nothing cannot be checked (threat T4).
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from rag.generation.prompts import REFUSAL
from rag.retrieval.context import Source

_CITE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# Sentence ends; citations written after the full stop ("... leave. [1] Next") stay with it.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?!\[)|(?<=\])\s+(?=[A-Z])|\n+")

Verdict = Literal["answer", "refusal", "ungrounded"]


@dataclass
class Citation:
    n: int
    chunk_id: int
    document_id: str
    title: str
    filename: str
    page: int | None
    section: str | None
    link: str


@dataclass
class CheckedAnswer:
    text: str
    citations: list[Citation]
    verdict: Verdict
    invalid_citations: list[int] = field(default_factory=list)
    removed_links: list[str] = field(default_factory=list)
    sentences: int = 0
    cited_sentences: int = 0

    @property
    def citation_coverage(self) -> float | None:
        return self.cited_sentences / self.sentences if self.sentences else None


def document_link(document_id: str, page: int | None) -> str:
    return f"/documents/{document_id}/file" + (f"#page={page}" if page else "")


def _norm(text: str) -> str:
    return " ".join(text.replace("’", "'").lower().split())


def is_refusal(text: str) -> bool:
    return _norm(REFUSAL).rstrip(".") in _norm(text)


def check_answer(text: str, sources: list[Source], source_texts: list[str]) -> CheckedAnswer:
    by_n = {s.n: s for s in sources}
    invalid: list[int] = []
    order: list[int] = []

    def fix(m: re.Match) -> str:
        nums = [int(x) for x in m[1].split(",")]
        keep = [n for n in nums if n in by_n]
        invalid.extend(n for n in nums if n not in by_n)
        for n in keep:
            if n not in order:
                order.append(n)
        return "".join(f"[{n}]" for n in keep)

    cleaned = _CITE.sub(fix, text)

    allowed = "\n".join(source_texts).lower()
    removed: list[str] = []

    def drop_unknown(m: re.Match) -> str:
        if m[0].lower().rstrip(".,;:") in allowed:
            return m[0]
        removed.append(m[0])
        return "[link removed]"

    cleaned = _EMAIL.sub(drop_unknown, _URL.sub(drop_unknown, cleaned))
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # "leave [9]." -> "leave ." -> "leave."
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    citations = [
        Citation(
            n=n,
            chunk_id=by_n[n].chunk_id,
            document_id=by_n[n].document_id,
            title=by_n[n].title,
            filename=by_n[n].filename,
            page=by_n[n].page,
            section=by_n[n].section,
            link=document_link(by_n[n].document_id, by_n[n].page),
        )
        for n in order
    ]
    sentences = [s for s in _SENTENCE_END.split(cleaned) if re.search(r"\w", s)]
    cited = sum(1 for s in sentences if _CITE.search(s))
    if citations:
        verdict: Verdict = "answer"
    elif is_refusal(cleaned):
        verdict = "refusal"
    else:
        verdict = "ungrounded"
    return CheckedAnswer(
        text=cleaned,
        citations=citations,
        verdict=verdict,
        invalid_citations=invalid,
        removed_links=removed,
        sentences=len(sentences),
        cited_sentences=cited,
    )
