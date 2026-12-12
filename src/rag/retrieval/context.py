"""Context builder (Phase 3.6): turn ranked chunks into the numbered sources the LLM will read.

    [1] Employee Handbook > Leave > Parental leave (acme_hr_handbook.docx, p. 4)
    Contractors are not eligible for paid parental leave...

- Token budget: chunks are added best-first until the next one would not fit; a chunk that does
  not fit is skipped (a later, shorter one may), never cut in half mid-sentence.
- Dedup: overlapping chunkers produce neighbours that repeat each other; a chunk whose words are
  mostly (>= 80%) already in a selected chunk from the same document adds nothing and is dropped.
- [n] numbers are what the model cites; `sources` maps them back to chunks for the API response.

Tokens are counted with the embedding tokenizer. The LLM's tokenizer differs (qwen2.5 counts
English at a similar rate), so the budget is an estimate: leave headroom in the prompt.
"""

import re
from dataclasses import dataclass

from rag.retrieval.semantic import SearchHit

DUPLICATE_OVERLAP = 0.8


@dataclass
class Source:
    n: int
    chunk_id: int
    document_id: str
    filename: str
    title: str
    page: int | None
    section: str | None
    score: float


@dataclass
class Context:
    text: str
    sources: list[Source]
    tokens: int
    dropped_duplicates: int
    dropped_budget: int


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _header(n: int, hit: SearchHit) -> str:
    where = hit.filename + (f", p. {hit.page}" if hit.page else "")
    label = hit.section or hit.title
    return f"[{n}] {label} ({where})"


def build_context(hits: list[SearchHit], count_tokens, max_tokens: int) -> Context:
    blocks: list[str] = []
    sources: list[Source] = []
    kept_words: list[tuple[str, set[str]]] = []  # (document_id, words) of selected chunks
    used = dups = over = 0
    for hit in hits:
        words = _words(hit.content)
        if words and any(
            doc == hit.document_id and len(words & seen) / len(words) >= DUPLICATE_OVERLAP
            for doc, seen in kept_words
        ):
            dups += 1
            continue
        n = len(sources) + 1
        block = f"{_header(n, hit)}\n{hit.content.strip()}"
        cost = count_tokens(block) + 2  # + the blank line between blocks
        if used + cost > max_tokens:
            over += 1
            continue
        used += cost
        blocks.append(block)
        kept_words.append((hit.document_id, words))
        sources.append(
            Source(
                n=n,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                filename=hit.filename,
                title=hit.title,
                page=hit.page,
                section=hit.section,
                score=hit.score,
            )
        )
    return Context("\n\n".join(blocks), sources, used, dups, over)
