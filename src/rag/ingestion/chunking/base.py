"""Shared chunking machinery.

Chunkers work on character spans of one flattened document string, so every chunk can be mapped
back to the block (and therefore page and section) it starts and ends in.
"""

from abc import ABC, abstractmethod
from bisect import bisect_right

from rag.ingestion.models import Block, Chunk, ParsedDocument
from rag.ingestion.tokens import TokenCounter

BLOCK_SEP = "\n\n"
# Coarse to fine: paragraphs, lines, sentences, clauses, words.
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]

Span = tuple[int, int]


class FlatText:
    """All blocks joined with blank lines, plus a position -> block index."""

    def __init__(self, blocks: list[Block]):
        self.blocks = blocks
        self.starts: list[int] = []
        pos = 0
        for b in blocks:
            self.starts.append(pos)
            pos += len(b.text) + len(BLOCK_SEP)
        self.text = BLOCK_SEP.join(b.text for b in blocks)

    def block_at(self, pos: int) -> Block:
        return self.blocks[max(0, bisect_right(self.starts, pos) - 1)]

    def span_of(self, i: int) -> Span:
        return self.starts[i], self.starts[i] + len(self.blocks[i].text)


def strip_span(text: str, s: int, e: int) -> Span:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def token_windows(
    text: str, s: int, e: int, counter: TokenCounter, max_tokens: int, overlap: int
) -> list[Span]:
    """Cut text[s:e] into windows of at most max_tokens tokens, `overlap` tokens shared between
    neighbours. Cuts fall on token boundaries (never inside a word piece's characters)."""
    offs = counter.offsets(text[s:e])
    spans: list[Span] = []
    i, n = 0, len(offs)
    while i < n:
        j = min(i + max_tokens, n)
        # Re-tokenising a slice can differ by a token at the edges: shrink until it truly fits.
        while j - i > 1 and counter.count(text[s + offs[i][0] : s + offs[j - 1][1]]) > max_tokens:
            j -= 1
        spans.append((s + offs[i][0], s + offs[j - 1][1]))
        if j >= n:
            break
        i = max(i + 1, j - overlap)
    return spans


def recursive_spans(
    text: str,
    s: int,
    e: int,
    counter: TokenCounter,
    max_tokens: int,
    separators: list[str] = SEPARATORS,
) -> list[Span]:
    """Split text[s:e] on the coarsest separator present until every piece fits.
    Separators stay attached to the left piece, so pieces tile the span exactly."""
    if counter.count(text[s:e]) <= max_tokens:
        return [(s, e)]
    for k, sep in enumerate(separators):
        if text.find(sep, s, e) == -1:
            continue
        pieces: list[Span] = []
        start = s
        while (idx := text.find(sep, start, e)) != -1:
            pieces.append((start, idx + len(sep)))
            start = idx + len(sep)
        if start < e:
            pieces.append((start, e))
        out: list[Span] = []
        for ps, pe in pieces:
            out.extend(recursive_spans(text, ps, pe, counter, max_tokens, separators[k + 1 :]))
        return out
    return token_windows(text, s, e, counter, max_tokens, 0)  # one giant "word"


def merge_spans(
    text: str, spans: list[Span], counter: TokenCounter, max_tokens: int, overlap: int
) -> list[Span]:
    """Greedily join adjacent small spans into chunks of at most max_tokens; the next chunk
    starts with trailing spans of the previous one worth up to `overlap` tokens."""
    counts = [counter.count(text[a:b]) for a, b in spans]
    out: list[Span] = []
    i, n = 0, len(spans)
    while i < n:
        j, total = i, 0
        while j < n and total + counts[j] <= max_tokens:
            total += counts[j]
            j += 1
        j = max(j, i + 1)
        while j - i > 1 and counter.count(text[spans[i][0] : spans[j - 1][1]]) > max_tokens:
            j -= 1
        out.append((spans[i][0], spans[j - 1][1]))
        if j >= n:
            break
        k, carried = j, 0
        while k - 1 > i and carried + counts[k - 1] <= overlap:
            carried += counts[k - 1]
            k -= 1
        i = k
    return out


class Chunker(ABC):
    name: str

    def __init__(self, counter: TokenCounter, max_tokens: int = 400, overlap: int = 50):
        if not 0 < max_tokens <= counter.model_limit:
            raise ValueError(f"max_tokens must be in 1..{counter.model_limit} for this model")
        if not 0 <= overlap < max_tokens:
            raise ValueError("overlap must be >= 0 and smaller than max_tokens")
        self.counter = counter
        self.max_tokens = max_tokens
        self.overlap = overlap

    def describe(self) -> str:
        """Stored on each document, so every chunk can be traced to the config that made it."""
        return f"{self.name}:max={self.max_tokens},overlap={self.overlap}"

    @abstractmethod
    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...

    def _chunk_from_span(self, flat: FlatText, s: int, e: int, **metadata) -> Chunk | None:
        s, e = strip_span(flat.text, s, e)
        if s >= e:
            return None
        first, last = flat.block_at(s), flat.block_at(e - 1)
        text = flat.text[s:e]
        return Chunk(
            text=text,
            token_count=self.counter.count(text),
            page=first.page,
            page_end=last.page,
            section=" > ".join(first.section) or None,
            metadata=metadata,
        )
