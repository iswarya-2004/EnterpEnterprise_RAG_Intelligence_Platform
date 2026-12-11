"""Semantic chunking: embed every sentence and start a new chunk where the meaning shifts,
i.e. where the cosine distance between neighbouring sentences is among the largest in the doc.

Strength: topic-coherent chunks. Weakness: one embedding per sentence makes ingestion much
slower, and chunk sizes vary a lot. Headings always start a new chunk.
"""

import re
from collections.abc import Callable

import numpy as np

from rag.ingestion.chunking.base import Chunker, FlatText, Span, strip_span, token_windows
from rag.ingestion.models import Chunk, ParsedDocument
from rag.ingestion.tokens import TokenCounter

EmbedFn = Callable[[list[str]], np.ndarray]  # texts -> (n, dim) L2-normalised vectors

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n")


class SemanticChunker(Chunker):
    name = "semantic"

    def __init__(
        self,
        counter: TokenCounter,
        embed_fn: EmbedFn,
        max_tokens: int = 400,
        breakpoint_percentile: float = 85.0,
        min_tokens: int = 60,
    ):
        super().__init__(counter, max_tokens, overlap=0)
        self.embed_fn = embed_fn
        self.breakpoint_percentile = breakpoint_percentile
        self.min_tokens = min_tokens

    def describe(self) -> str:
        return f"{self.name}:max={self.max_tokens},pct={self.breakpoint_percentile:g}"

    def _units(self, flat: FlatText) -> tuple[list[Span], list[bool]]:
        """Sentence spans, and whether each one must start a new chunk (headings)."""
        spans: list[Span] = []
        hard: list[bool] = []
        for i, block in enumerate(flat.blocks):
            s, e = flat.span_of(i)
            if block.kind == "paragraph":
                pieces, start = [], s
                for m in _SENTENCE_END.finditer(flat.text, s, e):
                    pieces.append((start, m.start()))
                    start = m.end()
                pieces.append((start, e))
            else:
                pieces = [(s, e)]
            first = True
            for ps, pe in pieces:
                ps, pe = strip_span(flat.text, ps, pe)
                if ps >= pe:
                    continue
                for ws, we in token_windows(flat.text, ps, pe, self.counter, self.max_tokens, 0):
                    spans.append((ws, we))
                    hard.append(first and block.kind == "heading")
                    first = False
        return spans, hard

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        flat = FlatText(doc.blocks)
        spans, hard = self._units(flat)
        if not spans:
            return []
        vectors = self.embed_fn([flat.text[s:e] for s, e in spans])
        distances = 1.0 - np.sum(vectors[:-1] * vectors[1:], axis=1)  # cosine, unit vectors
        threshold = (
            np.percentile(distances, self.breakpoint_percentile) if len(distances) else np.inf
        )
        counts = [self.counter.count(flat.text[s:e]) for s, e in spans]

        groups: list[tuple[int, int]] = []  # [first, last] unit index per chunk
        start, size = 0, counts[0]
        for i in range(1, len(spans)):
            topic_shift = distances[i - 1] >= threshold and size >= self.min_tokens
            too_big = size + counts[i] + 1 > self.max_tokens
            if hard[i] or topic_shift or too_big:
                groups.append((start, i - 1))
                start, size = i, 0
            size += counts[i] + 1
        groups.append((start, len(spans) - 1))

        chunks = []
        for a, b in groups:
            # The sum of sentence counts can under-count by a token or two: split if needed.
            for s, e in token_windows(
                flat.text, spans[a][0], spans[b][1], self.counter, self.max_tokens, 0
            ):
                if c := self._chunk_from_span(flat, s, e):
                    chunks.append(c)
        return chunks
