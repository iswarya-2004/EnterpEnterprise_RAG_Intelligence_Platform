"""Recursive chunking: split on paragraphs, then lines, sentences, clauses, words, until every
piece fits; then merge neighbours back up to the size limit (with overlap).

Strength: keeps natural units together. Weakness: ignores document structure, so one chunk
can end one section and start the next.
"""

from rag.ingestion.chunking.base import Chunker, FlatText, merge_spans, recursive_spans
from rag.ingestion.models import Chunk, ParsedDocument


class RecursiveChunker(Chunker):
    name = "recursive"

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        flat = FlatText(doc.blocks)
        pieces = recursive_spans(flat.text, 0, len(flat.text), self.counter, self.max_tokens)
        spans = merge_spans(flat.text, pieces, self.counter, self.max_tokens, self.overlap)
        return [c for s, e in spans if (c := self._chunk_from_span(flat, s, e))]
