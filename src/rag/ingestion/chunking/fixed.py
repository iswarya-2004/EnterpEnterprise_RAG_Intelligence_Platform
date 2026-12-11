"""Fixed-size chunking: windows of N tokens with M tokens of overlap.

Strength: simple, predictable sizes. Weakness: cuts sentences, tables and sections anywhere;
the overlap reduces (does not remove) the chance that an answer is split across two chunks.
"""

from rag.ingestion.chunking.base import Chunker, FlatText, token_windows
from rag.ingestion.models import Chunk, ParsedDocument


class FixedChunker(Chunker):
    name = "fixed"

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        flat = FlatText(doc.blocks)
        spans = token_windows(
            flat.text, 0, len(flat.text), self.counter, self.max_tokens, self.overlap
        )
        return [c for s, e in spans if (c := self._chunk_from_span(flat, s, e))]
