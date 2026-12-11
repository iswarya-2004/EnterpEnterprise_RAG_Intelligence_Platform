"""Chunking strategies, selected by config (FR-3)."""

from rag.ingestion.chunking.base import Chunker
from rag.ingestion.chunking.fixed import FixedChunker
from rag.ingestion.chunking.recursive import RecursiveChunker
from rag.ingestion.chunking.semantic import EmbedFn, SemanticChunker
from rag.ingestion.chunking.structure import StructureChunker
from rag.ingestion.tokens import TokenCounter

STRATEGIES = ("fixed", "recursive", "structure", "semantic")

__all__ = ["STRATEGIES", "Chunker", "get_chunker"]


def get_chunker(
    strategy: str,
    counter: TokenCounter,
    max_tokens: int,
    overlap: int,
    embed_fn: EmbedFn | None = None,
) -> Chunker:
    if strategy == "fixed":
        return FixedChunker(counter, max_tokens, overlap)
    if strategy == "recursive":
        return RecursiveChunker(counter, max_tokens, overlap)
    if strategy == "structure":
        return StructureChunker(counter, max_tokens, overlap)
    if strategy == "semantic":
        if embed_fn is None:
            raise ValueError("semantic chunking needs an embedding function")
        return SemanticChunker(counter, embed_fn, max_tokens)
    raise ValueError(f"unknown chunking strategy {strategy!r}; choose from {STRATEGIES}")
