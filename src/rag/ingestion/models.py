"""Data passed between ingestion stages: parser -> cleaning -> chunker -> embedder -> DB."""

from dataclasses import dataclass, field
from typing import Literal

BlockKind = Literal["heading", "paragraph", "table"]


@dataclass
class Block:
    """One unit of document text in reading order: a heading, a paragraph or a table."""

    text: str
    page: int | None  # 1-based; None when the format has no pages (DOCX without page breaks)
    kind: BlockKind = "paragraph"
    level: int = 0  # heading level (1 = top); 0 for non-headings
    section: tuple[str, ...] = ()  # heading path this block sits under, set by assign_sections


@dataclass
class ParsedDocument:
    title: str
    source_type: Literal["pdf", "docx"]
    blocks: list[Block]
    page_count: int | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    """What gets embedded and stored. `text` is exactly what the embedding model sees."""

    text: str
    token_count: int
    page: int | None  # page where the chunk starts (used for citations)
    page_end: int | None
    section: str | None  # "Chapter > Section" path, for display and keyword search
    metadata: dict = field(default_factory=dict)


def assign_sections(blocks: list[Block]) -> None:
    """Fill each block's `section` with the path of headings above it (in place).

    A heading of level L closes every open heading of level >= L, like an outline:
    H1 A, H2 B, H2 C  ->  C sits under (A, C), not (A, B, C).
    """
    stack: list[tuple[int, str]] = []
    for block in blocks:
        if block.kind == "heading":
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text))
        block.section = tuple(title for _, title in stack)
