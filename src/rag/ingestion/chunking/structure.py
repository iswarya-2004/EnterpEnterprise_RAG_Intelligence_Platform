"""Structure-aware chunking: chunks never cross a section boundary, and each chunk starts with
its heading path ("Acme Parental Leave Policy 2026 > 2. Eligibility > 2.2 Contractors").

Why the prefix: a chunk saying "They are not eligible" means nothing alone; with its heading
path both the embedding and keyword search know who "they" are (contextual chunk headers).

- Paragraphs and tables are packed whole into chunks while they fit.
- A paragraph too big for one chunk is split recursively; a big table is split by rows with
  its header row repeated, so every piece is still a readable table.
- Tiny sections (a heading and one line) are merged into the next section instead of becoming
  near-empty chunks.
"""

from dataclasses import dataclass
from itertools import groupby

from rag.ingestion.chunking.base import Chunker, recursive_spans
from rag.ingestion.models import Block, Chunk, ParsedDocument

MIN_SECTION_TOKENS = 40
MAX_HEADER_TOKENS = 64


@dataclass
class _Unit:
    text: str
    page: int | None
    tokens: int


class StructureChunker(Chunker):
    name = "structure"

    def describe(self) -> str:
        return f"{self.name}:max={self.max_tokens}"  # no overlap: sections are self-contained

    def _header(self, title: str, section: tuple[str, ...]) -> str:
        parts = list(section)
        if not parts or parts[0] != title:
            parts.insert(0, title)
        header = " > ".join(parts)
        if self.counter.count(header) > MAX_HEADER_TOKENS and len(parts) > 2:
            header = f"{parts[0]} > ... > {parts[-1]}"
        return header

    def _split_text(self, text: str, page: int | None, budget: int) -> list[_Unit]:
        spans = recursive_spans(text, 0, len(text), self.counter, budget)
        pieces = [text[s:e].strip() for s, e in spans]
        return [_Unit(p, page, self.counter.count(p)) for p in pieces if p]

    def _units(self, block: Block, budget: int) -> list[_Unit]:
        n = self.counter.count(block.text)
        if n <= budget:
            return [_Unit(block.text, block.page, n)]
        if block.kind != "table":
            return self._split_text(block.text, block.page, budget)
        # Table: groups of rows, each with the header row repeated.
        lines = block.text.split("\n")
        head, rows = lines[:2], lines[2:]
        groups, current = [], list(head)
        for row in rows:
            if len(current) > 2 and self.counter.count("\n".join([*current, row])) > budget:
                groups.append("\n".join(current))
                current = [*head, row]
            else:
                current.append(row)
        groups.append("\n".join(current))
        units = []
        for text in groups:
            count = self.counter.count(text)
            if count <= budget:
                units.append(_Unit(text, block.page, count))
            else:  # header + one huge row: no row boundary left, split as text
                units.extend(self._split_text(text, block.page, budget))
        return units

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        sections = [(sec, list(blocks)) for sec, blocks in groupby(doc.blocks, lambda b: b.section)]
        carry: list[Block] = []  # tiny sections waiting to be merged into the next one
        for idx, (section, blocks) in enumerate(sections):
            own = [b for b in blocks if b.kind != "heading"]
            if not own:
                continue  # heading only: its title is in its children's path anyway
            body = carry + own
            # Merge a tiny section forward only into a sibling or its own child, whose header
            # is still truthful. Never across parents: "3.2 Rollback" must not be cited as
            # "4. Escalation".
            nxt = next(
                (s for s, bl in sections[idx + 1 :] if any(b.kind != "heading" for b in bl)), None
            )
            tiny = sum(self.counter.count(b.text) for b in body) < MIN_SECTION_TOKENS
            if tiny and nxt is not None and nxt[: max(len(section) - 1, 0)] == section[:-1]:
                heading = [Block(text=section[-1], page=own[0].page)] if section else []
                carry = [*carry, *heading, *own]
                continue
            carry = []

            header = self._header(doc.title, section)
            budget = self.max_tokens - self.counter.count(header) - 4  # "\n\n" joins
            units = [u for b in body for u in self._units(b, budget)]
            current: list[_Unit] = []
            for unit in units:
                if current and sum(u.tokens for u in current) + unit.tokens + 2 > budget:
                    chunks.append(self._make(header, section, current))
                    current = []
                current.append(unit)
            if current:
                chunks.append(self._make(header, section, current))
        return chunks

    def _make(self, header: str, section: tuple[str, ...], units: list[_Unit]) -> Chunk:
        text = header + "\n\n" + "\n\n".join(u.text for u in units)
        count = self.counter.count(text)
        if count > self.max_tokens:  # sum of parts under-counted: should not happen, never ship it
            raise AssertionError(f"structure chunk has {count} > {self.max_tokens} tokens")
        pages = [u.page for u in units if u.page is not None]
        return Chunk(
            text=text,
            token_count=count,
            page=pages[0] if pages else None,
            page_end=pages[-1] if pages else None,
            section=" > ".join(section) or None,
            metadata={"header": header},
        )
