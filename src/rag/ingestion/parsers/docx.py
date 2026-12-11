"""DOCX parser (Phase 1.1) using python-docx.

Walks the document body in order so tables stay where they are between paragraphs
(python-docx's `doc.paragraphs` and `doc.tables` are separate lists and lose that order).

Pages: a DOCX file has no fixed pages; the layout is computed by Word at render time. Word saves
`lastRenderedPageBreak` markers where pages broke when it last rendered the file, so we count
those. Files not saved by Word (generated ones) only have explicit page breaks. With neither,
page is None and citations show the section instead.
"""

import re
from pathlib import Path

import docx
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from rag.ingestion.cleaning import clean_table, clean_text
from rag.ingestion.models import Block, ParsedDocument, assign_sections

_HEADING_STYLE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)
_LIST_STYLE = re.compile(r"^list", re.IGNORECASE)
_RENDERED_BREAK = qn("w:lastRenderedPageBreak")
_BR = qn("w:br")
_TYPE = qn("w:type")


def _page_breaks(element, use_rendered: bool) -> int:
    if use_rendered:
        return sum(1 for _ in element.iter(_RENDERED_BREAK))
    return sum(1 for br in element.iter(_BR) if br.get(_TYPE) == "page")


def _table_to_markdown(table: Table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        prev_tc = None
        for cell in row.cells:
            if cell._tc is prev_tc:  # horizontally merged cell is returned once per grid column
                continue
            prev_tc = cell._tc
            cells.append(" ".join(cell.text.split()).replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def parse_docx(path: str | Path) -> ParsedDocument:
    path = Path(path)
    document: DocxDocument = docx.Document(str(path))
    body = document.element.body
    use_rendered = next(body.iter(_RENDERED_BREAK), None) is not None
    has_pages = use_rendered or any(br.get(_TYPE) == "page" for br in body.iter(_BR))

    page = 1
    blocks: list[Block] = []
    title = (document.core_properties.title or "").strip()
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, document)
            style = (para.style.name if para.style is not None else "") or ""
            text = clean_text(para.text)
            current = page if has_pages else None
            # A break inside this paragraph moves the *following* content to the next page.
            page += _page_breaks(child, use_rendered)
            if not text:
                continue
            if style.lower() == "title":
                title = title or text
                blocks.append(Block(text=text, page=current, kind="heading", level=1))
            elif m := _HEADING_STYLE.match(style):
                # Title is level 1, so "Heading 1" is level 2, etc.
                blocks.append(Block(text=text, page=current, kind="heading", level=int(m[1]) + 1))
            elif _LIST_STYLE.match(style):
                blocks.append(Block(text=f"- {text}", page=current))
            else:
                blocks.append(Block(text=text, page=current))
        elif child.tag == qn("w:tbl"):
            md = clean_table(_table_to_markdown(Table(child, document)))
            if md:
                blocks.append(Block(text=md, page=page if has_pages else None, kind="table"))
            page += _page_breaks(child, use_rendered)

    assign_sections(blocks)
    warnings = [] if has_pages else ["no page breaks in DOCX: page numbers unavailable"]
    return ParsedDocument(
        title=title or path.stem,
        source_type="docx",
        blocks=blocks,
        page_count=page if has_pages else None,
        warnings=warnings,
    )
