"""PDF parser (Phase 1.1) using PyMuPDF.

Output: blocks in reading order with page numbers, heading levels and tables as Markdown.

Headings come from the PDF's bookmarks (table of contents) when it has them: authors set those
deliberately, so they beat guessing. Without bookmarks, headings are guessed from font size.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import pymupdf

from rag.ingestion.cleaning import (
    MarginCandidate,
    clean_table,
    clean_text,
    find_repeated_margins,
    margin_key,
    normalize_unicode,
)
from rag.ingestion.models import Block, ParsedDocument, assign_sections

# Fewer extractable characters per page than this = probably a scanned (image-only) PDF.
MIN_CHARS_PER_PAGE = 50
MARGIN_BAND = 0.10  # top/bottom 10 % of the page height is where running headers/footers live
EDGE_BLOCKS = 1  # ...and so are the first/last block of a page (2 dropped real headings
# on short pages: "3. Topic 3" repeats on every page once digits are ignored)
MIN_RULING_ITEMS = 8  # a page needs this many drawn lines/rectangles before we look for tables
_BOLD_FLAG = 16

# Leading section numbers: "2.2.3.", "1)", "A.", "IV:", "Appendix B." (bookmarks often omit them)
_NUMBERING = re.compile(
    r"^\s*(?:(?:appendix|section|chapter|part)\s+)?"
    r"(?:\d+(?:\.\d+)*[.):]?|[A-Z][.):]|[IVXLC]+[.):])\s+",
    re.IGNORECASE,
)


class UnparseableDocumentError(ValueError):
    """The file is valid but has no usable text (e.g. scanned PDF). Ingestion must fail loudly."""


@dataclass
class _RawBlock:
    page: int
    lines: list[str]
    size: float  # dominant font size
    bold: bool
    y0: float
    y1: float
    page_height: float
    is_table: bool = False
    edge: bool = False  # among the first/last EDGE_BLOCKS text blocks of its page
    level: int = 0  # heading level once detected

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def in_margin(self) -> bool:
        band = MARGIN_BAND * self.page_height
        in_band = self.y1 <= band or self.y0 >= self.page_height - band
        return in_band or self.edge


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_unicode(text).lower())


def _title_key(text: str) -> str:
    return _norm(_NUMBERING.sub("", normalize_unicode(text).strip(), count=1))


def _overlaps(rect: tuple, box: tuple) -> bool:
    x0, y0, x1, y1 = rect
    bx0, by0, bx1, by1 = box
    ix = max(0.0, min(x1, bx1) - max(x0, bx0))
    iy = max(0.0, min(y1, by1) - max(y0, by0))
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    return ix * iy / area > 0.5


def _ruling_items(page: pymupdf.Page) -> int:
    """Number of straight lines and rectangles drawn on the page (table borders)."""
    return sum(1 for d in page.get_drawings() for item in d["items"] if item[0] in ("l", "re"))


def _extract_page(page: pymupdf.Page, page_no: int, find_tables: bool) -> list[_RawBlock]:
    height = page.rect.height
    blocks: list[_RawBlock] = []
    table_boxes: list[tuple] = []
    # find_tables costs 1-10 s per page; counting drawings costs ~3 ms. Ruled tables are drawn
    # with many lines/rectangles, so only pages that have them are searched. Borderless tables
    # are missed (their text is still extracted as paragraphs): see docs/ingestion.md.
    if find_tables and _ruling_items(page) >= MIN_RULING_ITEMS:
        for table in page.find_tables(strategy="lines_strict").tables:
            md = table.to_markdown(clean=False)
            if md.count("\n") < 2:  # header + separator only: not a real table
                continue
            box = tuple(table.bbox)
            table_boxes.append(box)
            blocks.append(_RawBlock(page_no, [md], 0.0, False, box[1], box[3], height, True))

    text_blocks: list[_RawBlock] = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        if b.get("type") != 0:  # 1 = image block
            continue
        if any(_overlaps(b["bbox"], box) for box in table_boxes):
            continue  # already captured as part of a table
        sizes: Counter[float] = Counter()
        bold_chars = 0
        lines = []
        for line in b["lines"]:
            spans = line["spans"]
            text = "".join(s["text"] for s in spans)
            if text.strip():
                lines.append(text)
            for s in spans:
                n = len(s["text"].strip())
                sizes[round(s["size"], 1)] += n
                if s["flags"] & _BOLD_FLAG:
                    bold_chars += n
        total = sum(sizes.values())
        if not lines or total == 0:
            continue
        _, y0, _, y1 = b["bbox"]
        size = sizes.most_common(1)[0][0]
        text_blocks.append(_RawBlock(page_no, lines, size, bold_chars > total / 2, y0, y1, height))

    for i, rb in enumerate(text_blocks):
        rb.edge = i < EDGE_BLOCKS or i >= len(text_blocks) - EDGE_BLOCKS
    blocks.extend(text_blocks)
    blocks.sort(key=lambda r: r.y0)  # tables and text interleaved in vertical order
    return blocks


def _apply_toc(raw: list[_RawBlock], toc: list) -> list[_RawBlock]:
    """Find each bookmark title on its page and mark it as a heading.

    A heading is often the first line(s) of a block that continues with body text
    ("2.2.2. / Authenticator and Verifier Requirements / Authenticators used at AAL2 SHALL..."),
    so the leading 1-3 lines are compared, and a match is split off into its own block.
    """
    pending: dict[int, list[tuple[int, str]]] = {}
    for level, title, page in toc:
        if page >= 1 and (key := _title_key(title)):
            pending.setdefault(page, []).append((level, key))

    out: list[_RawBlock] = []
    for rb in raw:
        titles = pending.get(rb.page)
        if rb.is_table or not titles:
            out.append(rb)
            continue
        matched = None
        for k in range(1, min(3, len(rb.lines)) + 1):
            key = _title_key(" ".join(rb.lines[:k]))
            if not key:
                continue
            for j, (level, title) in enumerate(titles):
                whole = key == title
                split_title = k == len(rb.lines) and len(key) >= 10 and title.startswith(key)
                if whole or split_title:
                    matched = (k, level, j)
                    break
            if matched:
                break
        if not matched:
            out.append(rb)
            continue
        k, level, j = matched
        titles.pop(j)
        out.append(replace(rb, lines=rb.lines[:k], level=level))
        if rb.lines[k:]:
            out.append(replace(rb, lines=rb.lines[k:], level=0, edge=False))
    return out


def _apply_font_headings(raw: list[_RawBlock]) -> None:
    """No bookmarks: a short block in a font clearly larger than body text is a heading.
    Bigger font = higher level (1 = largest)."""
    sizes: Counter[float] = Counter()
    for rb in raw:
        if not rb.is_table:
            sizes[rb.size] += len(rb.text)
    if not sizes:
        return
    body = sizes.most_common(1)[0][0]
    candidates = {
        i: rb.size
        for i, rb in enumerate(raw)
        if not rb.is_table
        and len(rb.text) <= 150
        and len(rb.lines) <= 3
        and len(re.findall(r"[A-Za-z]", rb.text)) >= 3  # not a bullet glyph or page number
        and (rb.size >= body + 1.5 or (rb.bold and rb.size >= body and len(rb.text) <= 80))
        and not rb.text.rstrip().endswith((".", ",", ";"))
    }
    levels = {s: n for n, s in enumerate(sorted(set(candidates.values()), reverse=True), start=1)}
    for i, size in candidates.items():
        raw[i].level = min(levels[size], 4)


def parse_pdf(path: str | Path, *, find_tables: bool = True) -> ParsedDocument:
    path = Path(path)
    with pymupdf.open(path) as doc:
        page_count = len(doc)
        raw: list[_RawBlock] = []
        for page_no, page in enumerate(doc, start=1):
            raw.extend(_extract_page(page, page_no, find_tables))
        toc = doc.get_toc(simple=True)
        meta_title = (doc.metadata or {}).get("title") or ""

    total_chars = sum(len(rb.text.strip()) for rb in raw)
    if page_count == 0 or total_chars / page_count < MIN_CHARS_PER_PAGE:
        raise UnparseableDocumentError(
            f"{path.name}: {total_chars} characters in {page_count} pages; "
            "likely a scanned PDF (OCR is not supported yet)"
        )

    # Margins first, so a running header is never mistaken for a heading.
    drop = find_repeated_margins(
        [MarginCandidate(rb.page, rb.text, rb.in_margin) for rb in raw if not rb.is_table],
        page_count,
    )
    raw = [rb for rb in raw if rb.is_table or not (rb.in_margin and margin_key(rb.text) in drop)]
    if toc:
        raw = _apply_toc(raw, toc)
    else:
        _apply_font_headings(raw)

    blocks: list[Block] = []
    for rb in raw:
        if rb.is_table:
            block = Block(text=clean_table(rb.text), page=rb.page, kind="table")
        elif rb.level:
            heading = " ".join(clean_text(rb.text).split())  # headings on one line
            block = Block(text=heading, page=rb.page, kind="heading", level=rb.level)
        else:
            block = Block(text=clean_text(rb.text), page=rb.page)
        if block.text:
            blocks.append(block)

    # Bookmarks whose title is not found on their page (drawn as an image, split oddly) are
    # skipped: that text then stays under the previous section rather than a guessed one.
    assign_sections(blocks)
    warnings = []
    if not toc:
        warnings.append("no PDF bookmarks: headings guessed from font sizes")
    empty_pages = page_count - len({b.page for b in blocks})
    if empty_pages:
        warnings.append(f"{empty_pages} page(s) without text (images or blank)")

    title = " ".join(clean_text(meta_title).split()) or next(
        (b.text for b in blocks if b.kind == "heading"), path.stem
    )
    return ParsedDocument(
        title=title, source_type="pdf", blocks=blocks, page_count=page_count, warnings=warnings
    )
