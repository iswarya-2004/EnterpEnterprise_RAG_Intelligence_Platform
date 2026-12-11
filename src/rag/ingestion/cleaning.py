"""Text cleaning (Phase 1.2). Garbage in the chunks becomes garbage in the embeddings, so:

- Unicode is normalised (ligatures like "ﬁ" -> "fi", non-breaking spaces -> spaces).
- Words hyphenated across a line break are re-joined ("employ-\\nees" -> "employees").
- Lines wrapped by the PDF layout are joined into paragraphs, but list items stay on their own line.
- Running headers, footers and page numbers that repeat on many pages are removed.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

_INVISIBLE = dict.fromkeys(map(ord, "­​‌‍⁠﻿"))  # soft hyphen, zero-width
_HYPHEN_BREAK = re.compile(r"([a-z])-\n([a-z])")
# A line that starts a list item: bullet glyphs, "1.", "a)", "(iv)".
_LIST_ITEM = re.compile(r"^\s*(?:[•◦▪●■\-–*]|\(?\d{1,3}[.)]|\(?[a-z][.)]|\([ivxlc]+\))\s+")
_SPACES = re.compile(r"[ \t\f\v]+")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_INVISIBLE)


def clean_text(text: str) -> str:
    """Clean one paragraph-like block of text extracted from a page."""
    text = normalize_unicode(text).replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    out: list[str] = []
    for line in lines:
        if not line:
            continue
        if out and not _LIST_ITEM.match(line):
            out[-1] = f"{out[-1]} {line}"  # soft wrap: continue the previous line
        else:
            out.append(line)
    return "\n".join(out)


def clean_table(markdown: str) -> str:
    """Tables keep their line structure; only normalise characters and spacing.
    In-cell line breaks (<br>) become spaces: they are layout, not meaning."""
    markdown = normalize_unicode(markdown).replace("<br>", " ")
    lines = (_SPACES.sub(" ", line).strip() for line in markdown.splitlines())
    return "\n".join(line for line in lines if line)


# --- Running headers / footers ------------------------------------------------------------

_DIGITS = re.compile(r"\d+")
_ROMAN = re.compile(r"\b[ivxlc]{1,6}\b")
_PAGE_NUMBER = re.compile(r"^\W*(?:page\s*)?[#]+(?:\s*of\s*[#]+)?\W*$")


@dataclass
class MarginCandidate:
    page: int
    text: str
    in_margin: bool  # inside the top or bottom band of the page


def margin_key(text: str) -> str:
    """Make "Page 3 of 40 - ACME" and "Page 4 of 40 - ACME" compare equal."""
    key = normalize_unicode(text).lower()
    key = _DIGITS.sub("#", key)
    key = _ROMAN.sub("#", key)
    return _SPACES.sub(" ", key.replace("\n", " ")).strip()


def find_repeated_margins(candidates: list[MarginCandidate], page_count: int) -> set[str]:
    """Return margin keys to drop: text that sits in the top/bottom band on many pages,
    plus bare page numbers. Body text is never dropped, only margin-band blocks."""
    pages_with_key: dict[str, set[int]] = {}
    for c in candidates:
        if c.in_margin:
            pages_with_key.setdefault(margin_key(c.text), set()).add(c.page)
    threshold = max(3, int(0.3 * page_count))
    counts = Counter({k: len(p) for k, p in pages_with_key.items()})
    repeated = {k for k, n in counts.items() if n >= threshold}
    page_numbers = {k for k in pages_with_key if _PAGE_NUMBER.match(k)}
    return repeated | page_numbers
