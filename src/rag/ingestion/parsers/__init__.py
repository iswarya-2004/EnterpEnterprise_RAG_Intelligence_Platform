"""Pick the parser from the file's content (magic bytes), never from its name."""

import zipfile
from pathlib import Path
from typing import Literal

from rag.ingestion.models import ParsedDocument
from rag.ingestion.parsers.pdf import UnparseableDocumentError

__all__ = ["UnparseableDocumentError", "UnsupportedFileTypeError", "detect_type", "parse_file"]


class UnsupportedFileTypeError(ValueError):
    pass


def detect_type(path: str | Path) -> Literal["pdf", "docx"]:
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(8)
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as z:
                if "word/document.xml" in z.namelist():
                    return "docx"
        except zipfile.BadZipFile:
            pass
    raise UnsupportedFileTypeError(f"{path.name}: not a PDF or DOCX file")


def parse_file(path: str | Path) -> ParsedDocument:
    kind = detect_type(path)
    if kind == "pdf":
        from rag.ingestion.parsers.pdf import parse_pdf

        return parse_pdf(path)
    from rag.ingestion.parsers.docx import parse_docx

    return parse_docx(path)
