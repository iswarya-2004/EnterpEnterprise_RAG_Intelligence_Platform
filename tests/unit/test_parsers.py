import pytest

from rag.ingestion.parsers import UnsupportedFileTypeError, detect_type, parse_file
from rag.ingestion.parsers.pdf import UnparseableDocumentError
from tests.builders import make_blank_pdf, make_docx, make_pdf

# --- PDF ---------------------------------------------------------------------------------


def test_pdf_pages_headings_and_sections(tmp_path):
    doc = parse_file(make_pdf(tmp_path / "h.pdf", pages=4))
    assert doc.source_type == "pdf" and doc.page_count == 4
    headings = [b for b in doc.blocks if b.kind == "heading"]
    assert [(h.text, h.page) for h in headings] == [
        (f"{i}. Topic number {i}", i) for i in range(1, 5)
    ]
    fact3 = next(b for b in doc.blocks if "Unique fact 3" in b.text)
    assert fact3.page == 3
    assert fact3.section == ("3. Topic number 3",)


def test_pdf_running_header_and_page_footer_removed(tmp_path):
    doc = parse_file(make_pdf(tmp_path / "h.pdf", pages=4))
    text = "\n".join(b.text for b in doc.blocks)
    assert "ACME Employee Handbook" not in text
    assert "Page 2 of 4" not in text
    assert "Unique fact 2" in text


def test_pdf_without_bookmarks_uses_font_sizes(tmp_path):
    doc = parse_file(make_pdf(tmp_path / "n.pdf", pages=3, with_toc=False))
    headings = [b.text for b in doc.blocks if b.kind == "heading"]
    assert headings == ["1. Topic number 1", "2. Topic number 2", "3. Topic number 3"]
    assert any("bookmarks" in w for w in doc.warnings)


def test_scanned_pdf_fails_loudly(tmp_path):
    with pytest.raises(UnparseableDocumentError, match="scanned"):
        parse_file(make_blank_pdf(tmp_path / "scan.pdf"))


# --- DOCX --------------------------------------------------------------------------------


def test_docx_order_headings_tables_pages(tmp_path):
    doc = parse_file(make_docx(tmp_path / "p.docx"))
    assert doc.title == "Test Leave Policy" and doc.source_type == "docx"
    kinds = [(b.kind, b.text.split("\n")[0][:20], b.page) for b in doc.blocks]
    assert kinds == [
        ("heading", "Test Leave Policy", 1),
        ("heading", "1. Eligibility", 1),
        ("paragraph", "Contractors are not ", 1),
        ("table", "| Situation | Paid l", 1),  # table kept in place, between paragraphs
        ("heading", "2. Requests", 2),  # after the page break
        ("heading", "2.1 Forms", 2),
        ("paragraph", "- Use form HR-17.", 2),
        ("paragraph", "- Submit 30 days ahe", 2),
    ]
    table = doc.blocks[3].text
    assert "| Birth parent | 16 weeks |" in table
    assert doc.blocks[-1].section == ("Test Leave Policy", "2. Requests", "2.1 Forms")


# --- Type detection ----------------------------------------------------------------------


def test_type_detected_from_content_not_name(tmp_path):
    fake = tmp_path / "report.pdf"
    fake.write_bytes(b"MZ\x90\x00 this is an exe")
    with pytest.raises(UnsupportedFileTypeError):
        detect_type(fake)
    zip_not_docx = tmp_path / "a.docx"
    import zipfile

    with zipfile.ZipFile(zip_not_docx, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(UnsupportedFileTypeError):
        detect_type(zip_not_docx)
    assert detect_type(make_docx(tmp_path / "real.docx")) == "docx"
