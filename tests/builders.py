"""Build small PDF and DOCX files for parser tests, with known content."""

from pathlib import Path

import docx
import pymupdf
from docx.enum.text import WD_BREAK

BODY = (
    "Employees accrue annual leave every month. Leave requests go to the line manager, "
    "who approves them in the HR portal within five working days."
)


def make_pdf(path: Path, pages: int = 4, with_toc: bool = True) -> Path:
    """Pages with a running header, a numbered footer, one heading and body text each."""
    doc = pymupdf.open()
    toc = []
    for i in range(1, pages + 1):
        page = doc.new_page()  # A4: 595 x 842 points
        page.insert_text((72, 40), "ACME Employee Handbook - Internal", fontsize=9)
        title = f"{i}. Topic number {i}"
        page.insert_text((72, 140), title, fontsize=18)
        page.insert_textbox(
            pymupdf.Rect(72, 170, 520, 400), f"Unique fact {i}. " + BODY, fontsize=11
        )
        page.insert_text((270, 815), f"Page {i} of {pages}", fontsize=9)
        toc.append([1, title, i])
    if with_toc:
        doc.set_toc(toc)
    doc.save(path)
    doc.close()
    return path


def make_blank_pdf(path: Path, pages: int = 3) -> Path:
    """Like a scanned document: pages with no extractable text."""
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page()
        page.draw_rect(pymupdf.Rect(50, 50, 500, 700), color=(0, 0, 0))
    doc.save(path)
    doc.close()
    return path


def make_docx(path: Path, extra: list[str] = ()) -> Path:
    """A small leave policy; `extra` paragraphs are appended at the end (e.g. an injection)."""
    d = docx.Document()
    d.core_properties.title = "Test Leave Policy"
    d.add_paragraph("Test Leave Policy", style="Title")
    d.add_heading("1. Eligibility", level=1)
    d.add_paragraph("Contractors are not eligible for paid parental leave.")
    d.add_table(rows=2, cols=2)
    t = d.tables[0]
    t.cell(0, 0).text, t.cell(0, 1).text = "Situation", "Paid leave"
    t.cell(1, 0).text, t.cell(1, 1).text = "Birth parent", "16 weeks"
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    d.add_heading("2. Requests", level=1)
    d.add_heading("2.1 Forms", level=2)
    d.add_paragraph("Use form HR-17.", style="List Bullet")
    d.add_paragraph("Submit 30 days ahead.", style="List Bullet")
    for paragraph in extra:
        d.add_paragraph(paragraph)
    d.save(path)
    return path


def add_chunks(conn, embedder, group: str, filename: str, texts: list[str], sections=None):
    """Insert a ready document with one chunk per text, embedded with `embedder`; returns id."""
    import hashlib

    from rag.db.repositories import documents as repo

    sha = hashlib.sha256(filename.encode()).hexdigest()
    doc_id = repo.create_document(
        conn,
        title=filename,
        filename=filename,
        content_type="pdf" if filename.endswith(".pdf") else "docx",
        size_bytes=1,
        sha256=sha,
        storage_path=filename,
        access_group=group,
        status="ready",
        chunking="test",
        embed_model=embedder.model_name,
    )
    rows = [
        {
            "chunk_index": i,
            "chunk_key": f"{sha[:12]}#p1#c{i}",
            "page": 1,
            "page_end": 1,
            "section": sections[i] if sections else None,
            "content": t,
            "token_count": len(t.split()),
            "metadata": {},
        }
        for i, t in enumerate(texts)
    ]
    repo.replace_chunks(conn, doc_id, group, rows, embedder.embed_passages(texts))
    return doc_id


# --- users and tokens (Phase 5) ---------------------------------------------------------------

TEST_PASSWORD = "correct horse battery staple"
TEST_JWT_SECRET = "test-secret-0123456789-abcdefghijklmnop"


def _test_password_hash() -> str:
    """Argon2 is deliberately slow: hash the shared test password once per session."""
    global _HASH
    if _HASH is None:
        from rag.auth.passwords import hash_password

        _HASH = hash_password(TEST_PASSWORD)
    return _HASH


_HASH: str | None = None


def add_user(conn, email: str, role: str = "viewer", groups=("hr",)):
    from rag.db.repositories.users import create_user

    return create_user(conn, email, _test_password_hash(), role, list(groups))


def bearer(user_id, settings) -> dict[str, str]:
    from rag.auth.tokens import create_access_token

    token, _ = create_access_token(str(user_id), settings)
    return {"Authorization": f"Bearer {token}"}
