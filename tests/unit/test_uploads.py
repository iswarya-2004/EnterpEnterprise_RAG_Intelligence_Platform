import hashlib
import io
import zipfile

import pytest

from rag.ingestion.parsers import UnsupportedFileTypeError
from rag.ingestion.uploads import FileTooLargeError, save_upload
from tests.builders import make_docx, make_pdf

MB = 1 << 20


def _save(data: bytes, name: str, tmp_path, max_bytes=5 * MB, max_docx=50 * MB):
    return save_upload(io.BytesIO(data), name, tmp_path / "up", max_bytes, max_docx)


def test_pdf_saved_under_its_hash(tmp_path):
    data = make_pdf(tmp_path / "a.pdf").read_bytes()
    saved = _save(data, "Quarterly Report.PDF", tmp_path)
    sha = hashlib.sha256(data).hexdigest()
    assert saved.sha256 == sha and saved.size_bytes == len(data) and saved.content_type == "pdf"
    assert saved.path.name == f"{sha}.pdf"  # user's file name never reaches the disk path
    assert saved.path.read_bytes() == data


def test_too_large_rejected_and_nothing_left_behind(tmp_path):
    with pytest.raises(FileTooLargeError):
        _save(b"%PDF-" + b"0" * (2 * MB), "big.pdf", tmp_path, max_bytes=MB)
    assert list((tmp_path / "up").iterdir()) == []


@pytest.mark.parametrize(
    ("data", "name"),
    [
        (b"MZ\x90\x00executable", "invoice.pdf"),  # exe renamed to .pdf
        (b"", "empty.pdf"),
        (b"plain text", "notes.txt"),
    ],
)
def test_wrong_content_rejected(tmp_path, data, name):
    with pytest.raises(UnsupportedFileTypeError):
        _save(data, name, tmp_path)
    assert list((tmp_path / "up").iterdir()) == []


def test_extension_must_match_content(tmp_path):
    data = make_pdf(tmp_path / "a.pdf").read_bytes()
    with pytest.raises(UnsupportedFileTypeError, match="PDF"):
        _save(data, "letter.docx", tmp_path)


def test_docx_zip_bomb_rejected(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", "<w:document/>")
        z.writestr("word/padding.bin", b"\0" * (3 * MB))  # compresses to a few KB
    with pytest.raises(UnsupportedFileTypeError, match="zip bomb"):
        _save(buf.getvalue(), "bomb.docx", tmp_path, max_docx=MB)


def test_real_docx_accepted(tmp_path):
    saved = _save(make_docx(tmp_path / "p.docx").read_bytes(), "policy.docx", tmp_path)
    assert saved.content_type == "docx" and saved.path.suffix == ".docx"
