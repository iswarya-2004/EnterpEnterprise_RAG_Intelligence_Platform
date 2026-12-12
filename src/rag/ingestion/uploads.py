"""Saving uploaded files safely (Phase 1.5; hardened further in 5.4).

- Streamed to disk in 1 MB pieces while hashing: a 50 MB upload never sits in memory.
- Size limit enforced while streaming (413 before the whole file is even read).
- Type decided by content (magic bytes), and must agree with the file name's extension.
- DOCX (a zip) is refused if it would expand beyond a limit: zip-bomb protection.
- Stored as <sha256>.<ext>: the user's file name never becomes a path on our disk.
"""

import hashlib
import os
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from rag.ingestion.parsers import UnsupportedFileTypeError, detect_type

CHUNK = 1 << 20
EXTENSIONS = {"pdf": {".pdf"}, "docx": {".docx"}}


class FileTooLargeError(ValueError):
    pass


@dataclass
class SavedFile:
    path: Path
    sha256: str
    size_bytes: int
    content_type: str  # "pdf" | "docx"


def save_upload(
    stream: BinaryIO,
    filename: str,
    upload_dir: Path,
    max_bytes: int,
    max_docx_uncompressed: int,
) -> SavedFile:
    upload_dir.mkdir(parents=True, exist_ok=True)
    tmp = upload_dir / f".incoming-{uuid.uuid4().hex}"
    digest = hashlib.sha256()
    size = 0
    try:
        with tmp.open("wb") as out:
            while block := stream.read(CHUNK):
                size += len(block)
                if size > max_bytes:
                    raise FileTooLargeError(f"file exceeds {max_bytes // (1 << 20)} MB")
                digest.update(block)
                out.write(block)
        if size == 0:
            raise UnsupportedFileTypeError("empty file")

        try:
            content_type = detect_type(tmp)
        except UnsupportedFileTypeError:
            # Name the user's file, never our internal temp path.
            raise UnsupportedFileTypeError(
                f"{Path(filename).name or 'file'}: not a PDF or DOCX file"
            ) from None
        suffix = Path(filename).suffix.lower()
        if suffix not in EXTENSIONS[content_type]:
            raise UnsupportedFileTypeError(
                f"file content is {content_type.upper()} "
                f"but the name ends with {suffix or '(none)'}"
            )
        if content_type == "docx":
            with zipfile.ZipFile(tmp) as z:
                expanded = sum(info.file_size for info in z.infolist())
            if expanded > max_docx_uncompressed:
                raise UnsupportedFileTypeError("DOCX expands to an unsafe size (possible zip bomb)")

        sha = digest.hexdigest()
        final = upload_dir / f"{sha}.{content_type}"
        # Same content -> same name. If it is already stored, keep it: replacing a file that is
        # open elsewhere (a reader, an antivirus scan) fails on Windows, and the bytes are equal.
        if not final.exists():
            os.replace(tmp, final)
        return SavedFile(final, sha, size, content_type)
    finally:
        tmp.unlink(missing_ok=True)
