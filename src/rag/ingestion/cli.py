"""Command-line ingestion: load many files without the API (initial corpus, re-ingestion).

    python -m rag.ingestion.cli ingest-folders sample_docs      # access group = sub-folder name
    python -m rag.ingestion.cli ingest report.pdf --group finance
    python -m rag.ingestion.cli list
    python -m rag.ingestion.cli reingest --all                  # after a chunking/model change
    python -m rag.ingestion.cli delete <document-id>

Runs synchronously and prints per-stage timings: useful for measuring ingestion speed.
"""

import argparse
import logging
import re
import sys
from pathlib import Path
from uuid import UUID

from rag.config import get_settings
from rag.db.repositories import documents as repo
from rag.db.session import get_engine
from rag.ingestion.pipeline import ingest_document
from rag.ingestion.service import register_document
from rag.ingestion.uploads import save_upload

GROUP_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")


def _ingest_file(path: Path, group: str, title: str | None = None) -> bool:
    settings = get_settings()
    if not GROUP_RE.match(group):
        print(f"invalid access group {group!r}", file=sys.stderr)
        return False
    with path.open("rb") as f:
        saved = save_upload(
            f,
            path.name,
            settings.upload_dir,
            settings.max_upload_mb << 20,
            settings.max_docx_uncompressed_mb << 20,
        )
    with get_engine().begin() as conn:
        reg = register_document(conn, saved, path.name, group, settings, title)
    if not reg.needs_ingest:
        print(f"skip   {group:<12} {path.name} (already ingested: {reg.document_id})")
        return True
    result = ingest_document(reg.document_id)
    times = " ".join(f"{k}={v:.1f}" for k, v in result.timings.items())
    if result.status == "ready":
        print(f"ready  {group:<12} {path.name}: {result.chunk_count} chunks [{times}]")
        for w in result.warnings:
            print(f"       warning: {w}")
        return True
    print(f"FAILED {group:<12} {path.name}: {result.error}")
    return False


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(prog="rag.ingestion.cli", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="ingest files into one access group")
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--group", required=True)
    p.add_argument("--title")
    p = sub.add_parser("ingest-folders", help="ingest <root>/<group>/*.pdf|docx")
    p.add_argument("root", type=Path)
    sub.add_parser("list", help="list documents")
    p = sub.add_parser("reingest", help="re-run ingestion")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true")
    g.add_argument("--id", type=UUID)
    p = sub.add_parser("delete", help="delete a document and its chunks")
    p.add_argument("id", type=UUID)
    args = parser.parse_args(argv)

    ok = True
    if args.command == "ingest":
        for path in args.paths:
            ok &= _ingest_file(path, args.group, args.title)
    elif args.command == "ingest-folders":
        for folder in sorted(d for d in args.root.iterdir() if d.is_dir()):
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in {".pdf", ".docx"}:
                    ok &= _ingest_file(path, folder.name)
    elif args.command == "list":
        with get_engine().connect() as conn:
            for d in repo.list_documents(conn):
                print(
                    f"{d['id']}  {d['status']:<9} {d['access_group']:<12} "
                    f"{d['chunk_count'] or 0:>5} chunks  {d['title'][:60]}"
                )
    elif args.command == "reingest":
        with get_engine().connect() as conn:
            ids = [d["id"] for d in repo.list_documents(conn)] if args.all else [args.id]
        for doc_id in ids:
            r = ingest_document(doc_id)
            print(f"{r.status:<6} {doc_id}: {r.chunk_count} chunks {r.error or ''}")
            ok &= r.status == "ready"
    elif args.command == "delete":
        with get_engine().begin() as conn:
            doc = repo.delete_document(conn, args.id)
            if doc and not repo.hash_still_referenced(conn, doc["sha256"]):
                Path(doc["storage_path"]).unlink(missing_ok=True)
        print("deleted" if doc else "not found")
        ok = doc is not None
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
