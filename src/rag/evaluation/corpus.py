"""Access to the sample corpus' parsed text, cached (parsing all PDFs takes ~3 minutes)."""

import hashlib
import pickle
from functools import cache
from pathlib import Path

from rag.ingestion.models import ParsedDocument
from rag.ingestion.parsers import parse_file

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "sample_docs"
CACHE = ROOT / "data" / "cache" / "parsed"


def corpus_files() -> list[Path]:
    return sorted(p for p in CORPUS.glob("*/*") if p.suffix.lower() in {".pdf", ".docx"})


def group_of(path: Path) -> str:
    return path.parent.name


@cache
def find_file(name: str) -> Path:
    for p in corpus_files():
        if p.name == name:
            return p
    raise FileNotFoundError(f"{name} is not in {CORPUS} (run scripts/download_sample_docs.py)")


def load_parsed(path: Path) -> ParsedDocument:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cached = CACHE / f"{digest}.pkl"
    if cached.exists():  # written by this function only
        return pickle.loads(cached.read_bytes())
    parsed = parse_file(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(pickle.dumps(parsed))
    return parsed
