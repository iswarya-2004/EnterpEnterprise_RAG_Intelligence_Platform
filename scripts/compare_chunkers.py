"""Compare chunking strategies on the sample corpus: counts, token sizes, time.

    python scripts/compare_chunkers.py                 # all strategies, max 400 tokens
    python scripts/compare_chunkers.py --max-tokens 256 --strategies fixed structure

Parsed documents are cached in data/cache/parsed (parsing the corpus takes ~3 minutes, mostly
PDF table detection). This answers "what do the chunks look like"; which strategy retrieves
best is decided by the golden-set experiment grid in Phase 3.5.
"""

import argparse
import hashlib
import pickle
import time
from pathlib import Path

import numpy as np

from rag.config import get_settings
from rag.ingestion.chunking import STRATEGIES, get_chunker
from rag.ingestion.models import ParsedDocument
from rag.ingestion.parsers import parse_file
from rag.ingestion.tokens import get_token_counter

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "parsed"


def load_parsed(path: Path) -> ParsedDocument:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cached = CACHE / f"{digest}.pkl"
    if cached.exists():  # our own cache files, written below
        return pickle.loads(cached.read_bytes())
    parsed = parse_file(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(pickle.dumps(parsed))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    args = parser.parse_args()

    settings = get_settings()
    counter = get_token_counter(settings.embed_model)
    files = sorted(p for p in (ROOT / "sample_docs").glob("*/*") if p.suffix in {".pdf", ".docx"})
    t0 = time.perf_counter()
    docs = [(p, load_parsed(p)) for p in files]
    print(f"parsed {len(docs)} documents in {time.perf_counter() - t0:.1f}s (cached afterwards)\n")

    embed_fn = None
    if "semantic" in args.strategies:
        from rag.ingestion.embed import get_embedder

        embed_fn = get_embedder(settings.embed_model).embed_passages

    print(
        f"{'strategy':<30} {'chunks':>6} {'mean':>5} {'p50':>4} {'p95':>4} {'max':>4} "
        f"{'<50tok':>6} {'pages?':>6} {'sec':>6}"
    )
    for strategy in args.strategies:
        chunker = get_chunker(strategy, counter, args.max_tokens, args.overlap, embed_fn)
        t = time.perf_counter()
        chunks = [c for _, d in docs for c in chunker.chunk(d)]
        elapsed = time.perf_counter() - t
        tokens = np.array([c.token_count for c in chunks])
        assert tokens.max() <= args.max_tokens, f"{strategy} exceeded max tokens"
        with_page = np.mean([c.page is not None for c in chunks])
        print(
            f"{chunker.describe():<30} {len(chunks):>6} {tokens.mean():>5.0f} "
            f"{np.percentile(tokens, 50):>4.0f} {np.percentile(tokens, 95):>4.0f} "
            f"{tokens.max():>4} {np.mean(tokens < 50):>6.0%} {with_page:>6.0%} {elapsed:>6.1f}"
        )


if __name__ == "__main__":
    main()
