"""Experiment grid (Phase 3.5): which chunker x embedding model x chunk size retrieves best?

    python -m rag.evaluation.experiments --include-unreviewed
    python -m rag.evaluation.experiments --chunkers structure recursive \\
        --embed-models BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5 --max-tokens 256 400

Each configuration is built in a separate database (EXPERIMENT_DATABASE_URL, default: the dev
database's server with database name rag_exp), dropped and recreated per run, so the dev corpus
is never touched. Documents are parsed once and cached (rag.evaluation.corpus); only chunking and
embedding are redone. Every configuration is scored with the same retriever (by default the
configured one without reranking: reranking would cost minutes per run on CPU and reorders the
same candidates, so it does not change which chunking wins as much as it changes the latency).

Results go to eval_runs in the dev database (one row per configuration) and to a summary in
eval/reports/. Numbers are provisional until the golden set is human-reviewed.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from rag.config import get_settings
from rag.db.repositories import documents as repo
from rag.db.session import get_engine
from rag.evaluation import corpus
from rag.evaluation import dataset as ds
from rag.evaluation.run_retrieval import REPORTS, ROOT, _sha, evaluate
from rag.ingestion.chunking import get_chunker
from rag.ingestion.embed import get_embedder
from rag.ingestion.pipeline import chunk_rows
from rag.ingestion.tokens import get_token_counter
from rag.retrieval.retriever import RetrievalConfig, Retriever


def experiment_url() -> str:
    explicit = os.environ.get("EXPERIMENT_DATABASE_URL")
    if explicit:
        return explicit
    url = make_url(get_settings().database_url).set(database="rag_exp")
    return url.render_as_string(hide_password=False)


def reset_database(url: str, dim: int) -> None:
    """Drop, recreate and migrate the experiment database; size the vector column for `dim`."""
    from alembic import command
    from alembic.config import Config

    u = make_url(url)
    if u.database in (None, "", "postgres", make_url(get_settings().database_url).database):
        raise SystemExit(f"refusing to reset database {u.database!r}: not an experiment database")
    admin = create_engine(u.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{u.database}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{u.database}"'))
    admin.dispose()
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")
    if dim != 384:  # migration 0002 sizes the column for bge-small
        engine = create_engine(url)
        with engine.begin() as conn:
            conn.execute(text("DROP INDEX chunks_embedding_hnsw_idx"))
            conn.execute(text(f"ALTER TABLE chunks ALTER COLUMN embedding TYPE vector({dim})"))
            conn.execute(
                text(
                    "CREATE INDEX chunks_embedding_hnsw_idx ON chunks "
                    "USING hnsw (embedding vector_cosine_ops)"
                )
            )
        engine.dispose()


def build_corpus(engine, embedder, strategy: str, max_tokens: int, overlap: int) -> dict:
    """Chunk and embed every sample document into the (empty) experiment database."""
    counter = get_token_counter(embedder.model_name)
    chunker = get_chunker(strategy, counter, max_tokens, overlap, embed_fn=embedder.embed_passages)
    stats = {"chunks": 0, "tokens": 0, "chunk_s": 0.0, "embed_s": 0.0}
    for path in corpus.corpus_files():
        parsed = corpus.load_parsed(path)
        t = time.perf_counter()
        chunks = chunker.chunk(parsed)
        stats["chunk_s"] += time.perf_counter() - t
        t = time.perf_counter()
        vectors = embedder.embed_passages([c.text for c in chunks])
        stats["embed_s"] += time.perf_counter() - t
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        group = corpus.group_of(path)
        with engine.begin() as conn:
            doc_id = repo.create_document(
                conn,
                title=parsed.title or path.stem,
                filename=path.name,
                content_type=path.suffix.lower().lstrip("."),
                size_bytes=path.stat().st_size,
                sha256=sha,
                storage_path=str(path),
                access_group=group,
                status="ready",
                page_count=parsed.page_count,
                chunk_count=len(chunks),
                chunking=chunker.describe(),
                embed_model=embedder.model_name,
            )
            repo.replace_chunks(conn, doc_id, group, chunk_rows(chunks, sha), vectors)
        stats["chunks"] += len(chunks)
        stats["tokens"] += sum(c.token_count for c in chunks)
    stats["mean_tokens"] = round(stats["tokens"] / max(stats["chunks"], 1))
    stats["chunk_s"] = round(stats["chunk_s"], 1)
    stats["embed_s"] = round(stats["embed_s"], 1)
    return stats


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    p = argparse.ArgumentParser(prog="rag.evaluation.experiments")
    p.add_argument("--chunkers", nargs="+", default=["fixed", "recursive", "structure"])
    p.add_argument("--embed-models", nargs="+", default=[settings.embed_model])
    p.add_argument("--max-tokens", nargs="+", type=int, default=[settings.chunk_max_tokens])
    p.add_argument("--overlap", type=int, default=settings.chunk_overlap_tokens)
    p.add_argument("--mode", choices=["semantic", "keyword", "hybrid"], default="hybrid")
    p.add_argument("--rerank-model", default="", help="default: no reranking (see docstring)")
    p.add_argument("--datasets", nargs="+", type=Path, default=None)
    p.add_argument("--include-unreviewed", action="store_true")
    args = p.parse_args(argv)

    from rag.evaluation.run_retrieval import DEFAULT_DATASETS

    datasets = args.datasets or DEFAULT_DATASETS
    items = [i for path in datasets for i in ds.load(path)]
    if not args.include_unreviewed:
        items = [i for i in items if i.reviewed]
    if not items:
        print("no items (only reviewed items count unless --include-unreviewed)", file=sys.stderr)
        return 1
    reviewed = sum(i.reviewed for i in items)
    dataset_desc = f"{', '.join(d.name for d in datasets)} ({len(items)} items, {reviewed} rev.)"

    url = experiment_url()
    config = replace(
        RetrievalConfig.from_settings(settings), mode=args.mode, rerank_model=args.rerank_model
    )
    rows = []
    for model in args.embed_models:
        embedder = get_embedder(model, settings.embed_batch_size)
        for strategy in args.chunkers:
            for max_tokens in args.max_tokens:
                overlap = min(args.overlap, max_tokens // 4)
                name = f"exp:{strategy}:{max_tokens}:{model.split('/')[-1]}"
                print(f"== {name}", flush=True)
                reset_database(url, embedder.dim)
                engine = create_engine(url)
                stats = build_corpus(engine, embedder, strategy, max_tokens, overlap)
                result = evaluate(items, retriever=Retriever(config, embedder), engine=engine)
                engine.dispose()
                result["config"] |= {
                    "embed_model": model,
                    "chunking": f"{strategy}:max={max_tokens},overlap={overlap}",
                    "corpus": stats,
                }
                m = result["metrics"]
                rows.append((name, stats, m))
                print(
                    f"   chunks {stats['chunks']} (mean {stats['mean_tokens']} tok), "
                    f"embed {stats['embed_s']} s | R@5 {m['overall']['recall@5']} "
                    f"MRR {m['overall']['mrr']} | leaks {m['leaks'] or 'none'}",
                    flush=True,
                )
                _save_run(name, dataset_desc, datasets, result)

    report = _summary(rows, config, dataset_desc)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-experiments.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"saved {out.relative_to(ROOT)}")
    return 1 if any(m["leaks"] for _, _, m in rows) else 0


def _save_run(name: str, dataset_desc: str, datasets: list[Path], result: dict) -> None:
    config_hash = hashlib.sha256(json.dumps(result["config"], sort_keys=True).encode())
    with get_engine().begin() as conn:
        conn.execute(
            text(
                "INSERT INTO eval_runs (name, dataset, dataset_hash, config, config_hash, metrics,"
                " per_question) VALUES (:n, :d, :dh, CAST(:c AS jsonb), :ch, CAST(:m AS jsonb),"
                " CAST(:p AS jsonb))"
            ),
            {
                "n": name,
                "d": dataset_desc,
                "dh": _sha(datasets),
                "c": json.dumps(result["config"]),
                "ch": config_hash.hexdigest()[:16],
                "m": json.dumps(result["metrics"]),
                "p": json.dumps(result["per_question"]),
            },
        )


def _summary(rows, config: RetrievalConfig, dataset_desc: str) -> str:
    cols = ["recall@5", "mrr", "hit@1", "ndcg@10"]
    lines = [
        "# Chunking x embedding experiment grid",
        "",
        f"- Dataset: {dataset_desc}",
        f"- Retriever: {config.describe()}",
        "",
        "| config | chunks | mean tok | embed s | "
        + " | ".join(cols)
        + " | exact hit@1 | p95 ms |",
        "|---|---:|---:|---:|" + "---:|" * (len(cols) + 2),
    ]
    for name, s, m in rows:
        exact = m["by_type"].get("exact_term", {}).get("hit@1")
        p95 = m["latency_ms"].get("total", {}).get("p95")
        lines.append(
            f"| {name} | {s['chunks']} | {s['mean_tokens']} | {s['embed_s']} | "
            + " | ".join(f"{m['overall'][c]:.3f}" for c in cols)
            + f" | {exact if exact is not None else 'n/a'} | {p95} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
