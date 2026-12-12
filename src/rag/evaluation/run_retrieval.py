"""Retrieval evaluation on the golden set (Phase 2.2). Scores the corpus currently in the
database with the current settings, and records the run in eval_runs.

    python -m rag.evaluation.run_retrieval --name baseline-semantic
    python -m rag.evaluation.run_retrieval --include-unreviewed   # before human review is done

Each answerable question is searched as a user in its asker_groups; metrics compare the ranked
chunks with the question's evidence quotes. Questions whose evidence the asker may NOT see are
checked for leakage instead: any matching chunk in their results is a security failure.
"""

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import text

from rag.config import get_settings
from rag.db.session import get_engine
from rag.evaluation import dataset as ds
from rag.evaluation.metrics import (
    Retrieved,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevance,
)
from rag.ingestion.embed import get_embedder
from rag.retrieval.retriever import RetrievalConfig, Retriever

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASETS = [ROOT / "eval" / "datasets" / "golden_v1.jsonl"]
REPORTS = ROOT / "eval" / "reports"
K = 10  # retrieve this many; metrics at 1, 3, 5, 10
METRIC_NAMES = ["hit@1", "hit@5", "recall@5", "recall@10", "precision@5", "mrr", "ndcg@10"]


def _sha(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None  # None: JSON has no NaN


def _f(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, max(0, round(q * len(xs)) - 1))], 1)


REFUSAL_THRESHOLDS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]


def refusal_sweep(per_question: list[dict]) -> list[dict]:
    """For each threshold on the top score: the share of should-refuse questions that would be
    refused, and the share of answerable ones that would be wrongly refused."""
    refuse = [r["top_score"] or 0.0 for r in per_question if r["expected"] == "refuse"]
    answer = [r["top_score"] or 0.0 for r in per_question if "mrr" in r]
    out = []
    for t in REFUSAL_THRESHOLDS:
        out.append(
            {
                "threshold": t,
                "refused_should_refuse": _mean([float(s < t) for s in refuse]),
                "refused_answerable": _mean([float(s < t) for s in answer]),
            }
        )
    return out


def evaluate(
    items: list[ds.GoldenItem],
    config: RetrievalConfig | None = None,
    retriever: Retriever | None = None,
    engine=None,
) -> dict:
    settings = get_settings()
    if retriever is None:
        config = config or RetrievalConfig.from_settings(settings)
        embedder = get_embedder(settings.embed_model, settings.embed_batch_size)
        retriever = Retriever(config, embedder)
    config = retriever.config
    per_question = []
    timings: dict[str, list[float]] = defaultdict(list)
    with (engine or get_engine()).connect() as conn:
        # Untimed warm-up: the first call pays for model loading and Postgres caches.
        retriever.retrieve(conn, items[0].question, items[0].asker_groups)
        conn.rollback()
        for item in items:
            result = retriever.retrieve(conn, item.question, item.asker_groups)
            conn.rollback()  # end the transaction: transaction-local HNSW settings reset
            hits = result.hits[:K]
            for stage, ms in result.timings_ms.items():
                timings[stage].append(ms)

            retrieved = [
                Retrieved(h.filename, h.content, h.chunk_id, h.score, h.page) for h in hits
            ]
            evidence = [e.as_metric() for e in item.evidence]
            rel = relevance(retrieved, evidence)
            row = {
                "id": item.id,
                "type": item.type,
                "expected": item.expected,
                "top_score": round(hits[0].score, 4) if hits else None,
                "low_confidence": result.low_confidence,
                "timings_ms": result.timings_ms,
                "retrieved": [
                    {
                        "chunk_id": h.chunk_id,
                        "doc": h.filename,
                        "page": h.page,
                        "score": round(h.score, 4),
                        "stages": {k: round(v, 4) for k, v in h.scores.items()},
                        "relevant": bool(r),
                    }
                    for h, r in zip(hits, rel, strict=True)
                ],
            }
            if item.scored_for_retrieval:
                n = len(evidence)
                row |= {
                    "hit@1": hit_at_k(rel, 1),
                    "hit@5": hit_at_k(rel, 5),
                    "recall@5": recall_at_k(rel, n, 5),
                    "recall@10": recall_at_k(rel, n, 10),
                    "precision@5": precision_at_k(rel, 5),
                    "mrr": reciprocal_rank(rel),
                    "ndcg@10": ndcg_at_k(rel, n, 10),
                }
            elif evidence:  # evidence exists but the asker must not see it
                row["leaked"] = any(rel)
            per_question.append(row)

    scored = [r for r in per_question if "mrr" in r]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r)
    refuse_scores = [
        r["top_score"]
        for r in per_question
        if r["expected"] == "refuse" and r["top_score"] is not None
    ]
    answer_scores = [r["top_score"] for r in scored if r["top_score"] is not None]
    metrics = {
        "n_items": len(items),
        "n_scored": len(scored),
        "overall": {m: _mean([r[m] for r in scored]) for m in METRIC_NAMES},
        "by_type": {
            t: {"n": len(rs)} | {m: _mean([r[m] for r in rs]) for m in METRIC_NAMES}
            for t, rs in sorted(by_type.items())
        },
        "leaks": [r["id"] for r in per_question if r.get("leaked")],
        "top_score_answerable_mean": _mean(answer_scores),
        "top_score_refuse_mean": _mean(refuse_scores),
        "refusal_sweep": refusal_sweep(per_question),
        "latency_ms": {
            stage: {"p50": _pct(xs, 0.5), "p95": _pct(xs, 0.95)} for stage, xs in timings.items()
        },
    }
    run_config = {
        "retriever": config.describe(),
        "retrieval": asdict(config),
        "k": K,
        "embed_model": settings.embed_model,
        "chunking": f"{settings.chunking_strategy}:max={settings.chunk_max_tokens},"
        f"overlap={settings.chunk_overlap_tokens}",
    }
    return {"config": run_config, "metrics": metrics, "per_question": per_question}


def to_markdown(name: str, result: dict, dataset_desc: str) -> str:
    m = result["metrics"]
    cols = METRIC_NAMES
    lines = [
        f"# Retrieval evaluation: {name}",
        "",
        f"- Dataset: {dataset_desc}",
        f"- Config: `{json.dumps(result['config'])}`",
        f"- Scored questions: {m['n_scored']} of {m['n_items']}",
        f"- Leaks (cross-group evidence retrieved): {m['leaks'] or 'none'}",
        f"- Mean top-1 score, answerable: {m['top_score_answerable_mean']}; "
        f"should-refuse: {m['top_score_refuse_mean']}",
        "- Latency ms (p50 / p95): "
        + ", ".join(f"{k} {v['p50']} / {v['p95']}" for k, v in m["latency_ms"].items()),
        "",
        "| Slice | n | " + " | ".join(cols) + " |",
        "|---|---:|" + "---:|" * len(cols),
        "| **overall** | "
        + str(m["n_scored"])
        + " | "
        + " | ".join(_f(m["overall"][c]) for c in cols)
        + " |",
    ]
    for t, row in m["by_type"].items():
        lines.append(f"| {t} | {row['n']} | " + " | ".join(_f(row[c]) for c in cols) + " |")
    lines += [
        "",
        "Refusal threshold on the top score (share refused):",
        "",
        "| threshold | should-refuse | answerable (false refusals) |",
        "|---:|---:|---:|",
    ]
    lines += [
        f"| {x['threshold']} | {_f(x['refused_should_refuse'], 2)} | "
        f"{_f(x['refused_answerable'], 2)} |"
        for x in m["refusal_sweep"]
    ]
    misses = [r for r in result["per_question"] if r.get("hit@5") == 0.0]
    if misses:
        lines += ["", "## Misses (no relevant chunk in the top 5)", ""]
        lines += [f"- `{r['id']}` ({r['type']})" for r in misses]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag.evaluation.run_retrieval")
    parser.add_argument("--name", default=None, help="default: the retriever description")
    parser.add_argument("--datasets", nargs="+", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--include-unreviewed", action="store_true")
    parser.add_argument("--no-save", action="store_true", help="do not write eval_runs/report")
    # Overrides of the retrieval settings, for comparing configurations without editing .env.
    parser.add_argument("--mode", choices=["semantic", "keyword", "hybrid"])
    parser.add_argument("--keyword-operator", choices=["or", "and"])
    parser.add_argument("--candidate-k", type=int)
    parser.add_argument("--rerank-model", help='"" or "none" disables reranking')
    parser.add_argument("--rerank-candidates", type=int)
    args = parser.parse_args(argv)

    items = [i for p in args.datasets for i in ds.load(p)]
    if not args.include_unreviewed:
        items = [i for i in items if i.reviewed]
    if not items:
        print("no items (only reviewed items count unless --include-unreviewed)", file=sys.stderr)
        return 1
    reviewed = sum(i.reviewed for i in items)
    dataset_desc = (
        f"{', '.join(p.name for p in args.datasets)} ({len(items)} items, {reviewed} reviewed)"
    )

    config = RetrievalConfig.from_settings(get_settings())
    overrides = {
        "mode": args.mode,
        "keyword_operator": args.keyword_operator,
        "candidate_k": args.candidate_k,
        "rerank_model": "" if args.rerank_model in ("", "none") else args.rerank_model,
        "rerank_candidates": args.rerank_candidates,
    }
    if args.rerank_model is None:
        overrides.pop("rerank_model")
    config = replace(config, **{k: v for k, v in overrides.items() if v is not None})
    args.name = args.name or config.describe()

    result = evaluate(items, config)
    report = to_markdown(args.name, result, dataset_desc)
    print(report)
    if result["metrics"]["leaks"]:
        print("SECURITY: cross-group leakage detected", file=sys.stderr)
    if args.no_save:
        return 1 if result["metrics"]["leaks"] else 0

    config_hash = hashlib.sha256(json.dumps(result["config"], sort_keys=True).encode()).hexdigest()
    with get_engine().begin() as conn:
        run_id = conn.execute(
            text(
                "INSERT INTO eval_runs (name, dataset, dataset_hash, config, config_hash, metrics,"
                " per_question) VALUES (:n, :d, :dh, CAST(:c AS jsonb), :ch, CAST(:m AS jsonb),"
                " CAST(:p AS jsonb)) RETURNING id"
            ),
            {
                "n": args.name,
                "d": dataset_desc,
                "dh": _sha(args.datasets),
                "c": json.dumps(result["config"]),
                "ch": config_hash[:16],
                "m": json.dumps(result["metrics"]),
                "p": json.dumps(result["per_question"]),
            },
        ).scalar_one()
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    base = REPORTS / f"{stamp}-{args.name}"
    base.with_suffix(".md").write_text(report, encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"saved eval_runs.id={run_id}, {base.with_suffix('.md').relative_to(ROOT)}")
    return 1 if result["metrics"]["leaks"] else 0


if __name__ == "__main__":
    sys.exit(main())
