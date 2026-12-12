"""Answer evaluation on the golden set (Phase 4 checks; Phase 6 adds RAGAS on top).

    python -m rag.evaluation.run_answers --include-unreviewed --sample 16 --model qwen2.5:3b

Runs the full answer pipeline (retrieve -> rerank -> context -> LLM -> checks) per question,
without writing conversations, and scores what can be checked without an LLM judge:

- behaviour: expected "answer" -> verdict answer; expected "refuse" -> verdict refusal.
- cites_evidence: at least one cited source contains the question's evidence quote.
- citation_coverage: share of the answer's sentences with a citation.
- reference_recall: share of the reference answer's content words found in the answer
  (crude: rewards the right facts, ignores paraphrase; Phase 6 replaces it with RAGAS).
- ttft / total latency, end to end, as the user would wait.

--sample N picks a fixed, type-stratified subset (same items every run) so that slow local
models can be compared in minutes instead of hours.
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import text

from rag.config import get_settings
from rag.db.session import get_engine
from rag.evaluation import dataset as ds
from rag.evaluation.metrics import Retrieved, matches, words
from rag.evaluation.run_retrieval import DEFAULT_DATASETS, REPORTS, ROOT, _sha

_STOP_WORDS = """
a an the of to in on for and or is are was were be been by with as at it its this that these
those from not no yes can may must will shall should do does did has have had their they them
he she his her you your we our i which who what when where how than then there if but so any
all each per
"""
STOP = set(_STOP_WORDS.split())


def content_words(text_: str) -> set[str]:
    return {w for w in words(text_) if w not in STOP and len(w) > 1}


def reference_recall(answer: str, reference: str) -> float | None:
    ref = content_words(reference)
    return len(ref & content_words(answer)) / len(ref) if ref else None


def stratified_sample(items: list[ds.GoldenItem], n: int) -> list[ds.GoldenItem]:
    """Round-robin over question types, each type in id order: deterministic and balanced."""
    by_type: dict[str, list[ds.GoldenItem]] = defaultdict(list)
    for it in sorted(items, key=lambda i: i.id):
        by_type[it.type].append(it)
    out: list[ds.GoldenItem] = []
    while len(out) < n and any(by_type.values()):
        for t in sorted(by_type):
            if by_type[t] and len(out) < n:
                out.append(by_type[t].pop(0))
    return out


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, max(0, round(q * len(xs)) - 1))], 1)


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 3) if xs else None


def evaluate(items: list[ds.GoldenItem], service) -> dict:
    rows = []
    for i, item in enumerate(items, 1):
        done = None
        for ev in service.stream(item.question, item.asker_groups, persist=False):
            if ev["event"] == "done":
                done = ev["data"]
        assert done is not None
        texts = dict(zip((s["n"] for s in done["sources"]), done["source_texts"], strict=True))
        evidence = [e.as_metric() for e in item.evidence]
        cited = [Retrieved(c["filename"], texts[c["n"]], c["chunk_id"]) for c in done["citations"]]
        cites_evidence = any(matches(c, e) for c in cited for e in evidence)
        expected_verdict = "answer" if item.expected == "answer" else "refusal"
        row = {
            "id": item.id,
            "type": item.type,
            "expected": item.expected,
            "verdict": done["verdict"],
            "correct_behaviour": done["verdict"] == expected_verdict,
            "answer": done["answer"],
            "citations": [(c["n"], c["filename"], c["page"]) for c in done["citations"]],
            "ttft_ms": done["timings_ms"].get("ttft"),
            "total_ms": done["timings_ms"].get("total"),
            "model": done["model"],
        }
        if item.expected == "answer" and item.scored_for_retrieval:
            row["cites_evidence"] = cites_evidence
            row["reference_recall"] = reference_recall(done["answer"], item.reference_answer)
            n_sent = max(1, len(re.findall(r"[.!?](\s|$)", done["answer"])))
            row["citations_per_sentence"] = round(len(done["citations"]) / n_sent, 2)
        print(
            f"[{i}/{len(items)}] {item.id}: {done['verdict']}"
            f" ({'ok' if row['correct_behaviour'] else 'WRONG'}),"
            f" ttft {row['ttft_ms']} ms",
            flush=True,
        )
        rows.append(row)

    answerable = [r for r in rows if "cites_evidence" in r]
    refuse = [r for r in rows if r["expected"] == "refuse"]
    metrics = {
        "n": len(rows),
        "behaviour_accuracy": _mean([float(r["correct_behaviour"]) for r in rows]),
        "answered_when_answerable": _mean([float(r["verdict"] == "answer") for r in answerable]),
        "refused_when_should": _mean([float(r["verdict"] == "refusal") for r in refuse]),
        "cites_evidence": _mean([float(r["cites_evidence"]) for r in answerable]),
        "reference_recall": _mean(
            [r["reference_recall"] for r in answerable if r["reference_recall"] is not None]
        ),
        "verdicts": {
            v: sum(r["verdict"] == v for r in rows) for v in sorted({r["verdict"] for r in rows})
        },
        "ttft_ms": {
            "p50": _pct([r["ttft_ms"] for r in rows if r["ttft_ms"]], 0.5),
            "p95": _pct([r["ttft_ms"] for r in rows if r["ttft_ms"]], 0.95),
        },
        "ttft_ms_llm_answers": {
            "p50": _pct([r["ttft_ms"] for r in rows if r["model"] and r["ttft_ms"]], 0.5),
            "p95": _pct([r["ttft_ms"] for r in rows if r["model"] and r["ttft_ms"]], 0.95),
        },
        "total_ms_p50": _pct([r["total_ms"] for r in rows if r["total_ms"]], 0.5),
    }
    return {"metrics": metrics, "per_question": rows}


def to_markdown(name: str, config: dict, result: dict, dataset_desc: str) -> str:
    m = result["metrics"]
    lines = [
        f"# Answer evaluation: {name}",
        "",
        f"- Dataset: {dataset_desc}",
        f"- Config: `{json.dumps(config)}`",
        f"- Behaviour accuracy (answer vs refuse as expected): {m['behaviour_accuracy']}",
        f"- Answered when answerable: {m['answered_when_answerable']};"
        f" refused when it should: {m['refused_when_should']}",
        f"- Cites the evidence: {m['cites_evidence']}; reference recall: {m['reference_recall']}",
        f"- Verdicts: {m['verdicts']}",
        f"- TTFT ms p50/p95, all: {m['ttft_ms']['p50']} / {m['ttft_ms']['p95']};"
        f" LLM answers only: {m['ttft_ms_llm_answers']['p50']} /"
        f" {m['ttft_ms_llm_answers']['p95']}",
        "",
        "| id | type | expected | verdict | cites evidence | ref. recall | ttft ms |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for r in result["per_question"]:
        lines.append(
            f"| {r['id']} | {r['type']} | {r['expected']} | {r['verdict']} |"
            f" {r.get('cites_evidence', '')} | {r.get('reference_recall') or ''} |"
            f" {r['ttft_ms']} |"
        )
    lines += ["", "## Answers", ""]
    for r in result["per_question"]:
        lines += [f"**{r['id']}** ({r['verdict']}): {r['answer']}", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from rag.api.routes.chat import get_answer_service

    p = argparse.ArgumentParser(prog="rag.evaluation.run_answers")
    p.add_argument("--name", default=None)
    p.add_argument("--datasets", nargs="+", type=Path, default=DEFAULT_DATASETS)
    p.add_argument("--include-unreviewed", action="store_true")
    p.add_argument("--sample", type=int, default=0, help="stratified subset of N items")
    p.add_argument("--model", help="override LLM_MODEL (Ollama) / ANTHROPIC_MODEL")
    p.add_argument("--context-tokens", type=int, help="override CONTEXT_MAX_TOKENS")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args(argv)

    settings = get_settings()
    if args.model:
        field = "anthropic_model" if settings.llm_provider == "anthropic" else "llm_model"
        setattr(settings, field, args.model)
    if args.context_tokens:
        settings.context_max_tokens = args.context_tokens
    items = [i for path in args.datasets for i in ds.load(path)]
    if not args.include_unreviewed:
        items = [i for i in items if i.reviewed]
    if args.sample:
        items = stratified_sample(items, args.sample)
    if not items:
        print("no items (only reviewed items count unless --include-unreviewed)", file=sys.stderr)
        return 1
    service = get_answer_service()
    config = {
        "provider": settings.llm_provider,
        "model": service.llm.model,
        "rewrite_model": service.rewriter.model,
        "prompt": f"{service.prompt.name}@{service.prompt.sha}",
        "context_max_tokens": settings.context_max_tokens,
        "answer_max_tokens": settings.answer_max_tokens,
        "retriever": service.retriever.config.describe(),
        "sample": args.sample or None,
    }
    name = args.name or f"answers:{config['model']}:ctx{settings.context_max_tokens}"
    reviewed = sum(i.reviewed for i in items)
    dataset_desc = (
        f"{', '.join(d.name for d in args.datasets)} ({len(items)} items, {reviewed} rev.)"
    )

    result = evaluate(items, service)
    report = to_markdown(name, config, result, dataset_desc)
    print(report)
    if args.no_save:
        return 0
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
                "dh": _sha(args.datasets),
                "c": json.dumps(config),
                "ch": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16],
                "m": json.dumps(result["metrics"]),
                "p": json.dumps(result["per_question"]),
            },
        )
    REPORTS.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w.-]+", "_", name)
    out = REPORTS / f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{safe}.md"
    out.write_text(report, encoding="utf-8")
    print(f"saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
