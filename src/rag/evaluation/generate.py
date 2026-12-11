"""Draft golden-set candidates with a local LLM (Phase 2.1). Every draft needs human review.

    python -m rag.evaluation.generate --single 60 --multi 15        # resumable: run it again

For a sampled chunk the LLM writes a question an employee would ask, a short answer, and the
supporting quote copied verbatim. Drafts whose quote is not really in the chunk are discarded
(the LLM paraphrased or invented it). Multi-hop drafts use two nearby chunks of one document
and must quote both.

Known bias (spec section 8): generated questions tend to reuse the passage's own words, which
makes retrieval look better than it is with real users. Drafts with high word overlap are
flagged in `notes` so the reviewer can rephrase them.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

from sqlalchemy import text

from rag.config import get_settings
from rag.db.session import get_engine
from rag.evaluation import dataset as ds
from rag.evaluation.metrics import words
from rag.generation.llm_client import LLMError, OllamaClient

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "eval" / "datasets" / "candidates_v1.jsonl"
SKIP_DOCS_PREFIX = "acme_"  # synthetic docs are covered by the hand-written set
STOPWORDS = set(
    [
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "at",
        "by",
        "with",
        "is",
        "are",
        "be",
        "can",
        "do",
        "does",
        "what",
        "which",
        "who",
        "how",
        "when",
        "where",
        "why",
        "if",
        "i",
        "my",
        "me",
        "we",
        "our",
        "you",
        "your",
        "it",
        "this",
        "that",
        "from",
        "as",
        "under",
        "after",
        "before",
        "about",
    ]
)

SYSTEM = (
    "You write test questions for an internal company knowledge assistant. "
    "Write the way employees actually ask: short, plain words, their own vocabulary."
)

SINGLE_PROMPT = """Document: {title}
Section: {section}

Passage:
\"\"\"
{body}
\"\"\"

Write ONE question that an employee could ask and that this passage alone answers.
Rules:
- Use your own words. Do not copy distinctive phrases from the passage into the question.
- The question must make sense without seeing the passage (never say "the passage").
- answer: 1-2 sentences, only facts stated in the passage.
- quote: copy the shortest exact span (5-35 words) from the passage that supports the answer,
  character for character.
- If the passage has no concrete fact worth asking about (table of contents, references,
  acknowledgments, a list of figures), return an empty question."""

MULTI_PROMPT = """Document: {title}

Passage A:
\"\"\"
{body_a}
\"\"\"

Passage B:
\"\"\"
{body_b}
\"\"\"

Write ONE question that needs facts from BOTH passages to answer fully (for example a
comparison, or a condition in one passage and a number in the other).
Rules:
- Use your own words; the question must make sense without seeing the passages.
- answer: 1-3 sentences using facts from both passages only.
- quote_a / quote_b: the shortest exact span (5-35 words) copied character for character from
  passage A / passage B.
- If no natural question needs both passages, return an empty question."""

SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "quote": {"type": "string"},
    },
    "required": ["question", "answer", "quote"],
}
MULTI_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "quote_a": {"type": "string"},
        "quote_b": {"type": "string"},
    },
    "required": ["question", "answer", "quote_a", "quote_b"],
}


def _body(content: str, metadata: dict) -> str:
    header = (metadata or {}).get("header")
    if header and content.startswith(header):
        return content[len(header) :].strip()
    return content


def _looks_like_toc(body: str) -> bool:
    return body.count("....") >= 3 or len(re.findall(r"\. \. \.", body)) >= 3


def _quote_ok(quote: str, body: str) -> bool:
    q = " ".join(words(quote))
    return len(q.split()) >= 4 and q in " ".join(words(body))


def _overlap(question: str, body: str) -> float:
    qw = [w for w in words(question) if w not in STOPWORDS and len(w) > 2]
    bw = set(words(body))
    return sum(w in bw for w in qw) / len(qw) if qw else 0.0


def _load_chunks() -> dict[str, list[dict]]:
    sql = text(
        "SELECT c.id, c.chunk_index, c.page, c.section, c.content, c.metadata, c.token_count,"
        " d.filename, d.title, d.access_group FROM chunks c JOIN documents d"
        " ON d.id = c.document_id ORDER BY d.filename, c.chunk_index"
    )
    by_doc: dict[str, list[dict]] = {}
    with get_engine().connect() as conn:
        for r in conn.execute(sql).mappings():
            if r["filename"].startswith(SKIP_DOCS_PREFIX) or r["token_count"] < 100:
                continue
            row = dict(r)
            row["body"] = _body(r["content"], r["metadata"])
            if not _looks_like_toc(row["body"]):
                by_doc.setdefault(r["filename"], []).append(row)
    return by_doc


def _page(document: str, quote: str, fallback: int | None) -> int | None:
    pages = ds.locate_pages(document, quote)
    return pages[0] if pages else fallback


def _make_item(n: int, kind: str, chunks: list[dict], data: dict) -> ds.GoldenItem:
    doc = chunks[0]["filename"]
    quotes = [data["quote"]] if kind == "single_hop" else [data["quote_a"], data["quote_b"]]
    evidence = [
        ds.EvidenceItem(document=doc, quote=q.strip(), page=_page(doc, q, c["page"]))
        for q, c in zip(quotes, chunks, strict=True)
    ]
    overlap = max(_overlap(data["question"], c["body"]) for c in chunks)
    notes = [f"Generated from chunk(s) {[c['id'] for c in chunks]}."]
    if overlap >= 0.8:
        notes.append(f"High word overlap with the passage ({overlap:.0%}): consider rephrasing.")
    stem = re.sub(r"[^a-z0-9]+", "-", doc.lower().rsplit(".", 1)[0])[:24].strip("-")
    return ds.GoldenItem(
        id=f"gen-{stem}-{n:03d}",
        question=data["question"].strip(),
        reference_answer=data["answer"].strip(),
        evidence=evidence,
        type=kind,
        access_group=chunks[0]["access_group"],
        expected="answer",
        source="llm",
        reviewed=False,
        notes=" ".join(notes),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag.evaluation.generate")
    parser.add_argument("--single", type=int, default=60, help="single-hop drafts to keep")
    parser.add_argument("--multi", type=int, default=15, help="multi-hop drafts to keep")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    settings = get_settings()
    llm = OllamaClient(settings.llm_model, settings.ollama_base_url, settings.llm_timeout_s)
    existing = ds.load(args.out) if args.out.exists() else []
    used = {m for i in existing for m in re.findall(r"\d+", i.notes.split(".")[0])}
    have = {
        "single_hop": sum(i.type == "single_hop" for i in existing),
        "multi_hop": sum(i.type == "multi_hop" for i in existing),
    }
    n = len(existing)

    by_doc = _load_chunks()
    rng = random.Random(args.seed)
    # Round-robin over documents so long documents do not dominate.
    singles = {d: rng.sample(cs, len(cs)) for d, cs in by_doc.items()}
    pairs = {
        d: rng.sample([(a, b) for a, b in zip(cs, cs[1:], strict=False)], len(cs) - 1)
        for d, cs in by_doc.items()
        if len(cs) > 1
    }

    def jobs():
        docs = sorted(by_doc)
        while True:
            progressed = False
            for d in docs:
                if have["single_hop"] < args.single and singles[d]:
                    progressed = True
                    yield "single_hop", [singles[d].pop()]
                if have["multi_hop"] < args.multi and pairs.get(d):
                    progressed = True
                    yield "multi_hop", list(pairs[d].pop())
            if not progressed or (
                have["single_hop"] >= args.single and have["multi_hop"] >= args.multi
            ):
                return

    stats = {"kept": 0, "empty": 0, "bad_quote": 0, "error": 0}
    t0 = time.perf_counter()
    with args.out.open("a", encoding="utf-8") as out:
        for kind, chunks in jobs():
            if any(str(c["id"]) in used for c in chunks):
                continue
            if kind == "single_hop":
                c = chunks[0]
                prompt = SINGLE_PROMPT.format(
                    title=c["title"], section=c["section"] or "-", body=c["body"]
                )
                schema = SINGLE_SCHEMA
            else:
                a, b = chunks
                prompt = MULTI_PROMPT.format(title=a["title"], body_a=a["body"], body_b=b["body"])
                schema = MULTI_SCHEMA
            try:
                resp = llm.generate(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    max_tokens=300,
                    temperature=0.3,
                    json_schema=schema,
                )
                data = json.loads(resp.text)
            except (LLMError, json.JSONDecodeError) as e:
                stats["error"] += 1
                print(f"  error: {e}", flush=True)
                continue
            for c in chunks:
                used.add(str(c["id"]))
            if not data.get("question", "").strip():
                stats["empty"] += 1
                continue
            quotes = [data["quote"]] if kind == "single_hop" else [data["quote_a"], data["quote_b"]]
            if not all(_quote_ok(q, c["body"]) for q, c in zip(quotes, chunks, strict=True)):
                stats["bad_quote"] += 1
                continue
            n += 1
            item = _make_item(n, kind, chunks, data)
            out.write(item.model_dump_json() + "\n")
            out.flush()
            have[kind] += 1
            stats["kept"] += 1
            progress = (
                f"{have['single_hop']}/{args.single} single, {have['multi_hop']}/{args.multi} multi"
            )
            print(
                f"[{progress}] {resp.latency_s:.0f}s "
                f"{resp.usage.input_tokens}+{resp.usage.output_tokens} tok"
                f"  {item.question}",
                flush=True,
            )
    print(f"done in {time.perf_counter() - t0:.0f}s: {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
