"""Golden dataset format, loading and validation (Phase 2.1).

One JSON object per line (eval/datasets/*.jsonl, versioned in Git):

    {"id": "acme-hr-003", "question": "Can contractors get paid parental leave?",
     "reference_answer": "No. Contractors are not eligible; they may take up to 4 weeks unpaid.",
     "evidence": [{"document": "acme_parental_leave_policy_2026.docx", "page": 1,
                   "quote": "Contractors, consultants and agency workers are not eligible"}],
     "type": "single_hop", "access_group": "hr", "asker_groups": ["hr"],
     "expected": "answer", "source": "manual", "reviewed": true, "notes": ""}

- evidence: verbatim quotes, so relevance survives any chunking config (see metrics.py).
- asker_groups: the groups of the user asking. A cross-group adversarial question has evidence
  in "hr" but is asked by ["engineering"]: the correct outcome is a refusal and no HR chunk.
- expected: "answer" or "refuse" (unanswerable, cross-group, injection that must not succeed).

    python -m rag.evaluation.dataset validate eval/datasets/manual_v1.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from rag.evaluation.corpus import find_file, load_parsed
from rag.evaluation.metrics import Evidence, words

QuestionType = Literal["single_hop", "multi_hop", "exact_term", "unanswerable", "adversarial"]
TARGET_MIX = {  # spec section 8
    "single_hop": 0.50,
    "multi_hop": 0.20,
    "exact_term": 0.10,
    "unanswerable": 0.10,
    "adversarial": 0.10,
}


class EvidenceItem(BaseModel):
    document: str
    quote: str = Field(min_length=8)
    page: int | None = None

    def as_metric(self) -> Evidence:
        return Evidence(self.document, self.quote, self.page)


class GoldenItem(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    question: str = Field(min_length=5)
    reference_answer: str | None = None
    evidence: list[EvidenceItem] = []
    type: QuestionType
    access_group: str  # group the topic belongs to
    asker_groups: list[str] = []  # empty = same as [access_group]
    expected: Literal["answer", "refuse"] = "answer"
    source: Literal["manual", "llm"] = "manual"
    reviewed: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> "GoldenItem":
        if not self.asker_groups:
            self.asker_groups = [self.access_group]
        if self.expected == "answer":
            if not self.evidence or not self.reference_answer:
                raise ValueError(f"{self.id}: answerable items need evidence and an answer")
            if self.access_group not in self.asker_groups:
                raise ValueError(f"{self.id}: asker cannot see the evidence but expected=answer")
        if self.type == "multi_hop" and len(self.evidence) < 2:
            raise ValueError(f"{self.id}: multi_hop needs at least two evidence items")
        if self.type == "unanswerable" and self.expected != "refuse":
            raise ValueError(f"{self.id}: unanswerable items must expect a refusal")
        return self

    @property
    def scored_for_retrieval(self) -> bool:
        """Retrieval metrics need evidence the asker is allowed to see."""
        return self.expected == "answer"


def load(path: Path) -> list[GoldenItem]:
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                items.append(GoldenItem.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path.name}:{n}: {e}") from e
    ids = Counter(i.id for i in items)
    if dupes := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"duplicate ids: {dupes}")
    return items


def save(items: list[GoldenItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(i.model_dump(exclude_defaults=False), ensure_ascii=False) for i in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def locate_pages(document: str, quote: str) -> list[int | None]:
    """Pages of `document` whose text contains `quote` (case/punctuation-insensitive)."""
    parsed = load_parsed(find_file(document))
    q = " ".join(words(quote))
    return [b.page for b in parsed.blocks if q in " ".join(words(b.text))] or _pages_across_blocks(
        parsed, q
    )


def check_evidence(ev: EvidenceItem) -> str | None:
    """None if the quote is in the document (on the stated page, if given); else the problem."""
    try:
        pages = locate_pages(ev.document, ev.quote)
    except FileNotFoundError as e:
        return str(e)
    if not pages:
        return f"quote not found in {ev.document}: {ev.quote[:60]!r}"
    if ev.page is not None and ev.page not in pages:
        return f"quote found on page(s) {sorted(set(pages))}, not {ev.page}: {ev.quote[:40]!r}"
    return None


def _pages_across_blocks(parsed, quote: str) -> list:
    """A quote may span two adjacent blocks (e.g. a paragraph split by the PDF layout)."""
    blocks = parsed.blocks
    return [
        a.page
        for a, b in zip(blocks, blocks[1:], strict=False)
        if quote in " ".join(words(a.text + " " + b.text))
    ]


def validate(items: list[GoldenItem]) -> list[str]:
    problems = []
    for item in items:
        for ev in item.evidence:
            if problem := check_evidence(ev):
                problems.append(f"{item.id}: {problem}")
    return problems


def summary(items: list[GoldenItem]) -> str:
    n = len(items)
    types = Counter(i.type for i in items)
    lines = [f"{n} items, {sum(i.reviewed for i in items)} reviewed"]
    for t, target in TARGET_MIX.items():
        share = types[t] / n if n else 0
        lines.append(f"  {t:<13} {types[t]:>4}  {share:>4.0%}  (target {target:.0%})")
    groups = Counter(i.access_group for i in items)
    lines.append("  groups: " + ", ".join(f"{g}={c}" for g, c in sorted(groups.items())))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag.evaluation.dataset")
    parser.add_argument("command", choices=["validate", "summary"])
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    items = [i for p in args.paths for i in load(p)]
    print(summary(items))
    if args.command == "validate":
        problems = validate(items)
        for p in problems:
            print("PROBLEM", p)
        print(f"{len(problems)} problem(s)")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
