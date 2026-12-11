"""Human review of golden-set items (Phase 2.1), and building the final golden set.

    python -m rag.evaluation.review eval/datasets/candidates_v1.jsonl   # interactive
    python -m rag.evaluation.review eval/datasets/manual_v1.jsonl
    python -m rag.evaluation.review --build                             # -> golden_v1.jsonl

For each unreviewed item it shows the question, answer and every evidence quote inside its
surrounding document text. Check three things:
  1. Would a real employee ask this, in these words? (Rephrase if it parrots the passage.)
  2. Is the answer correct and complete, using only the evidence?
  3. Is the evidence really what answers it, and is nothing else needed?
Progress is saved after every decision; rejected items go to <file>.rejected.jsonl.
"""

import argparse
import sys
import textwrap
from pathlib import Path

from rag.evaluation import dataset as ds
from rag.evaluation.corpus import find_file, load_parsed
from rag.evaluation.metrics import words

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "eval" / "datasets"
SOURCES = [DATASETS / "manual_v1.jsonl", DATASETS / "candidates_v1.jsonl"]
GOLDEN = DATASETS / "golden_v1.jsonl"


def _context(ev: ds.EvidenceItem, width: int = 500) -> str:
    try:
        parsed = load_parsed(find_file(ev.document))
    except FileNotFoundError as e:
        return f"  ({e})"
    q = " ".join(words(ev.quote))
    for b in parsed.blocks:
        if q in " ".join(words(b.text)):
            text = " ".join(b.text.split())
            first = words(ev.quote)[0]
            pos = max(0, text.lower().find(first) - width // 3)
            return textwrap.fill(
                ("…" if pos else "") + text[pos : pos + width] + "…",
                100,
                initial_indent="    ",
                subsequent_indent="    ",
            )
    return "    (quote not found in the parsed document!)"


def _show(item: ds.GoldenItem, index: int, total: int) -> None:
    print("\n" + "=" * 100)
    print(
        f"[{index}/{total}] {item.id}  type={item.type}  topic={item.access_group}  "
        f"asker={item.asker_groups}  expected={item.expected}  source={item.source}"
    )
    print(f"\nQ: {item.question}")
    print(f"A: {item.reference_answer}")
    for n, ev in enumerate(item.evidence, start=1):
        print(f"\nEvidence {n}: {ev.document} p.{ev.page}\n  quote: {ev.quote!r}\n  context:")
        print(_context(ev))
    if item.notes:
        print(f"\nnotes: {item.notes}")


def _save(path: Path, items: list[ds.GoldenItem]) -> None:
    tmp = path.with_suffix(".tmp")
    ds.save(items, tmp)
    tmp.replace(path)


def review(path: Path) -> None:
    items = ds.load(path)
    rejected_path = path.with_name(path.stem + ".rejected.jsonl")
    todo = [i for i in items if not i.reviewed]
    print(f"{len(todo)} of {len(items)} items to review in {path.name}")
    for n, item in enumerate(todo, start=1):
        _show(item, n, len(todo))
        while True:
            choice = (
                input("\n[a]ccept  edit [q]uestion  edit a[n]swer  [r]eject  [s]kip  e[x]it > ")
                .strip()
                .lower()
            )
            if choice == "q":
                item.question = input("new question: ").strip() or item.question
            elif choice == "n":
                item.reference_answer = input("new answer: ").strip() or item.reference_answer
            elif choice == "a":
                item.reviewed = True
                item.notes = item.notes.replace(
                    "Drafted by the assistant; needs human review.", "Drafted by the assistant."
                ).strip()
                break
            elif choice == "r":
                reason = input("reason (optional): ").strip()
                item.notes = f"{item.notes} Rejected: {reason}".strip()
                with rejected_path.open("a", encoding="utf-8") as f:
                    f.write(item.model_dump_json() + "\n")
                items.remove(item)
                break
            elif choice == "s":
                break
            elif choice == "x":
                _save(path, items)
                print("saved")
                return
            if choice in ("q", "n"):
                _show(item, n, len(todo))
        _save(path, items)
    print(f"\nall done: {sum(i.reviewed for i in items)} reviewed in {path.name}")


def build() -> int:
    items = [i for p in SOURCES if p.exists() for i in ds.load(p)]
    reviewed = [i for i in items if i.reviewed]
    print(f"{len(reviewed)} reviewed of {len(items)} items in {[p.name for p in SOURCES]}")
    problems = ds.validate(reviewed)
    for p in problems:
        print("PROBLEM", p)
    if problems:
        return 1
    ds.save(reviewed, GOLDEN)
    print(ds.summary(reviewed))
    print(f"wrote {GOLDEN.relative_to(ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag.evaluation.review")
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--build", action="store_true", help="write golden_v1.jsonl")
    args = parser.parse_args(argv)
    if args.build:
        return build()
    if not args.path:
        parser.error("give a dataset file to review, or --build")
    review(args.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
