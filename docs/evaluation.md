# Evaluation (Phase 2: dataset and retrieval metrics)

The golden set is built **before** the retrieval code is tuned, so every later choice
(chunking, hybrid search, reranking, prompts) is a measured experiment on the same questions.

## Files

| File | What |
|---|---|
| `eval/datasets/manual_v1.jsonl` | Hand-written items: every question type, all access groups, adversarial cases |
| `eval/datasets/candidates_v1.jsonl` | LLM-drafted items (Ollama, `qwen2.5:7b`), to review |
| `eval/datasets/golden_v1.jsonl` | **The golden set**: reviewed items only, built by `review --build` |
| `eval/reports/` | One Markdown + JSON report per run (git-ignored); every run is also in `eval_runs` |

## Item format

```json
{"id": "acme-hr-002", "question": "Can contractors get paid parental leave?",
 "reference_answer": "No. Contractors ... are not eligible ...; up to 4 weeks unpaid ...",
 "evidence": [{"document": "acme_parental_leave_policy_2026.docx", "page": 1,
               "quote": "Contractors, consultants and agency workers are not eligible ..."}],
 "type": "single_hop", "access_group": "hr", "asker_groups": ["hr"],
 "expected": "answer", "source": "manual", "reviewed": true}
```

**Deviation from the spec: evidence quotes instead of gold chunk IDs.** Chunk IDs (and even
`chunk_key`) depend on the chunking configuration, and Phase 3.5 compares chunking
configurations on this very dataset. A gold label tied to one chunker would score every other
chunker as wrong. A quote is chunker-independent: a retrieved chunk is relevant when it comes
from the evidence document and contains the quote (or ≥ 60 % of its words contiguously, when a
chunk boundary cut it). `dataset validate` checks that every quote really is in the document
on the stated page.

`asker_groups` makes access control part of the evaluation: a question whose evidence is in
`hr` but asked by an `engineering` user must be refused, and any HR chunk in its results is
reported as a **leak** (the run exits non-zero).

## Building the golden set

```bash
python -m rag.evaluation.generate --single 60 --multi 15     # drafts, resumable (~1.5 h on CPU)
python -m rag.evaluation.review eval/datasets/manual_v1.jsonl
python -m rag.evaluation.review eval/datasets/candidates_v1.jsonl
python -m rag.evaluation.review --build                      # validate + write golden_v1.jsonl
python -m rag.evaluation.dataset summary eval/datasets/golden_v1.jsonl
```

Generation guards: the LLM must copy its supporting quote verbatim, and drafts whose quote is
not in the chunk are discarded; table-of-contents chunks and chunks under 100 tokens are
skipped; documents are sampled round-robin so the 146-page handbook does not dominate.
Drafts whose question reuses ≥ 80 % of the passage's content words are flagged: synthetic
questions tend to copy the passage's wording, which flatters retrieval (spec section 8). Rephrase
them in review.

**Every item needs a human decision**, including the hand-written ones (drafted by the
assistant). In review, check: would an employee ask this, in these words; is the answer right
and complete from the evidence alone; is the evidence what actually answers it.

Target mix (spec): 50 % single-fact, 20 % multi-hop, 10 % exact-term, 10 % unanswerable,
10 % adversarial. The manual set carries the multi-hop, exact-term, unanswerable and
adversarial items; generation adds single-hop and multi-hop.

## Retrieval metrics (`src/rag/evaluation/metrics.py`)

| Metric | Question it answers |
|---|---|
| Hit@k | Did any relevant chunk make the top k? |
| Recall@k | What share of the evidence items is covered by the top k? (multi-hop needs all) |
| Precision@k | What share of the top k is relevant? (low by design when a question has 1 evidence item and k = 5: max 0.2–0.4) |
| MRR | How high is the first relevant chunk? |
| nDCG@10 | Ranking quality, binary gains, ideal = min(|evidence|, k) relevant chunks first |

Written by hand (not a library) and unit-tested against values computed by hand.

```bash
python -m rag.evaluation.run_retrieval --name <experiment>              # reviewed items only
python -m rag.evaluation.run_retrieval --include-unreviewed --no-save   # quick look
```

## First baseline (manual set, before review)

Vector search only, bge-small, structure chunker (400 tokens), 54 items / 44 scored:

| Slice | n | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| overall | 44 | 0.682 | 0.864 | **0.841** | **0.763** | 0.814 |
| single_hop | 29 | 0.690 | 0.862 | 0.862 | 0.769 | 0.855 |
| multi_hop | 7 | 0.714 | 0.857 | 0.714 | 0.776 | 0.698 |
| exact_term | 6 | 0.500 | 0.833 | 0.833 | 0.639 | 0.689 |

nDCG@10 here was computed before a Phase 3 fix (a chunk repeating already-found evidence no
longer counts again; values could exceed 1) and is slightly inflated. Phase 3 results:
`docs/retrieval.md`.

- Recall@5 is just under the 0.85 target; MRR above 0.70. Exact-term lookups are weakest
  (Hit@1 0.50; "Which publication does SP 800-61r3 supersede?" misses entirely): the case
  keyword search should fix in Phase 3.2.
- No leaks for the cross-group questions.
- Mean top-1 cosine is 0.75 for answerable and 0.62 for should-refuse questions: the ranges
  overlap, so a cosine threshold cannot implement "I don't know". Phase 3.4 tests the
  cross-encoder score instead.
- Latency, query embedding + search: p50 95 ms, p95 158 ms.

These numbers are provisional: the final baseline is re-run on the reviewed golden set.

## Local LLM note

Drafting one candidate with `qwen2.5:7b` on this laptop CPU (Core Ultra 5 125U, no GPU) takes
50–130 s for a ~400–600-token prompt. That is fine for offline dataset work, but far from the
2.5 s time-to-first-token target for answering (NFR-1); Phase 4 must measure it and decide
between a smaller local model and a hosted one.
