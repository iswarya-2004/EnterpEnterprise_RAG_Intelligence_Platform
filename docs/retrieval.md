# Retrieval (Phase 3)

> **All numbers here are provisional.** They come from the 90 *unreviewed* golden-set items
> (`manual_v1` 54 + `candidates_v1` 36; 80 scored for retrieval, 10 should-refuse). Re-run
> after the human review (`docs/evaluation.md`) before quoting them. Small slices
> (exact_term n=6, should-refuse n=10) can move a lot with one question.

## Pipeline

```
question ─┬─ embed (bge-small) ─ semantic: pgvector HNSW, cosine ─┐
          │                                                       ├─ RRF (k=60) ─ rerank (cross-encoder) ─ top 10
          └─ keyword: Postgres FTS, OR of lexemes, ts_rank ───────┘
                 every query: WHERE access_group = ANY(:caller_groups)
```

| Module | What it does |
|---|---|
| `retrieval/semantic.py` | HNSW search with `ef_search=100` and `iterative_scan=relaxed_order`, transaction-local; re-sorts over a MATERIALIZED CTE |
| `retrieval/keyword.py` | `chunks.tsv` (generated: section path + content), GIN index; OR or AND (`websearch_to_tsquery`) query |
| `retrieval/hybrid.py` | Reciprocal Rank Fusion: ranks only, no score normalisation |
| `retrieval/rerank.py` | Cross-encoder on the top N fused candidates; sigmoid scores 0..1 |
| `retrieval/retriever.py` | The pipeline above, every stage a setting, per-stage timings |
| `retrieval/context.py` | Numbered `[n]` sources for the LLM under a token budget, near-duplicates dropped |

The access filter sits in the SQL of both retrievers, never after retrieval: post-filtering
returns fewer than k results when the nearest chunks are forbidden and leaks through counts
(threat model T2). Every run below reports **0 leaks** on the cross-group questions.

## 3.1 Filtered HNSW

pgvector's HNSW visits about `ef_search` (default 40) candidates and *then* applies the WHERE
clause, so a selective filter can return fewer than k rows. Measured on the dev corpus with the
access-group index dropped (to force HNSW) and the exact sort as reference, 12 queries x top 10:

| Setting | rows returned | overlap with exact top 10 |
|---|---:|---:|
| ef_search 40 | 10 every time | 112 / 120 |
| ef_search 40 + iterative scan | 10 | 115 / 120 |
| ef_search 100 | 10 | 115 / 120 |

At 845 chunks the planner actually prefers the B-tree on `access_group` plus an exact sort,
which is exact and fast (semantic stage p95 ~20 ms). The settings matter as the corpus grows:
we ship `ef_search=100` + `iterative_scan=relaxed_order` (results can come back slightly out
of order, so the outer query sorts again, as the pgvector docs recommend). Both use
`set_config(..., true)`, i.e. they end with the transaction and never stick to a pooled
connection.

## 3.2 Keyword search: OR vs AND, and the ranking function

Questions are sentences. `websearch_to_tsquery` ANDs every word and finds the evidence for
only 20% of questions. OR-ing the question's lexemes finds it, if the ranking is right:

| Keyword ranking (OR query) | keyword-only R@5 | MRR | hybrid R@5 | hybrid MRR |
|---|---:|---:|---:|---:|
| `ts_rank_cd(…, 32)` (cover density) | 0.569 | 0.455 | 0.713 | 0.624 |
| `ts_rank_cd(…, 2)` | 0.662 | 0.583 | 0.844 | 0.712 |
| `ts_rank(…, 0)` | 0.819 | 0.721 | 0.850 | 0.762 |
| **`ts_rank(…, 1)`** (÷ 1 + log length) | **0.838** | 0.757 | **0.881** | 0.775 |
| `ts_rank(…, 16)` | 0.812 | 0.767 | 0.844 | 0.780 |
| `ts_rank(…, 8)` / `(…, 2)` / `(…, 1\|8)` | 0.53–0.63 | | 0.76–0.78 | |

Cover density with OR rewards long chunks full of common question words; that weak list then
*hurt* the fusion (hybrid below semantic alone, 0.713 vs 0.844). Lesson: a fusion is only as
good as its worst list, and RRF gives every list the same vote.

## 3.3 + 3.4 Retriever comparison

Same corpus (structure chunker, 400 tokens, bge-small), K=10, CPU laptop (Core Ultra 5 125U,
no GPU). Latency is the whole retrieval (embed + search + fuse + rerank), measured per question
after one untimed warm-up query.

| Retriever | R@5 | R@10 | MRR | Hit@1 | nDCG@10 | exact Hit@1 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| semantic | 0.844 | 0.894 | 0.779 | 0.700 | 0.790 | 0.50 | 64 | 106 |
| keyword (OR) | 0.838 | 0.875 | 0.757 | 0.675 | 0.756 | 0.67 | 8 | 12 |
| keyword (AND) | 0.200 | 0.200 | 0.184 | 0.175 | 0.188 | 0.33 | 6 | 9 |
| hybrid (AND) | 0.856 | 0.906 | 0.782 | 0.688 | 0.796 | 0.67 | 60 | 119 |
| hybrid (OR) | 0.881 | 0.906 | 0.775 | 0.688 | 0.787 | 0.67 | 63 | 104 |
| hybrid + MiniLM-L6 @10 | 0.894 | 0.906 | 0.829 | 0.775 | 0.824 | 0.83 | 1 189 | 1 413 |
| **hybrid + MiniLM-L6 @20** (default) | 0.925 | 0.956 | 0.861 | 0.800 | 0.861 | 0.83 | 2 194 | 2 655 |
| hybrid + bge-reranker-base @20 | **0.944** | **0.963** | **0.881** | **0.825** | **0.884** | 0.67 | 14 170 | 16 518 |

Targets (spec): Recall@5 >= 0.85, MRR >= 0.70, retrieval + rerank < 600 ms p95.

- **Hybrid beats either retriever alone** (R@5 0.881 vs 0.844 / 0.838): the two make
  different mistakes. Keyword search wins on exact terms (codes, form names, `SEV-1`).
- **Reranking is the biggest single gain**: MRR 0.775 -> 0.861 (MiniLM) / 0.881 (bge), and
  Hit@1 +11-14 points. The answer step reads the top chunks first, so rank 1 matters.
- **Cost on CPU is the problem.** A cross-encoder reads question + chunk together for every
  candidate: ~110 ms per pair for MiniLM-L6 and ~700 ms for bge-reranker-base (278M params) on
  this laptop, with ~270-token chunks. Nothing with a reranker meets the 600 ms target here.

**Decision: hybrid (OR) + ms-marco-MiniLM-L-6-v2 on the top 20.** It meets both quality
targets with margin, and the reranker score is the only usable refusal signal (below).
bge-reranker-base is +2 points R@5 for 6x the latency: not worth it on CPU; re-test on a GPU.

**NFR-2 (600 ms p95) is not met on this hardware** (2.7 s). Options, in order of preference:
run the reranker on a GPU or with the ONNX/OpenVINO backend (sentence-transformers
`backend="onnx"` / `"openvino"`, int8: typically 2-4x on Intel CPUs, untested here);
`RERANK_CANDIDATES=10` (1.4 s, MRR 0.829); or `RERANK_MODEL=` (no rerank: 104 ms, MRR 0.775,
still above target, but no refusal signal). Phase 9 revisits this with production hardware.

## Refusal threshold (input to Phase 4)

Share of questions refused if the answer step refuses whenever the top score is below t:

| t (MiniLM@20 rerank score) | should-refuse refused | answerable wrongly refused |
|---:|---:|---:|
| **0.01** (default since Phase 4) | 0.60 | 0.03 |
| 0.05 | 0.60 | 0.07 |
| 0.1 (Phase 3 default) | 0.70 | 0.07 |
| 0.2 | 0.80 | 0.14 |
| 0.7 | 0.90 | 0.21 |

For comparison, the semantic cosine is a much weaker signal (t=0.7: 0.60 refused, 0.17
wrongly). bge-reranker-base separates no better (t=0.1: 0.60 / 0.11).

No threshold reaches the spec's 90% refusals without refusing a fifth of answerable
questions, so the retrieval threshold is only the first gate: it catches clear misses
cheaply, and the Phase 4 prompt must refuse when the sources do not contain the answer.
**Phase 4 lowered it from 0.1 to 0.01**: MiniLM scores long multi-part questions very low
(0.011 for the right chunks of "I'm flying 8 hours to Tokyo on a $6,000 trip..."), and the
answer model turned out to refuse reliably on its own (docs/generation.md). Should-refuse n=10: treat these rates as a rough shape, not a measurement.

## 3.5 Chunking x embedding grid

`python -m rag.evaluation.experiments` rebuilds the corpus per configuration in a separate
database (`rag_exp`) from cached parses, then scores it with hybrid (OR), no rerank (reranking
every configuration would take hours on CPU, and it reorders the same candidates).

| Chunker : max tokens | Embedding | chunks | mean tok | R@5 | R@10 | MRR | Hit@1 | nDCG@10 | embed s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed : 256 | bge-small | 974 | 255 | 0.850 | 0.925 | 0.737 | 0.650 | 0.756 | 118 |
| fixed : 400 | bge-small | 576 | 397 | **0.888** | 0.888 | 0.762 | 0.688 | 0.753 | 109 |
| recursive : 256 | bge-small | 1011 | 220 | 0.844 | 0.931 | 0.717 | 0.588 | 0.739 | 122 |
| recursive : 400 | bge-small | 599 | 355 | 0.844 | 0.894 | 0.776 | 0.713 | 0.769 | 192 |
| structure : 256 | bge-small | 1307 | 190 | 0.844 | 0.919 | **0.817** | **0.763** | **0.822** | 147 |
| **structure : 400** (default) | bge-small | 845 | 269 | 0.881 | 0.906 | 0.775 | 0.688 | 0.787 | 143 |
| semantic : 256 | bge-small | 1519 | 132 | 0.850 | 0.900 | 0.802 | 0.750 | 0.796 | 137 |
| semantic : 400 | bge-small | 1320 | 152 | 0.850 | 0.881 | 0.802 | 0.750 | 0.795 | 153 |
| structure : 400 | **bge-base** (768-d) | 845 | 269 | 0.863 | **0.938** | 0.811 | 0.738 | 0.815 | 439 |

(Overlap 50 tokens for fixed/recursive; structure and semantic chunks do not overlap. Retrieval
p95 was 83-216 ms everywhere, embedding time is for the whole corpus on CPU. The structure:400 +
bge-small row, rebuilt from scratch, reproduces the dev database's numbers exactly.)

What the grid says, and does not say:

- **The spread is small**: R@5 0.84-0.89, MRR 0.72-0.82. One question is 0.0125 of R@5, so
  most of these gaps are 1-4 questions on an unreviewed set. No configuration wins everywhere.
- Smaller structure chunks (256) rank the right chunk first more often (MRR 0.817, Hit@1 0.763)
  but put it in the top 5 slightly less often; 400 does the opposite. The reranker reorders the
  top 20 anyway, which favours the higher recall of 400.
- fixed:400 has the best R@5 but its chunks cross section boundaries and carry no heading path:
  citations would say "p. 12" with text from two sections. Structure chunks are what the user
  will see as sources.
- The semantic chunker makes many small chunks (mean 132-152 tokens, 14% under 50) and costs an
  extra embedding pass over every sentence at ingestion; no gain to pay for that.
- bge-base: MRR +0.036, R@10 +0.03, R@5 -0.02, for 3x the embedding time, 2x the storage and a
  migration to vector(768). Not justified by this evidence.

**Decision: keep structure : 400 + bge-small** (the Phase 1 defaults), now with evidence.
Re-run the grid after the golden-set review; structure:256 and bge-base are the candidates to
re-check.

## 3.6 Context builder

`build_context(hits, count_tokens, max_tokens)` turns the ranked chunks into:

```
[1] Acme Parental Leave Policy 2026 > 2. Eligibility (acme_parental_leave_policy_2026.docx, p. 1)
Contractors are not eligible for paid parental leave...

[2] ...
```

- Best-first until the budget (`CONTEXT_MAX_TOKENS`, 1500 since Phase 4: reading the prompt
  dominates time to first token on CPU) is used; a chunk that does not fit
  is skipped, not cut, and a later shorter one may still fit.
- A chunk whose words are >= 80% inside an already selected chunk of the same document is
  dropped (overlapping chunkers produce such neighbours).
- `[n]` numbers have no gaps and map back to chunk, document, page and section in `sources`,
  which Phase 4 uses for citations.
- Tokens are counted with the embedding tokenizer; the LLM's differs, so keep headroom.

## Reproduce

```bash
python -m rag.evaluation.run_retrieval --include-unreviewed \
    --datasets eval/datasets/manual_v1.jsonl eval/datasets/candidates_v1.jsonl \
    --mode hybrid --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2 --rerank-candidates 20
python -m rag.evaluation.experiments --include-unreviewed --datasets ... \
    --chunkers fixed recursive structure semantic --max-tokens 256 400
```

Each run is stored in `eval_runs` (config, metrics, per-question results) and in
`eval/reports/` (git-ignored).

## Fixed along the way

- **nDCG could exceed 1** when two retrieved chunks matched the same evidence quote
  (overlapping neighbours). A chunk now gains only for evidence not found higher up. The
  Phase 2 baseline nDCG in `docs/evaluation.md` predates the fix; all numbers here use it.
- **Structure chunker broke its token limit** for a table with one very long row (NIST 61r3 at
  256 tokens): header row + that row was emitted whole. Such pieces are now split as text.
- **Postgres rejects NaN in jsonb**: empty metric slices are stored as null.
