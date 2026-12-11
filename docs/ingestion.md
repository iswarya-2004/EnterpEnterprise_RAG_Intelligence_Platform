# Ingestion (Phase 1)

Upload → parse → clean → chunk → embed → store, with status
`queued → parsing → embedding → ready | failed` (FR-1).

```
POST /documents ──> save_upload (stream, hash, size/type checks) ──> documents row (queued)
                                                                          │ BackgroundTasks
parse_file ──> blocks (heading / paragraph / table, page, section path)   ▼
   └─ cleaning: unicode, hyphenation, soft wraps, running headers/footers
chunker (config) ──> chunks ≤ max tokens (embedding tokenizer)
embedder (bge-small, normalised, batched) ──> one transaction: delete old chunks, insert new, ready
```

Code: `src/rag/ingestion/` (parsers, cleaning, chunking, embed, pipeline, uploads, cli).
Run on a folder: `python -m rag.ingestion.cli ingest-folders sample_docs`.

## Parsing decisions

| Decision | Why | Evidence |
|---|---|---|
| Headings from PDF **bookmarks** first, font size only as fallback | Authors set bookmarks deliberately; font heuristics guess | 4 of 5 sample PDFs have bookmarks |
| Match bookmark titles against the **first 1–3 lines** of a block, ignoring section numbers, and split the heading off | NIST SP 800-63B draws "2.2.2." / title / body as one text block, and its bookmarks omit the numbers | Headings found in 800-63B: 3 → 84 |
| Running header/footer = text in the top/bottom 10 % band (or first/last block) repeated on ≥ 30 % of pages, compared with digits and roman numerals masked | "Page iv GAO-14-704G…" and "NIST SP 800-61r3 … April 2025" otherwise appear in every chunk | 8 % band missed the NIST header (ends at 73 pt of 792); a "first/last **2** blocks" rule deleted real headings on short pages (caught by a unit test) |
| Tables only searched on pages with ≥ 8 drawn lines/rectangles | `find_tables` costs 1–10 s per page; counting drawings ~3 ms | Without the filter, parsing the 48-page NIST PDF ran >5 min and once crashed PyMuPDF (segfault); with it, 49 s |
| Scanned PDF (< 50 chars/page) **fails** ingestion | A "ready" document with 0 chunks silently refuses every question about it (spec §9) | Unit + integration test |
| DOCX pages from `lastRenderedPageBreak` (Word-saved) or explicit page breaks; otherwise `None` | DOCX has no fixed pages; better no page than a wrong one | Unit test |

**Known gaps:** borderless tables become paragraphs; text in images needs OCR; the Colorado
handbook (no bookmarks) gets some cover-page lines as headings.

## Chunking strategies (FR-3)

All four measure size with the embedding model's tokenizer and guarantee
`token_count ≤ max_tokens ≤ 510` (bge-small reads 512 incl. `[CLS]`/`[SEP]` and silently
truncates the rest: notebook 00). Selected by `CHUNKING_STRATEGY`.

| Strategy | How | Overlap |
|---|---|---|
| `fixed` | Token windows | yes |
| `recursive` | Split on paragraphs → lines → sentences → clauses → words until it fits, then merge neighbours | yes |
| `structure` | Never crosses a section; packs whole paragraphs/tables; splits big tables by rows repeating the header; tiny sections merged forward; **chunk starts with its heading path** | no (sections are self-contained) |
| `semantic` | Embed each sentence; break where neighbour distance is in the top 15 %; headings always break | no |

Measured on the 8-document sample corpus (max 400 tokens, overlap 50; CPU):

| Strategy | Chunks | Mean tokens | p50 | p95 | < 50 tokens | Chunking time |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 576 | 397 | 400 | 400 | 0 % | 3.7 s |
| recursive | 599 | 355 | 374 | 399 | 1 % | 5.2 s |
| structure | 845 | 269 | 299 | 391 | 0 % | 3.4 s |
| semantic | 1320 | 152 | 112 | 380 | 14 % | 199.9 s |

Reading it: semantic chunking costs ~50× more (one embedding per sentence) and produces many
tiny chunks; structure produces more, smaller chunks than fixed because it stops at section
ends. **None of this says which retrieves best**: that is measured on the golden set in
Phase 3.5. The default (`structure`, 400) is a placeholder until then.

Structure-chunker rule found while checking real search results: a tiny section merges
forward only into a sibling or its own child. Merging "3.2 Rollback" into the next chunk put
it under the header "4. Escalation", which a citation would then show (unit test added).

### End-to-end ingestion of the sample corpus (CLI, CPU, bge-small, structure/400)

| Document | Pages | Chunks | Parse | Embed |
|---|---:|---:|---:|---:|
| OPM childbirth/adoption handbook | 146 | 304 | 51 s | 62 s |
| NIST SP 800-63B-4 | 129 | 218 | 65 s | 44 s |
| GAO Green Book 2014 | 86 | 109 | 5 s | 16 s |
| Colorado DOC handbook (no bookmarks) | 39 | 105 | 3 s | 12 s |
| NIST SP 800-61r3 | 48 | 90 | 54 s | 19 s |
| 3 Acme DOCX files | 3 each | 4–7 | < 0.2 s | < 1 s |

Total ≈ 6 minutes for 8 documents. PDF table detection dominates parse time on table-heavy
documents; embedding runs at ~5 chunks/s on CPU. Fine for a background job; a reason to move
ingestion out of the API process (Phase 8).

First retrieval sanity check (vector search only): "Can contractors get paid parental leave?"
ranks the Acme contractors chunk first (cosine 0.83). The same question restricted to the
`engineering` group returns only engineering chunks, but still with cosine ≈ 0.52: raw
similarity cannot say "not found", hence the reranker threshold in Phase 3.4.

## Storage decisions

- `UNIQUE (sha256, access_group)`, not `UNIQUE (sha256)`: a global key would let an engineer
  learn that a file exists in HR by uploading it (threat T2).
- `chunk_key = <sha256[:12]>#p<page>#c<n>`: stable across re-ingestion (BIGSERIAL ids are not),
  for golden-set references. Stable only for the same chunking config.
- `tsv` indexes section path + content: the heading carries meaning the body omits.
- Re-ingestion replaces chunks in one transaction: searches see the old or the new version,
  never half of each.
- Embedding model stored per document; startup compares it with `EMBED_MODEL` and `/health`
  returns 503 on mismatch (vectors from different models are not comparable).
- Interrupted ingestions (restart mid-job) are marked failed at startup after 30 minutes idle.

## Upload safety (more in Phase 5.4)

Streamed to disk while hashing (never fully in memory); 50 MB limit → 413 (checked from
`Content-Length` first, then while streaming); type from magic bytes and must match the
extension → 415; DOCX refused if it expands beyond 200 MB (zip bomb); stored as
`<sha256>.<ext>`, so a user's file name never becomes a path.

## Open items

- Ingestion runs in the API process (FastAPI `BackgroundTasks`). Moves to a separate worker
  container with a Redis queue in Phase 8, so a 150-page upload cannot slow down chat.
- No auth on `/documents` until Phase 5.
