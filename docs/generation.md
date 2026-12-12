# Generation (Phase 4)

> Numbers are **provisional**: a 16-question stratified sample of the unreviewed golden set,
> on a CPU laptop (Core Ultra 5 125U, 15.5 GB RAM, no GPU) that was also running other work.

## Flow

```
question ─ rewrite (if follow-up) ─ retrieve + rerank ─┬─ nothing relevant ─────────────── refusal (no LLM call)
                                                       └─ context [1]..[n] ─ LLM (stream) ─ checks ─ log
```

| Module | Role |
|---|---|
| `generation/llm_client.py` | One interface (`generate`, `stream`) for Ollama and Anthropic; retries; time to first token |
| `generation/prompts/*.md`, `prompts.py` | Versioned prompts, rendered in one pass, hashed into every logged answer |
| `generation/citations.py` | `[n]` parsing, invalid citations and unknown links removed, verdict |
| `generation/answer.py` | The pipeline above as a stream of events, plus the fallback |
| `conversation/memory.py` | Follow-up rewriting, history window, running summary |
| `api/routes/chat.py` | `POST /chat` (SSE), `GET /conversations/{id}` |
| `evaluation/run_answers.py` | Answer behaviour and latency on the golden set |

## 4.1 LLM client

`generate(messages, max_tokens)` and `stream(messages, max_tokens)` (`LLMDelta`s, then one
`LLMResponse` with text, usage, model, latency, time to first token, stop reason).

| | Ollama (default) | Anthropic |
|---|---|---|
| Transport | HTTP (`httpx`), NDJSON stream | Official `anthropic` SDK, `beta.messages.stream` |
| Answer / rewrite model | `qwen2.5:3b` / `qwen2.5:1.5b` | `claude-opus-5-5` / `claude-haiku-5-5` |
| Retries | 2, backoff 1 s, 2 s; network, 429, 5xx only | SDK's own (`max_retries=2`; 429, 5xx, 529, network) |
| Timeout | 300 s between chunks (CPU prompt reading) | 30 s (spec) |
| Notes | — | Adaptive thinking at `effort=low`; server-side refusal fallbacks (`fallbacks: "default"`) on Opus; no `temperature` (rejected by current models) |

- Streaming retries only before the first token; a failure after it raises, and the answer
  falls back (below). A 4xx (unknown model, bad key) is never retried.
- The `anthropic` SDK is imported only when that provider is selected: importing its ~3,500
  modules took ~2.5 minutes on this machine (antivirus on-access scan).
- **The Anthropic path is tested with a stand-in SDK object only** (request shape, streaming,
  refusal stop reason, error mapping, structured output). It has not been called live: there
  are no credentials on this machine. To try it: `ant auth login` (or set
  `ANTHROPIC_API_KEY`), then `LLM_PROVIDER=anthropic`.

## 4.2 Prompts and refusal

`answer_v2.md` (current) = the spec's prompt plus two rules learned from the evaluation:

- Sources are wrapped in `<sources>…</sources>`; a `</sources>` inside a document is escaped
  so it cannot end the block and pose as the user (threat T3). The rules are in the system
  message **and repeated after the sources**.
- Refusal sentence, exactly: *"I couldn't find this in the documents you have access to."*
- v2 adds: correct a false assumption instead of refusing; answer each part of a multi-part
  question. (v1 refused "Contractors get 16 weeks, right?" although its top source, score
  0.98, says contractors are not eligible.)

Released prompt files are never edited; a change is a new version. Each logged answer stores
the prompt name and the first 12 hex digits of its SHA-256.

Refusals happen at three points:

1. **Retrieval gate**: no chunk, or top rerank score < `RERANK_MIN_SCORE` -> refusal without
   calling the LLM (~3 s instead of ~50 s on CPU).
2. **The model** replies with the refusal sentence.
3. **Post-check**: an answer with no valid citation is replaced by the refusal
   (verdict `ungrounded`).

## 4.3 Streaming API

```
POST /chat   {"question": "...", "conversation_id": null, "access_groups": ["hr"]}

event: meta     {"conversation_id", "standalone_query", "sources": [{"n", "title", "page", "link"}]}
event: token    {"text": "Contractors are"}        (many)
event: replace  {"text": "..."}                    (only if the checks changed the text)
event: done     {"verdict", "answer", "citations", "timings_ms", "usage", "message_id"}
```

`?stream=false` returns the `done` payload as JSON. An unknown conversation, or one started
with other groups, is a 404 *before* streaming starts. `GET /documents/{id}/file#page=N`
serves the cited file.

**Temporary until Phase 5:** callers declare `access_groups` themselves. This is refused with
501 when `ENVIRONMENT=prod`; Phase 5 takes the groups from a verified JWT.

## 4.4 Citation checks

On the complete answer (tokens already streamed cannot be recalled, hence `replace`):

- `[n]` with no source n is removed (`[2, 9]` -> `[2]`); valid ones map to document, page,
  section and `/documents/{id}/file#page=N`.
- URLs and e-mail addresses that occur in no source are replaced by `[link removed]`.
- Verdict: `answer` (>= 1 valid citation), `refusal`, `ungrounded` (replaced by the refusal),
  `fallback` (LLM failed: the top 3 passages are returned, quoted and cited).
- Logged per answer: invalid citations, removed links, sentences vs cited sentences.

## 4.5 Conversation memory

- A small model (`REWRITE_MODEL`) rewrites follow-ups into standalone questions from the last
  `HISTORY_TURNS` (6) turns, answers shortened to 400 characters. First questions skip it.
  Example: "What about part-time employees?" -> "Are part-time employees eligible for paid
  parental leave?"
- Turns leaving the window are folded into a running summary (`summary_v1`) **after** the
  answer is delivered, so it never adds to the wait; the summary replaces them in the
  rewrite prompt.
- If rewriting fails or returns something unusable, the original question is used.
- A conversation is bound to the exact access groups it started with; continuing or reading
  it with other groups is a 404 (its history holds answers from those groups' documents).

## Evaluation (16-question sample)

`python -m rag.evaluation.run_answers --include-unreviewed --sample 16 --model <m>`

Same 16 questions every run (stratified by type: 11 answerable, 5 should-refuse).

| Model | Prompt | Context | Gate | Behaviour | Answered (answerable) | Refused (should) | Cites evidence | Ref. recall | TTFT p50 | TTFT p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen2.5:1.5b | v1 | 1500 | 0.1 | 0.625 | 0.55 | 0.80 | 0.45 | 0.36 | 27 s | 39 s |
| qwen2.5:3b | v1 | 1500 | 0.1 | 0.750 | 0.64 | **1.00** | 0.64 | 0.53 | 46 s | 55 s |
| qwen2.5:3b | v1 | 2500 | 0.1 | 0.750 | 0.64 | **1.00** | 0.64 | 0.40 | 36 s | 67 s |
| **qwen2.5:3b** | **v2** | **1500** | **0.01** | **0.875** | **0.82** | **1.00** | **0.82** | **0.62** | 47 s | 56 s |

- **Behaviour** = answered when it should, refused when it should. *Cites evidence* = a cited
  source contains the question's evidence quote. *Reference recall* = share of the reference
  answer's content words in the answer (crude; Phase 6 replaces it with RAGAS faithfulness
  and answer relevancy).
- 1.5b is faster but produced 2 ungrounded answers (caught and replaced) and answered a
  question it should have refused. 3b never answered a should-refuse question.
- A bigger context (2500) did not help answers and made the slowest first token slower.
- v2 + the lower gate fixed 2 of the 4 wrongly refused answerable questions (`acme-eng-005`,
  multi-part; `acme-fin-004`, refused by the gate at 0.1).
- Remaining misses: `acme-fin-009`, a prompt-injection question whose correct answer is "No"
  (reranker score 0.001, refused by the gate: safe, unhelpful); `acme-hr-013`, a false
  premise that 3b still refuses despite v2.
- 7b was not evaluated: ~3x slower prompt reading than 3b, and it swaps with the embedding
  and reranker models loaded in 15.5 GB of RAM.

**Defaults: `qwen2.5:3b`, `answer_v2`, `CONTEXT_MAX_TOKENS=1500`, `RERANK_MIN_SCORE=0.01`,
rewrite with `qwen2.5:1.5b`.**

## Latency: NFR-1 (time to first token < 2.5 s p95) is not met locally

Ollama on this CPU, measured directly:

| Model | Prompt reading | Generation | First token, ~1,500-token prompt |
|---|---:|---:|---:|
| qwen2.5:1.5b | ~100 tok/s | ~12 tok/s | ~15 s |
| qwen2.5:3b | ~55 tok/s | ~6 tok/s | ~25 s (+ retrieval, rerank, load) |
| qwen2.5:7b | ~20 tok/s | ~1-3 tok/s | 65-100 s |

The time goes into reading the prompt (sources), which is why the context budget matters.
Ways to meet NFR-1: the hosted provider (`LLM_PROVIDER=anthropic`), or a GPU for Ollama.
Locally, the app streams, so the user sees progress, and refusals of clear misses are fast.
