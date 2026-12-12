# Enterprise RAG Intelligence Platform

A knowledge assistant: employees upload PDF/DOCX files and ask questions. It answers **only**
from documents they are allowed to see, cites the exact passages, and says when the documents
do not contain the answer. Retrieval quality and answer faithfulness are measured on a golden
dataset before and after every change.

> Status: **Phase 5 — Auth and security** done (JWT login, roles, access groups enforced in
> SQL, leakage and prompt-injection tests). Numbers are provisional until the Phase 2 golden set
> is human-reviewed.
> Docs: [problem.md](docs/problem.md) (requirements, threat model) ·
> [ingestion.md](docs/ingestion.md) (parsing, chunking) · [evaluation.md](docs/evaluation.md)
> (golden set, retrieval metrics, baseline) · [retrieval.md](docs/retrieval.md) ·
> [generation.md](docs/generation.md) · [security.md](docs/security.md) (auth, permissions, T1–T10).

## Stack

FastAPI · PostgreSQL 16 + pgvector (HNSW) + full-text search · sentence-transformers
(bge-small-en-v1.5, bge-reranker-base) · Ollama or a hosted LLM · RAGAS · Streamlit ·
Docker Compose · GitHub Actions

## Quick start (development)

Prerequisites: Python 3.11, Docker, [uv](https://docs.astral.sh/uv/).

```bash
# 1. Python environment (CPU-only PyTorch)
uv venv .venv --python 3.11
uv pip install -r requirements-dev.txt
uv pip install -e .

# 2. Configuration: copy, then replace every "change-me" (same password in all three places)
cp .env.example .env

# 3. Database (PostgreSQL 16 + pgvector on 127.0.0.1:5434)
docker compose up -d db
alembic upgrade head

# 4. Sample corpus (public PDFs + synthetic DOCX) and ingestion
python scripts/download_sample_docs.py
python scripts/make_sample_docx.py
python -m rag.ingestion.cli ingest-folders sample_docs   # ~6 min on CPU
python scripts/compare_chunkers.py                        # chunk statistics per strategy

# 5. Evaluation (docs/evaluation.md). Needs Ollama for drafting: `ollama pull qwen2.5:7b`
python -m rag.evaluation.generate                        # draft candidates (slow on CPU)
python -m rag.evaluation.review eval/datasets/candidates_v1.jsonl   # human review
python -m rag.evaluation.review --build                  # -> eval/datasets/golden_v1.jsonl
python -m rag.evaluation.run_retrieval                   # Recall@k, MRR, nDCG, leak check

# 6. Retrieval experiments (docs/retrieval.md). Add --include-unreviewed before review is done
python -m rag.evaluation.run_retrieval --mode semantic --rerank-model none
python -m rag.evaluation.run_retrieval --mode hybrid    # the configured default, reranked
python -m rag.evaluation.experiments                     # chunker x model grid in db rag_exp

# 7. Answers (docs/generation.md). Local: `ollama pull qwen2.5:3b` and `ollama pull qwen2.5:1.5b`
python -m rag.evaluation.run_answers --include-unreviewed --sample 16

# 8. Users (docs/security.md). The first admin comes from the CLI; the password is prompted
python -m rag.auth.cli create-user --email admin@example.com --role admin --groups hr,finance

# 9. API: log in, then send the token with every request
uvicorn rag.api.main:app --reload       # http://127.0.0.1:8000/health, /docs ("Authorize")
TOKEN=$(curl -s http://127.0.0.1:8000/auth/login -d username=admin@example.com \
  --data-urlencode "password=$PASSWORD" | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
curl -N http://127.0.0.1:8000/chat -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Are contractors eligible for paid parental leave?"}'

# 10. Tests (integration tests use TEST_DATABASE_URL from .env; the database is created for you)
pytest
```

Activate the venv first (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate`
elsewhere), or prefix commands with `.venv/Scripts/python -m`.

## Layout

```
src/rag/
  config.py        settings from env vars
  api/             FastAPI app and routes
  auth/            JWT, passwords, permissions            (Phase 5)
  ingestion/       parsers, cleaning, chunking, embedding (Phase 1)
  retrieval/       semantic, keyword, hybrid, rerank, context (Phase 3)
  generation/      LLM client, versioned prompts, citations (Phase 4)
  conversation/    history, query rewriting               (Phase 4)
  db/              engine/session, models, repositories
  observability/   logging, tracing, cost                 (Phase 7)
  evaluation/      golden-set format, metrics, generation, review, runner (Phase 2)
eval/              datasets (*.jsonl, versioned) and reports
notebooks/         00_llm_fundamentals.ipynb (Phase 0.3)
migrations/        Alembic, hand-written SQL
tests/             unit/, integration/, security/, e2e/
docs/              problem.md, decisions, runbooks
```

## Roadmap

| Phase | Topic | Status |
|---|---|---|
| 0 | Foundations: requirements, threat model, skeleton, LLM fundamentals | ✅ |
| 1 | Ingestion: parsing, cleaning, chunking, embedding, pipeline | ✅ |
| 2 | Evaluation dataset first: golden set, retrieval metrics | 🟡 review pending |
| 3 | Retrieval: semantic, keyword, hybrid RRF, rerank, experiments | ✅ |
| 4 | Generation: LLM client, prompts, streaming, citations, memory | ✅ |
| 5 | Auth and security: JWT, access groups in SQL, leakage + injection tests | ✅ |
| 6 | Answer evaluation: RAGAS, hallucination analysis, CI gate | |
| 7 | UI, feedback, logging, tracing | |
| 8 | Containers and CI/CD | |
| 9 | Production operations | |
