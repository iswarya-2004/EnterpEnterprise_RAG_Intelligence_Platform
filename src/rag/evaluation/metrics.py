"""Retrieval metrics (Phase 2.2), written by hand so every number is explainable.

Relevance is judged against *evidence* (document + verbatim quote), not chunk IDs: chunk IDs
change with the chunking config, and comparing chunking configs is exactly what the golden set
is for (Phase 3.5). A retrieved chunk is relevant to an evidence item when it comes from the
same document and contains the quote (or most of it, if a chunk boundary cut the quote).

Definitions, for one question with evidence items E and a ranked list of retrieved chunks:
- relevant(chunk)   = chunk matches at least one evidence item
- Hit@k             = 1 if any of the top k is relevant
- Recall@k          = |evidence items matched by the top k| / |E|   (multi-hop needs all of them)
- Precision@k       = |relevant chunks in the top k| / k
- MRR               = 1 / rank of the first relevant chunk (0 if none in the list)
- nDCG@k            = DCG@k / ideal DCG@k with binary gains; the ideal ranking puts
                      min(|E|, k) relevant chunks first
"""

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

# A quote cut by a chunk boundary still counts if this share of its words appears contiguously.
PARTIAL_MATCH = 0.6
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Evidence:
    document: str  # file name, e.g. "acme_parental_leave_policy_2026.docx"
    quote: str
    page: int | None = None


@dataclass(frozen=True)
class Retrieved:
    document: str
    content: str
    chunk_id: int | str | None = None
    score: float | None = None
    page: int | None = None


def words(text: str) -> list[str]:
    """Lowercase alphanumeric tokens: ignores case, punctuation, table pipes and whitespace."""
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def matches(chunk: Retrieved, ev: Evidence) -> bool:
    if chunk.document != ev.document:
        return False
    q, c = words(ev.quote), words(chunk.content)
    if not q:
        return False
    if " ".join(q) in " ".join(c):
        return True
    m = SequenceMatcher(None, q, c, autojunk=False).find_longest_match(0, len(q), 0, len(c))
    return m.size >= max(PARTIAL_MATCH * len(q), min(len(q), 8))


def relevance(retrieved: Sequence[Retrieved], evidence: Sequence[Evidence]) -> list[set[int]]:
    """For each retrieved chunk, the indices of the evidence items it matches."""
    return [{i for i, ev in enumerate(evidence) if matches(ch, ev)} for ch in retrieved]


def hit_at_k(rel: list[set[int]], k: int) -> float:
    return float(any(rel[:k]))


def recall_at_k(rel: list[set[int]], n_evidence: int, k: int) -> float:
    if n_evidence == 0:
        raise ValueError("recall is undefined for a question without evidence")
    found = set().union(*rel[:k]) if rel[:k] else set()
    return len(found) / n_evidence


def precision_at_k(rel: list[set[int]], k: int) -> float:
    return sum(1 for r in rel[:k] if r) / k


def reciprocal_rank(rel: list[set[int]]) -> float:
    return next((1.0 / rank for rank, r in enumerate(rel, start=1) if r), 0.0)


def ndcg_at_k(rel: list[set[int]], n_evidence: int, k: int) -> float:
    """Binary gains, one per evidence item: a chunk gains only if it finds evidence not found
    higher up. Otherwise two chunks quoting the same passage (overlapping neighbours) would
    both count and nDCG could exceed 1."""
    dcg = 0.0
    found: set[int] = set()
    for rank, r in enumerate(rel[:k], start=1):
        if r - found:
            dcg += 1.0 / math.log2(rank + 1)
            found |= r
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(n_evidence, k) + 1))
    return dcg / ideal if ideal else 0.0
