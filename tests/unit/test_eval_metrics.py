"""Metrics checked against values computed by hand."""

import math

import pytest

from rag.evaluation.metrics import (
    Evidence,
    Retrieved,
    hit_at_k,
    matches,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevance,
)

DOC = "policy.docx"


def test_quote_matches_ignoring_case_punctuation_and_table_pipes():
    chunk = Retrieved(DOC, "| Situation | Paid leave |\n| Birth parent | 16 weeks |")
    assert matches(chunk, Evidence(DOC, "birth parent: 16 weeks"))


def test_same_text_in_another_document_is_not_relevant():
    chunk = Retrieved("other.pdf", "Contractors are not eligible for paid parental leave.")
    assert not matches(chunk, Evidence(DOC, "Contractors are not eligible"))


def test_quote_cut_by_chunk_boundary_still_matches_if_mostly_present():
    quote = "Contractors consultants and agency workers are not eligible for paid parental leave"
    tail_cut = Retrieved(DOC, "... Contractors, consultants and agency workers are not eligible")
    assert matches(tail_cut, Evidence(DOC, quote))  # 9 of 13 words contiguous (> 60 %)
    only_start = Retrieved(DOC, "Contractors, consultants and")
    assert not matches(only_start, Evidence(DOC, quote))


def test_ranking_metrics_by_hand():
    # Ranks:      1         2      3          4      5
    rel = [set(), {0}, set(), {1}, set()]  # evidence 0 found at rank 2, evidence 1 at rank 4
    assert hit_at_k(rel, 1) == 0.0 and hit_at_k(rel, 2) == 1.0
    assert recall_at_k(rel, 2, 3) == 0.5 and recall_at_k(rel, 2, 5) == 1.0
    assert precision_at_k(rel, 5) == pytest.approx(2 / 5)
    assert reciprocal_rank(rel) == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(rel, 2, 5) == pytest.approx(dcg / ideal)


def test_no_relevant_chunk():
    rel = [set(), set()]
    assert reciprocal_rank(rel) == 0.0 and ndcg_at_k(rel, 1, 2) == 0.0
    assert recall_at_k(rel, 1, 2) == 0.0


def test_recall_undefined_without_evidence():
    with pytest.raises(ValueError):
        recall_at_k([set()], 0, 5)


def test_relevance_maps_chunks_to_evidence():
    evidence = [Evidence(DOC, "sixteen weeks"), Evidence(DOC, "form HR-17")]
    chunks = [Retrieved(DOC, "Use form HR-17 now"), Retrieved(DOC, "Birth: sixteen weeks")]
    assert relevance(chunks, evidence) == [{1}, {0}]


def test_ndcg_counts_each_evidence_once_and_never_exceeds_one():
    # Both chunks quote the only evidence item: the second adds nothing.
    assert ndcg_at_k([{0}, {0}, set()], 1, 3) == 1.0
    # Duplicate first, new evidence third: same as [{0}, set(), {1}].
    assert ndcg_at_k([{0}, {0}, {1}], 2, 3) == ndcg_at_k([{0}, set(), {1}], 2, 3) < 1.0
