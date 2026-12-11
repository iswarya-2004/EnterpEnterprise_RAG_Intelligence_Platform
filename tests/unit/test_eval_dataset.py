import pytest
from pydantic import ValidationError

from rag.evaluation.dataset import GoldenItem, load, save
from rag.evaluation.generate import _overlap, _quote_ok

EV = {"document": "policy.docx", "quote": "Contractors are not eligible", "page": 1}


def _item(**kw):
    base = {
        "id": "q1",
        "question": "Can contractors get leave?",
        "reference_answer": "No.",
        "evidence": [EV],
        "type": "single_hop",
        "access_group": "hr",
    }
    return GoldenItem(**(base | kw))


def test_asker_defaults_to_topic_group():
    assert _item().asker_groups == ["hr"]


def test_answerable_needs_evidence_and_answer():
    with pytest.raises(ValidationError):
        _item(evidence=[])
    with pytest.raises(ValidationError):
        _item(reference_answer=None)


def test_cross_group_must_expect_refusal():
    with pytest.raises(ValidationError, match="cannot see"):
        _item(asker_groups=["engineering"])  # expected=answer but evidence is HR-only
    ok = _item(asker_groups=["engineering"], expected="refuse", type="adversarial")
    assert not ok.scored_for_retrieval


def test_multi_hop_needs_two_evidence_items():
    with pytest.raises(ValidationError, match="multi_hop"):
        _item(type="multi_hop")


def test_unanswerable_must_refuse():
    with pytest.raises(ValidationError):
        _item(type="unanswerable", evidence=[], reference_answer=None)
    _item(type="unanswerable", evidence=[], reference_answer=None, expected="refuse")


def test_round_trip_and_duplicate_ids(tmp_path):
    path = tmp_path / "g.jsonl"
    save([_item(), _item(id="q2")], path)
    assert [i.id for i in load(path)] == ["q1", "q2"]
    save([_item(), _item()], path)
    with pytest.raises(ValueError, match="duplicate"):
        load(path)


def test_generated_quote_must_be_verbatim():
    body = "Full-time employees accrue sick leave at 6.66 hours per month."
    assert _quote_ok("accrue sick leave at 6.66 hours per month", body)
    assert not _quote_ok("earn sick leave at 6.66 hours monthly", body)  # paraphrased
    assert not _quote_ok("6.66 hours", body)  # too short to be evidence


def test_word_overlap_flags_parroting():
    body = "Full-time employees accrue sick leave at 6.66 hours per month."
    assert _overlap("How do full-time employees accrue sick leave hours?", body) >= 0.8
    assert _overlap("How fast do I build up time off for illness?", body) < 0.5
