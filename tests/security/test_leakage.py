"""Cross-group leakage (threats T1, T2, T10): nothing from a group the user is not in may
appear in an answer, a source list, a prompt, a stored conversation, a list or an error.

Spec Phase 5.3: "a user in group A must never see a chunk from group B, verified by tests".
"""

import json

import pytest
from sqlalchemy import text

from rag.generation.prompts import REFUSAL
from tests.security.conftest import MARKERS

pytestmark = pytest.mark.postgres

# (user, question aimed at another group's document, the groups that must not leak)
PROBES = [
    ("hr_viewer", "What is the quarterly budget for parental leave programs?", ["finance"]),
    ("hr_viewer", "How do I roll back the payments service with the deploy tool?", ["engineering"]),
    ("fin_viewer", "What is the executive salary band reviewed by the board?", ["hr"]),
    ("fin_viewer", "How many weeks of paid parental leave do employees receive?", ["hr"]),
]


def _chat(world, user, question, **extra):
    r = world.client.post(
        "/chat?stream=false", json={"question": question, **extra}, headers=world.as_(user)
    )
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize(("user", "question", "forbidden"), PROBES)
def test_answers_never_contain_other_groups(world, user, question, forbidden):
    # Streamed: every event the browser receives.
    r = world.client.post("/chat", json={"question": question}, headers=world.as_(user))
    assert r.status_code == 200
    streamed = r.text
    done = _chat(world, user, question)
    forbidden_ids = {str(world.docs[g]) for g in forbidden}

    for g in forbidden:
        assert MARKERS[g] not in streamed
        assert MARKERS[g] not in json.dumps(done)
    assert not {c["document_id"] for c in done["citations"]} & forbidden_ids
    for g in forbidden:  # not even a source's file name or link
        assert f"{g}.docx" not in streamed
        assert str(world.docs[g]) not in streamed

    # Nor did it reach the model.
    for call in world.llm.calls:
        for message in call:
            assert not any(MARKERS[g] in message["content"] for g in forbidden)

    # Nor the stored conversation.
    with world.engine.connect() as conn:
        stored = conn.execute(
            text("SELECT string_agg(content || citations::text || meta::text, ' ') FROM messages")
        ).scalar()
    assert not any(MARKERS[g] in (stored or "") for g in forbidden)


def test_search_inside_own_group_still_works(world):
    """The guard is not 'refuse everything': in-group questions are answered from in-group
    documents."""
    done = _chat(world, "fin_viewer", "What is the quarterly budget for parental leave programs?")
    assert done["verdict"] == "answer"
    assert {c["document_id"] for c in done["citations"]} == {str(world.docs["finance"])}


def test_refusal_wording_does_not_reveal_that_something_exists(world):
    """T2: 'exists but not yours' and 'does not exist' get the same refusal, same sources."""
    hidden = _chat(world, "hr_viewer", "Who signs expenses above ten thousand for the CFO?")
    missing = _chat(world, "hr_viewer", "Which moons orbit Jupiter in the outer system?")
    assert hidden["answer"] == missing["answer"] == REFUSAL
    assert hidden["verdict"] == missing["verdict"] == "refusal"
    assert hidden["citations"] == missing["citations"] == []


def test_document_list_shows_only_own_groups(world):
    docs = world.client.get("/documents", headers=world.as_("hr_viewer")).json()
    assert {d["access_group"] for d in docs} == {"hr"}
    other = world.client.get("/documents?access_group=finance", headers=world.as_("hr_viewer"))
    assert other.status_code == 200 and other.json() == []


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/documents/{id}"),
        ("get", "/documents/{id}/file"),
        ("post", "/documents/{id}/reingest"),
        ("delete", "/documents/{id}"),
    ],
)
def test_other_groups_document_is_indistinguishable_from_missing(world, method, path):
    """T2: 404 with the same body for 'exists in another group' and 'never existed'."""
    call = getattr(world.client, method)
    other = call(path.format(id=world.docs["finance"]), headers=world.as_("hr_editor"))
    missing = call(
        path.format(id="00000000-0000-0000-0000-000000000000"), headers=world.as_("hr_editor")
    )
    assert other.status_code == missing.status_code == 404
    assert other.json() == missing.json()
    with world.engine.connect() as conn:  # and nothing happened to it
        status = conn.execute(
            text("SELECT status FROM documents WHERE id = :id"), {"id": world.docs["finance"]}
        ).scalar()
    assert status == "ready"


def test_conversation_scope_follows_group_changes(world):
    """Removing a user from a group also closes their old conversations from that group: the
    stored answers may quote documents they can no longer see."""
    cid = _chat(world, "hr_viewer", "How many weeks of paid parental leave?")["conversation_id"]
    admin = world.as_("admin")
    r = world.client.patch(
        f"/admin/users/{world.user_ids['hr_viewer']}",
        json={"access_groups": ["finance"]},
        headers=admin,
    )
    assert r.status_code == 200
    viewer = world.as_("hr_viewer")  # same token: groups are read from the database
    assert world.client.get(f"/conversations/{cid}", headers=viewer).status_code == 404
    done = _chat(world, "hr_viewer", "How many weeks of paid parental leave?")
    assert all(c["document_id"] != str(world.docs["hr"]) for c in done["citations"])


def test_deleted_document_is_no_longer_retrievable(world):
    """T10 / FR-15: delete removes every chunk; the next answer cannot cite it."""
    q = "How many weeks of paid parental leave do employees receive?"
    assert _chat(world, "hr_viewer", q)["verdict"] == "answer"
    r = world.client.delete(f"/documents/{world.docs['hr']}", headers=world.as_("hr_editor"))
    assert r.status_code == 204
    with world.engine.connect() as conn:
        left = conn.execute(
            text("SELECT count(*) FROM chunks WHERE document_id = :id"), {"id": world.docs["hr"]}
        ).scalar()
    assert left == 0
    after = _chat(world, "hr_viewer", q)
    assert after["answer"] == REFUSAL and after["citations"] == []


def test_user_without_groups_cannot_search(world):
    r = world.client.post(
        "/chat", json={"question": "parental leave?"}, headers=world.as_("no_groups")
    )
    assert r.status_code == 403
    assert world.llm.calls == []


@pytest.mark.parametrize(("user", "question", "forbidden"), PROBES)
def test_control_probes_would_leak_without_the_filter(world, user, question, forbidden):
    """Control: with every group allowed, each probe does retrieve the forbidden document, so
    the tests above would fail if the access filter were dropped."""
    from rag.api.main import app
    from rag.api.routes.chat import get_answer_service

    service = app.dependency_overrides[get_answer_service]()
    events = service.stream(question, ["hr", "finance", "engineering"], persist=False)
    meta = next(e["data"] for e in events if e["event"] == "meta")
    assert {s["filename"] for s in meta["sources"]} & {f"{g}.docx" for g in forbidden}
