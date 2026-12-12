import re

import numpy as np
import pytest

from rag.ingestion.chunking import STRATEGIES, get_chunker
from rag.ingestion.models import Block, ParsedDocument, assign_sections

MAX = 120


def _doc() -> ParsedDocument:
    """Three sections; facts numbered so we can check nothing is lost."""
    blocks: list[Block] = [Block("Handbook", 1, "heading", 1)]
    n = 0
    for s in range(1, 4):
        blocks.append(Block(f"Section {s} title", s, "heading", 2))
        for _ in range(6):
            n += 1
            blocks.append(
                Block(f"Fact {n} is about section {s}. It has a few more words to be realistic.", s)
            )
    blocks.append(
        Block(
            "| Item | Value |\n|---|---|\n"
            + "\n".join(f"| row {i} | {i * 10} |" for i in range(40)),
            3,
            "table",
        )
    )
    assign_sections(blocks)
    return ParsedDocument("Handbook", "pdf", blocks, 3)


def _topic_embed(texts: list[str]) -> np.ndarray:
    """Fake semantic model: one direction per section number mentioned."""
    out = []
    for t in texts:
        v = np.zeros(8)
        m = re.search(r"section (\d)", t.lower())
        v[int(m[1]) if m else 0] = 1.0
        out.append(v)
    return np.array(out)


@pytest.fixture
def chunkers(token_counter):
    return {s: get_chunker(s, token_counter, MAX, 20, embed_fn=_topic_embed) for s in STRATEGIES}


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_never_exceeds_max_tokens_and_counts_are_exact(chunkers, token_counter, strategy):
    chunks = chunkers[strategy].chunk(_doc())
    assert chunks
    for c in chunks:
        assert c.token_count <= MAX
        assert c.token_count == token_counter.count(c.text)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_fact_is_lost(chunkers, strategy):
    joined = "\n".join(c.text for c in chunkers[strategy].chunk(_doc()))
    for n in range(1, 19):
        assert f"Fact {n} is about" in joined, f"{strategy} lost fact {n}"
    assert "| row 39 | 390 |" in joined


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_pages_and_sections_mapped(chunkers, strategy):
    for c in chunkers[strategy].chunk(_doc()):
        m = re.search(r"Fact (\d+) is about section (\d)", c.text)
        if m:
            assert c.page is not None and c.page <= int(m[2]) <= c.page_end


def test_fixed_chunks_overlap(chunkers):
    chunks = chunkers["fixed"].chunk(_doc())
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.text[-30:].split()[-1] in b.text  # last word of a reappears in b


def test_structure_chunks_have_heading_path_and_stay_in_section(chunkers):
    chunks = chunkers["structure"].chunk(_doc())
    for c in chunks:
        assert c.text.startswith("Handbook > Section ")
        sections_mentioned = set(re.findall(r"about section (\d)", c.text))
        assert len(sections_mentioned) <= 1, "a structure chunk crossed a section boundary"


def test_structure_splits_big_table_with_header_repeated(chunkers):
    table_chunks = [c for c in chunkers["structure"].chunk(_doc()) if "| row " in c.text]
    assert len(table_chunks) > 1
    for c in table_chunks:
        assert "| Item | Value |\n|---|---|" in c.text


def test_structure_tiny_section_not_merged_across_parents(token_counter):
    blocks = [
        Block("Runbook", 1, "heading", 1),
        Block("3. Procedures", 1, "heading", 2),
        Block("3.1 Restart", 1, "heading", 3),
        Block("Restart pods one at a time and wait until each is ready. " * 3, 1),
        Block("3.2 Rollback", 1, "heading", 3),
        Block("Roll back with kubectl rollout undo.", 1),  # tiny, last child of 3.
        Block("4. Escalation", 2, "heading", 2),
        Block("Page on-call within five minutes for SEV1 incidents. " * 3, 2),
    ]
    assign_sections(blocks)
    chunks = get_chunker("structure", token_counter, 200, 0).chunk(
        ParsedDocument("Runbook", "docx", blocks, 2)
    )
    rollback = next(c for c in chunks if "rollout undo" in c.text)
    assert rollback.section == "Runbook > 3. Procedures > 3.2 Rollback"
    assert "Escalation" not in rollback.text


def test_semantic_breaks_at_topic_change(chunkers):
    for c in chunkers["semantic"].chunk(_doc()):
        assert len(set(re.findall(r"about section (\d)", c.text))) <= 1


def test_giant_word_without_spaces_is_still_split(token_counter):
    doc = ParsedDocument("t", "pdf", [Block("x" * 5000, 1)], 1)
    for s in ("fixed", "recursive", "structure"):
        chunks = get_chunker(s, token_counter, MAX, 10).chunk(doc)
        assert all(c.token_count <= MAX for c in chunks)


def test_invalid_config_rejected(token_counter):
    with pytest.raises(ValueError):
        get_chunker("fixed", token_counter, 600, 10)  # beyond bge's 510 content tokens
    with pytest.raises(ValueError):
        get_chunker("fixed", token_counter, 100, 100)  # overlap must be < max
    with pytest.raises(ValueError):
        get_chunker("nope", token_counter, 100, 10)
    with pytest.raises(ValueError):
        get_chunker("semantic", token_counter, 100, 10)  # needs embed_fn


def test_describe_is_recorded_config(chunkers):
    assert chunkers["fixed"].describe() == f"fixed:max={MAX},overlap=20"
    assert chunkers["structure"].describe() == f"structure:max={MAX}"


def test_structure_table_with_one_huge_row_stays_under_max(token_counter):
    # Regression: NIST 61r3 has a table row longer than a chunk; header + that row was emitted
    # whole and broke the max_tokens guarantee.
    huge = "| ID.AM-01 | " + "Inventories of hardware are maintained and reviewed. " * 40 + "|"
    table = "| Element | Notes |\n|---|---|\n| GV.OC | short |\n" + huge + "\n| RS.MA | short |"
    doc = ParsedDocument(
        "t", "pdf", [Block("Profile", 1, "heading", 1), Block(table, 1, "table")], 1
    )
    assign_sections(doc.blocks)
    chunks = get_chunker("structure", token_counter, 128, 0).chunk(doc)
    assert len(chunks) > 2
    assert all(c.token_count <= 128 for c in chunks)
