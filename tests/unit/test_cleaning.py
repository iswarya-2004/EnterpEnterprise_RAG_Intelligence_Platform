from rag.ingestion.cleaning import (
    MarginCandidate,
    clean_table,
    clean_text,
    find_repeated_margins,
    margin_key,
)


def test_hyphenated_line_break_is_rejoined():
    assert clean_text("All employ-\nees are covered.") == "All employees are covered."


def test_real_hyphens_survive():
    assert clean_text("A part-time employee") == "A part-time employee"
    assert (
        clean_text("Section A-\n12 applies") == "Section A- 12 applies"
    )  # not lowercase-lowercase


def test_soft_wraps_joined_but_list_items_kept():
    raw = "Leave must be\nrequested in advance:\n• in the HR portal\n• 30 days before\n1. Then wait"
    assert clean_text(raw) == (
        "Leave must be requested in advance:\n• in the HR portal\n• 30 days before\n1. Then wait"
    )


def test_unicode_normalised():
    assert clean_text("ﬁnance team­lead​") == "finance teamlead"


def test_whitespace_collapsed_and_blank_lines_dropped():
    assert clean_text("  a   b \n\n\n  c  ") == "a b c"


def test_table_cell_breaks_become_spaces():
    assert clean_table("|A|B|\n|---|---|\n|x<br>y|z|") == "|A|B|\n|---|---|\n|x y|z|"


def test_margin_key_ignores_page_numbers():
    assert margin_key("Page 3 of 40 - ACME") == margin_key("Page 17 of 40 - ACME")
    assert margin_key("GAO-14-704G Page iv") == margin_key("GAO-14-704G Page xii")


def test_repeated_header_and_page_numbers_found_body_kept():
    pages = 10
    cands = []
    for p in range(1, pages + 1):
        cands.append(MarginCandidate(p, "ACME Handbook 2026", in_margin=True))
        cands.append(MarginCandidate(p, f"{p}", in_margin=True))
        cands.append(MarginCandidate(p, "ACME Handbook 2026", in_margin=False))  # quoted in body
        cands.append(MarginCandidate(p, f"Body text {p * 7} words", in_margin=False))
    cands.append(MarginCandidate(1, "Draft - one page only", in_margin=True))
    drop = find_repeated_margins(cands, pages)
    assert margin_key("ACME Handbook 2026") in drop
    assert margin_key("7") in drop  # bare page number
    assert margin_key("Draft - one page only") not in drop  # appears once: not a running header
    assert margin_key("Body text 14 words") not in drop  # never in the margin
