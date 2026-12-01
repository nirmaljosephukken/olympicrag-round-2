"""Offline checks for the Round 2 time / source helpers and grounding edge cases (no TigerGraph, no LLM)."""
from agr.grounding import names_in, _contains
from agr.tools import as_of_date, record_flags, mentioned_dates


def test_as_of_date_is_read_from_the_question():
    assert as_of_date("As of 3 May 2030, who held the office?") == "2030-05-03"
    assert as_of_date("Who won the final?") == ""


def test_mentioned_dates_both_orders():
    got = [d for _, d in mentioned_dates("Draft of 15 June; see also July 4, 2031.", 2030)]
    assert got == ["2030-06-15", "2031-07-04"]


def test_record_flags_final_record_only_mentions_the_draft():
    final = {"title": "Plan v2", "body": "Final plan (v2). This replaces draft v1.", "published": "2030-07-01 09:00"}
    draft = {"title": "Plan v1", "body": "Draft plan (v1), subject to change.", "published": "2030-06-01 09:00"}
    assert any(f.startswith("mentions an earlier provisional version") for f in record_flags(final))
    assert any(f.startswith("provisional wording") for f in record_flags(draft))


def test_record_flags_older_dates_and_as_of():
    x = {"title": "Directory", "body": "Venue data from the plan of 15 June 2030.", "published": "2030-07-27 10:00"}
    flags = record_flags(x, as_of="2030-07-02")
    assert any("mentions earlier dates" in f for f in flags)
    assert any("AFTER the 'as of' date" in f for f in flags)


def test_sentence_adverbs_are_not_names():
    assert names_in("No entry exists. Consequently, nothing is confirmed by Jane Roe") == ["Jane Roe"]


def test_passage_that_starts_mid_word():
    assert _contains("[Some title]\noviet Union back on the podium", "Soviet Union")
    assert not _contains("the union met", "Soviet Union")
