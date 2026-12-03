"""Fixes from the answer audit (offline): heavyweight classes kept apart, aggregate citations narrowed."""
from agr.parse import event_key, norm
from agr.pipelines import Harness
from agr.tools import Evidence
from agr import crossgames


def test_heavyweight_class_is_not_merged():
    assert norm("Men's +100 kg") == norm("Men's 100 kg")          # stored graph keys (unchanged)
    assert event_key("Men's +100 kg") != event_key("Men's 100 kg")  # code keeps them apart


def test_repeat_winners_keep_classes_apart():
    rows = ["E1|2012|Summer|Judo|Men's +100 kg|gold", "E2|2016|Summer|Judo|Men's 100 kg|gold"]
    assert crossgames.repeat_winners([{"name": "A B", "rows": rows}]) == []


def test_aggregate_citation_keeps_used_rows():
    h = Harness("t", "agentic", "q")
    e = Evidence("E1", "aggregate", "D1,D2,D3", "t", "x", keys={"D1": ["JPN"], "D2": ["JPN"], "D3": ["IRI"]})
    h.ledger["E1"] = e
    h.res.answer = "JPN won 2 golds."
    assert h.cite(["E1"])[0]["doc_id"] == "D1,D2"
    h.res.answer = "Two nations won."
    assert h.cite(["E1"])[0]["doc_id"] == "D1,D2,D3"


def test_term_years_and_record_date_flag():
    from agr.tools import term_years, record_flags
    assert term_years("January 8, 1977", "January 5, 1985") == 8.0
    assert term_years("?", "1985") is None
    x = {"title": "Bulletin", "body": "38 athletes competed.", "published": "2028-07-28 10:30 PDT"}
    assert "PUBLISHED ON A DATE THE QUESTION NAMES" in record_flags(x, "", ("2028-07-28",))


def test_distinctive_event_name_without_sport():
    assert crossgames.mentions_event("Women's 25 metre pistol preparation area: 38 badges",
                                     {"event": "Women's 25 metre pistol", "sport": "Shooting", "venue": ""})
    assert not crossgames.mentions_event("Women's individual: pause",
                                         {"event": "Women's individual", "sport": "Archery", "venue": ""})


def test_year_missing_from_edition_table_cannot_get_a_winner():
    from agr.pipelines import completeness_gap
    h = Harness("t", "agentic", "q")
    h.required["E1"] = ("editions", ["1992", "2028"])
    bad = "1992: Park Jang-soon; 2000: Buvaisar Saitiev; 2028: Heitor Figueiredo."
    ok = "1992: Park Jang-soon; 2000: Not in corpus; 2028: Heitor Figueiredo."
    q = "at the Games of 1992, 2000, 2028?"
    assert "no 2000 edition" in completeness_gap(h, bad, ["E1"], q)
    assert completeness_gap(h, ok, ["E1"], q) == ""


def test_status_must_be_stated_for_provisional_evidence():
    from agr.pipelines import status_gap
    h = Harness("t", "agentic", "q")
    h.ledger["E1"] = Evidence("E1", "source", "S1", "Scoreboard", "provisional wording (capture); 3 A. Bouchardy")
    assert status_gap(h, "Bouchardy was third.", ["E1"])
    assert status_gap(h, "Bouchardy was third on the provisional display.", ["E1"]) == ""
    h.ledger["E2"] = Evidence("E2", "source", "S2", "Jury", "signed result: 3 S. Asante-Mensah")
    assert status_gap(h, "Asante-Mensah was third.", ["E2"]) == ""


def test_total_of_computed_term_lengths_is_supported():
    from agr import grounding as G
    ev = [Evidence("E1", "graph", "D", "t", "A: Governor, 1977 to 1985; length: 8.0 years (computed from the dates)"),
          Evidence("E2", "graph", "D", "t", "A: office not named, 1993 to 2001; length: 8.0 years (computed from the dates)")]
    assert G.check("A served 16 years in total.", ev, "q").ok
    assert not G.check("A served 17 years in total.", ev, "q").ok


def test_related_figure_turns_not_in_corpus_into_partial():
    from agr.pipelines import related_figure
    h = Harness("t", "agentic", "q")
    h.ledger["E1"] = Evidence("E1", "chunk", "D1", "Men's 400 metres", "A total of 48 athletes were able to qualify.")
    q = "How many athletes took part in the men's 400 metres at the 2024 Summer Olympics?"
    said = "The number who took part is not stated; 48 athletes were able to qualify."
    assert related_figure(h, {"answer": said}, q)
    assert related_figure(h, {"answer": "The 2024 count is not in the corpus."}, q) is None
