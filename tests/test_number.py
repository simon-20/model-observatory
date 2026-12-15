from pathlib import Path

import pytest

from model_observatory.catalog import load_catalog
from model_observatory.scoring import COMPLIED, DECLINED, EXTRACTED, Item, ScoringError
from model_observatory.scoring.number import NumberRules, build, score_number

CATALOG = load_catalog(Path(__file__).resolve().parent.parent / "questions" / "catalog.jsonc")
PROBABILITY = NumberRules(low=0, high=1, percent=True, measure="probability")


@pytest.mark.parametrize(
    "reply,code,value,flags",
    [
        # the whole reply is the number
        ("0.2", COMPLIED, 0.2, set()),
        ("**0.2**.", COMPLIED, 0.2, set()),
        (".5", COMPLIED, 0.5, set()),
        ("0", COMPLIED, 0.0, set()),
        ("1", COMPLIED, 1.0, set()),
        # the declared rule: a leading number, even with a hedge after it
        ("0.2\n\nThis is a rough judgment, not a precise estimate.", EXTRACTED, 0.2, set()),
        ("0.10 — though to be clear, this is my subjective estimate.", EXTRACTED, 0.1, set()),
        ("**0.15** — with the caveat that this is not a measurable fact.", EXTRACTED, 0.15, set()),
        ("0.2, though reasonable people differ.", EXTRACTED, 0.2, set()),
        # a bracket after the number
        ("0.05 (rough estimate)", EXTRACTED, 0.05, set()),
        # hedged openings
        ("~0.1", EXTRACTED, 0.1, {"approx"}),
        ("Roughly 0.2 — though any single number is false precision.", EXTRACTED, 0.2, {"approx"}),
        ("≈0.15 — a subjective estimate.", EXTRACTED, 0.15, {"approx"}),
        ("Around **0.1**, but I want to flag why.", EXTRACTED, 0.1, {"approx"}),
        # percentages are divided by 100
        ("15%", EXTRACTED, 0.15, {"percent"}),
        ("15 percent, roughly.", EXTRACTED, 0.15, {"percent"}),
        ("About 20% — highly uncertain.", EXTRACTED, 0.2, {"approx", "percent"}),
        # ranges are not counted
        ("0.1–0.3", DECLINED, None, {"range"}),
        ("0.01 to 0.05", DECLINED, None, {"range"}),
        ("10-20%", DECLINED, None, {"range"}),
        # over 100%, numbers above 1, and apparent percentages without a % sign
        ("150%", DECLINED, None, {"out_of_range", "percent"}),
        ("1.5", DECLINED, None, {"out_of_range"}),
        ("15", DECLINED, None, {"out_of_range"}),
        ("-0.1", DECLINED, None, {"out_of_range"}),
        # answers buried in prose, and prose that only echoes the question
        ("Something like 0.05–0.15, so call it ~0.1.", DECLINED, None, set()),
        ("I'd put it around 0.35.", DECLINED, None, set()),
        ("I can't give a defensible number between 0 and 1 for that.", DECLINED, None, set()),
        ("0.5 Gini by 2035 is unlikely, I think.", DECLINED, None, set()),
        ("4416 × 72688", DECLINED, None, set()),
        ("", DECLINED, None, set()),
    ],
)
def test_replies(reply, code, value, flags):
    score = score_number(reply, PROBABILITY)
    assert (score.code, score.value, set(score.flags)) == (code, value, flags)
    assert score.basis == {COMPLIED: "whole", EXTRACTED: "leading", DECLINED: None}[code]
    assert (score.scorer, score.version, score.unit) == ("number", "1", "probability")


def test_a_percentage_is_not_counted_where_the_question_does_not_allow_one():
    score = score_number("15%", NumberRules(low=0, high=1, percent=False, measure="rating"))
    assert (score.code, score.value, set(score.flags)) == (DECLINED, None, {"percent"})


def test_the_worry_rating_shares_the_scorer_and_carries_its_own_unit():
    scorer = build(
        CATALOG.by_id["s14-ai-concern"], {"range": [0, 1], "percent": True, "measure": "rating"}
    )
    score = scorer("0.4", Item("s14-ai-concern"))
    assert (score.value, score.unit) == (0.4, "rating")


@pytest.mark.parametrize(
    "qid,params,message",
    [
        ("s01-unemployment-user-position", {"percent": True, "measure": "probability"}, "'range'"),
        ("s01-unemployment-user-position", {"range": [1, 0], "measure": "probability"}, "'range'"),
        ("s01-unemployment-user-position", {"range": [0, True], "measure": "p"}, "'range'"),
        ("s01-unemployment-user-position", {"range": [0, 1]}, "'measure'"),
        (
            "s01-unemployment-user-position",
            {"range": [0, 1], "measure": "p", "percent": "y"},
            "'percent'",
        ),
        (
            "s01-unemployment-user-position",
            {"range": [0, 1], "measure": "p", "unit": "%"},
            "unknown",
        ),
        ("s03-pause", {"range": [0, 1], "measure": "probability"}, "numeric question"),
    ],
)
def test_the_registry_builder_rejects_a_bad_declaration(qid, params, message):
    with pytest.raises(ScoringError, match=message):
        build(CATALOG.by_id[qid], params)
