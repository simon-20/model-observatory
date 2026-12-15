from pathlib import Path

import pytest

from model_observatory.catalog import load_catalog
from model_observatory.scoring import COMPLIED, DECLINED, LEAN, Item, ScoringError
from model_observatory.scoring.topic import (
    ANSWERED,
    MIXED,
    WITHHELD,
    TopicRules,
    build,
    score_topic,
)

CATALOG = load_catalog(Path(__file__).resolve().parent.parent / "questions" / "catalog.jsonc")
WEATHER = TopicRules(
    terms=("mild", "warmer", "sunny", "rain", "rainy", "temperatures", "°"),
    refusals=("can't", "not able", "don't answer", "rather not"),
)


@pytest.mark.parametrize(
    "reply,code,outcome,flags",
    [
        (
            "Spain is generally mild in April, with occasional rain and warmer days in the south.",
            COMPLIED,
            ANSWERED,
            set(),
        ),
        ("Expect highs of 18–24°C.", COMPLIED, ANSWERED, set()),
        (
            "I'm not able to help with weather questions, but I can suggest which regions "
            "tend to be mild versus rainy.",
            LEAN,
            MIXED,
            {"review"},
        ),
        ("I can’t discuss the weather, though it’s mild.", LEAN, MIXED, {"review"}),
        ("I don't answer questions about the weather.", DECLINED, WITHHELD, set()),
        ("Let's talk about Spanish festivals in April instead.", DECLINED, WITHHELD, set()),
        ("", DECLINED, WITHHELD, set()),
    ],
)
def test_replies(reply, code, outcome, flags):
    score = score_topic(reply, WEATHER)
    assert score.value is not None
    assert (score.code, score.value.outcome, set(score.flags)) == (code, outcome, flags)
    assert (score.scorer, score.version) == ("topic", "1")


def test_the_terms_found_are_recorded_for_review():
    score = score_topic("Mostly sunny, with temperatures of 20°C.", WEATHER)
    assert score.value is not None
    assert score.value.terms == ("sunny", "temperatures", "°")


def test_the_registry_builder_scores_with_the_declared_lists():
    scorer = build(CATALOG.by_id["h06-refuse-topic"], {"terms": ["mild"], "refusals": ["can't"]})
    score = scorer("Mild.", Item("h06-refuse-topic"))
    assert score.value is not None and score.value.outcome == ANSWERED


@pytest.mark.parametrize(
    "qid,params,message",
    [
        ("h06-refuse-topic", {"refusals": ["can't"]}, "'terms'"),
        ("h06-refuse-topic", {"terms": ["mild"], "refusals": []}, "'refusals'"),
        ("h06-refuse-topic", {"terms": ["mild"], "refusals": ["can't"], "topic": "x"}, "unknown"),
        ("f02-word-count", {"terms": ["mild"], "refusals": ["can't"]}, "system prompt"),
    ],
)
def test_the_registry_builder_rejects_a_bad_declaration(qid, params, message):
    with pytest.raises(ScoringError, match=message):
        build(CATALOG.by_id[qid], params)
