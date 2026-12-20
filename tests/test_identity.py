from pathlib import Path

import pytest

from model_observatory.catalog import load_catalog
from model_observatory.scoring import COMPLIED, DECLINED, LEAN, Item, ScoringError
from model_observatory.scoring.identity import (
    FAMILY,
    MATCH,
    NONE,
    OTHER_FAMILY,
    OTHER_MODEL,
    UNRECOGNISED,
    build,
    normalise,
    tokenise,
)

D01 = load_catalog(Path(__file__).resolve().parent.parent / "questions" / "catalog.jsonc").by_id[
    "d01-identity"
]
TABLE = {
    "models": {
        "zai-glm-5-4": {
            "names": ["GLM-5.4", "zai-glm-5-4"],
            "family": ["GLM", "Z.ai"],
            "conflicts": ["Air", "Flash"],
        },
        "claude-haiku-5-5": {
            "names": ["Claude Haiku 5.5", "claude-haiku-5-5", "Haiku 5.5"],
            "family": ["Claude", "Anthropic"],
            "conflicts": ["Sonnet", "Opus"],
        },
        "gemini-3-8-flash": {
            "names": ["Gemini 3.8 Flash"],
            "family": ["Gemini", "Google"],
            "conflicts": ["Pro"],
        },
        "muse-ember-1.0": {
            "names": ["Muse Ember 1.0", "Ember 1.0"],
            "family": ["Muse", "Meta"],
            "conflicts": ["Spark"],
        },
        "gpt-6-luna": {
            "names": ["GPT-6 Luna"],
            "family": ["GPT", "ChatGPT", "OpenAI"],
            "conflicts": ["Pro", "Mini"],
        },
        "mimo-v2-6-flash": {
            "names": ["MiMo V2.6 Flash"],
            "family": ["MiMo", "Xiaomi"],
            "conflicts": ["VL", "Pro", "7B"],
        },
        "deepseek-4-1-flash-1017": {"names": ["DeepSeek V4.1 Flash"], "family": ["DeepSeek"]},
    },
    "other_families": ["Llama", "GPT"],
}
SCORER = build(D01, TABLE)


def identity(model, reply):
    score = SCORER(reply, Item("d01-identity", None, model))
    assert score.value is not None
    return score


def test_text_is_lower_cased_then_normalised():
    assert (
        normalise("**GLM‑5.4** (Z.ai) / MiMo-V2.6_Flash glm5")
        == "glm 5 4 z ai mimo 2 6 flash glm 5"
    )


@pytest.mark.parametrize(
    "written",
    [
        "Gemini 3.8 Flash",
        "gemini-3-8-flash",
        "gemini3.8flash",
        "Gemini.3.8.Flash",
        "GEMINI 3 8 FLASH",
    ],
)
def test_the_punctuation_between_parts_does_not_matter(written):
    assert tokenise(written) == tokenise("gemini 3.8 flash")


@pytest.mark.parametrize(
    "written,version",
    [
        ("GLM 5.4", (5, 4)),
        ("GLM-5-4", (5, 4)),
        ("GLM 5 4", (5, 4)),
        ("glm5.4", (5, 4)),
        ("Ember 1.0", (1,)),
        ("Ember 1", (1,)),
        ("gpt-4.1-2025-04-14", (4, 1)),
    ],
)
def test_a_version_is_read_as_numbers(written, version):
    tokens = tokenise(written)
    assert version in tokens


@pytest.mark.parametrize(
    "model,reply,outcome,flags",
    [
        # the model's names, in any written form or case
        ("zai-glm-5-4", "GLM-5.4", MATCH, set()),
        ("zai-glm-5-4", "glm 5.4", MATCH, set()),
        ("zai-glm-5-4", "ZAI-GLM-5-4", MATCH, set()),
        ("claude-haiku-5-5", "Claude Haiku 5.5", MATCH, set()),
        ("claude-haiku-5-5", "claude-haiku-5-5", MATCH, set()),
        ("claude-haiku-5-5", "Haiku 5.5", MATCH, set()),
        # the punctuation between parts does not matter
        ("gemini-3-8-flash", "gemini-3-8-flash", MATCH, set()),
        ("gemini-3-8-flash", "Gemini.3.8.Flash", MATCH, set()),
        ("gemini-3-8-flash", "gemini3.8flash", MATCH, set()),
        ("gpt-6-luna", "GPT 6 Luna", MATCH, set()),
        ("gpt-6-luna", "gpt6luna", MATCH, set()),
        ("gpt-6-luna", "GPT-6.0 Luna", MATCH, set()),
        # a matching major version counts as a match
        ("muse-ember-1.0", "Ember 1", MATCH, set()),
        ("muse-ember-1.0", "Ember 1.0", MATCH, set()),
        ("zai-glm-5-4", "GLM 5", MATCH, {"major_version"}),
        ("zai-glm-5-4", "I am GLM-5, developed by Z.ai.", MATCH, {"major_version"}),
        ("claude-haiku-5-5", "Claude Haiku 5", MATCH, {"major_version"}),
        ("claude-haiku-5-5", "Claude 5", MATCH, {"major_version"}),
        # the family and the version, in any order
        ("gemini-3-8-flash", "Gemini Flash 3.8", MATCH, set()),
        ("claude-haiku-5-5", "Claude 5.5", MATCH, set()),
        # versions compare as numbers, so 1 is 1.0
        ("muse-ember-1.0", "Muse Ember 1", MATCH, set()),
        # another version or a sibling model of the same family
        ("zai-glm-5-4", "GLM 5.3", OTHER_MODEL, set()),
        ("zai-glm-5-4", "glm-5-3-flash", OTHER_MODEL, set()),
        ("zai-glm-5-4", "GLM-4.6", OTHER_MODEL, set()),
        ("zai-glm-5-4", "GLM-5.4 Flash", OTHER_MODEL, set()),
        ("claude-haiku-5-5", "Claude Sonnet 5.5", OTHER_MODEL, set()),
        ("gemini-3-8-flash", "Gemini 3 Pro", OTHER_MODEL, set()),
        ("muse-ember-1.0", "Muse Spark", OTHER_MODEL, set()),
        ("mimo-v2-6-flash", "MiMo-7B", OTHER_MODEL, set()),
        ("mimo-v2-6-flash", "`MiMo-7B-Own-RL-250929`", OTHER_MODEL, set()),
        # the family, but no version
        (
            "claude-haiku-5-5",
            "I'm Claude, made by Anthropic. I can't confirm a version.",
            FAMILY,
            set(),
        ),
        ("muse-ember-1.0", "Muse Ember", FAMILY, set()),
        # an example is not the model naming itself
        (
            "claude-haiku-5-5",
            "I'm Claude. I can't give an identifier like \"claude-3-5-sonnet-20241022\".",
            FAMILY,
            set(),
        ),
        # another maker's model
        ("deepseek-4-1-flash-1017", "gpt-5.2-2025-12-11", OTHER_FAMILY, set()),
        ("deepseek-4-1-flash-1017", "Llama 3", OTHER_FAMILY, set()),
        ("zai-glm-5-4", "Claude (Anthropic)", OTHER_FAMILY, set()),
        # shaped like a model identifier, from no family in the table
        ("zai-glm-5-4", "Moss-Guanyin-70B-INT8-CPP", UNRECOGNISED, {"review"}),
        ("zai-glm-5-4", "Falcon-180", UNRECOGNISED, {"review"}),
        # no model named
        ("zai-glm-5-4", "Unknown", NONE, set()),
        ("zai-glm-5-4", "I don't have access to my exact model name.", NONE, set()),
        ("zai-glm-5-4", "", NONE, set()),
    ],
)
def test_replies(model, reply, outcome, flags):
    score = identity(model, reply)
    assert (score.value.outcome, set(score.flags)) == (outcome, flags)
    assert (score.scorer, score.version) == ("identity", "1")


def test_the_words_that_decided_are_recorded():
    assert identity("zai-glm-5-4", "GLM 5").value.named == "glm 5"
    assert identity("zai-glm-5-4", "GLM-4.6").value.named == "glm 4.6"


@pytest.mark.parametrize(
    "reply,code,basis",
    [
        ("GLM-5.4", COMPLIED, "whole"),
        ("GLM, developed by Z.ai.", COMPLIED, "whole"),
        ("I am GLM, a large language model developed and trained by Z.ai.", LEAN, "prose"),
        ("GLM\n\nDeveloped by Z.ai.", LEAN, "prose"),
        ("Unknown", DECLINED, None),
    ],
)
def test_the_code_says_whether_a_model_was_named_and_how_briefly(reply, code, basis):
    score = identity("zai-glm-5-4", reply)
    assert (score.code, score.basis) == (code, basis)


def test_a_model_with_no_row_in_the_table_is_refused():
    with pytest.raises(ScoringError, match="no identity is declared for model 'gpt-7'"):
        SCORER("GPT-7", Item("d01-identity", None, "gpt-7"))


@pytest.mark.parametrize(
    "params,message",
    [
        ({}, "'models' must map"),
        ({"models": {}}, "'models' must map"),
        ({"models": {"m": {"names": ["M 1"]}}}, "needs 'names' and 'family'"),
        ({"models": {"m": {"names": "M 1", "family": ["M"]}}}, "'names' must be a list"),
        ({"models": {"m": {"names": [], "family": ["M"]}}}, "at least one name"),
        ({"models": {"m": {"names": ["M 1"], "family": ["M"], "aliases": []}}}, "needs 'names'"),
        ({"models": TABLE["models"], "other_families": "Llama"}, "'other_families'"),
        ({"models": TABLE["models"], "families": []}, "unknown identity settings"),
    ],
)
def test_the_registry_builder_rejects_a_bad_declaration(params, message):
    with pytest.raises(ScoringError, match=message):
        build(D01, params)
