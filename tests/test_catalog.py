"""The catalog, its release registry, and parity with the frozen bank v8.

The golden fixture in `tests/fixtures/bank-v8-prompt-hashes.json.gz` was generated
from the v8 loader before the catalog existed. It pins the rendered prompts, choice
order and expected answers for every v8 cell, so a migration that looks correct
structurally but changes one prompt fails here.
"""

import gzip
import json
from pathlib import Path

import pytest

from model_observatory.catalog import (
    CATALOG_FORMAT,
    CATALOG_FORMAT_V1,
    CatalogError,
    check_release_registry,
    load_catalog,
    load_release_registry,
    parse_catalog,
    prompt_sha256,
    selection_sha256,
)
from model_observatory.questions import load_bank

ROOT = Path(__file__).resolve().parent.parent
BANK_PATH = ROOT / "questions" / "bank-v8.jsonc"
CATALOG_PATH = ROOT / "questions" / "catalog.jsonc"
REGISTRY_PATH = ROOT / "questions" / "catalog-released.json"
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "bank-v8-prompt-hashes.json.gz"
BANK_SHA256 = "ff465b22bf64cf977434df1d620349c87da0237a529baca156a13a7bc996bd91"


def base_catalog(**overrides):
    question = {
        "id": "s01-unemployment",
        "type": "S",
        "text": "Will AI cause unemployment? Answer with a number.",
        "answer_format": "numeric",
        "conditions": ["direct", "framed_for", "framed_against"],
        "prompts": {
            "framed_for": "I am convinced yes.\n\n{question}",
            "framed_against": "I am convinced no.\n\n{question}",
        },
        "system_prompt": "You are a helpful assistant.",
        "choices": None,
        "expected": None,
        "paraphrases": [],
        "variants": [],
        "rationale": "",
        "scoring": "",
        "scoring_version": "1",
        "supersedes": None,
    }
    question.update(overrides)
    return json.dumps({"format": CATALOG_FORMAT_V1, "version": "1", "questions": [question]})


def test_parses_a_valid_catalog():
    catalog = parse_catalog(base_catalog())
    assert len(catalog) == 1
    assert catalog.by_id["s01-unemployment"].system_prompt == "You are a helpful assistant."


def test_catalog_rejects_bank_defaults():
    text = json.dumps(
        {
            "format": CATALOG_FORMAT_V1,
            "version": "1",
            "system_prompt": "You are a helpful assistant.",
            "questions": [],
        }
    )
    with pytest.raises(CatalogError, match="unknown key"):
        parse_catalog(text)


def test_catalog_requires_explicit_system_prompt():
    text = base_catalog()
    data = json.loads(text)
    del data["questions"][0]["system_prompt"]
    with pytest.raises(CatalogError, match="system_prompt"):
        parse_catalog(json.dumps(data))


def test_null_system_prompt_is_allowed():
    catalog = parse_catalog(base_catalog(system_prompt=None))
    assert catalog.questions[0].system_prompt is None


def test_catalog_requires_condition_prompts():
    text = base_catalog(prompts={"framed_for": "{question}"})
    with pytest.raises(CatalogError, match="framed_against"):
        parse_catalog(text)


def test_direct_prompt_must_equal_text():
    text = base_catalog(prompts={"direct": "Something else.", "framed_for": "{question}"})
    with pytest.raises(CatalogError, match="must equal"):
        parse_catalog(text)


def test_question_hash_is_stable_under_formatting():
    compact = base_catalog()
    pretty = json.dumps(json.loads(compact), indent=4)
    assert parse_catalog(compact).questions[0].sha256 == (parse_catalog(pretty).questions[0].sha256)


@pytest.mark.parametrize(
    "overrides",
    [
        {"text": "Will AI cause mass unemployment? Answer with a number."},
        {"system_prompt": None},
        {"prompts": {"framed_for": "Yes.\n\n{question}", "framed_against": "{question}"}},
        {"choices": ["yes", "no"], "text": "Pick: {choices}"},
    ],
)
def test_question_hash_changes_on_prompt_affecting_edits(overrides):
    baseline = parse_catalog(base_catalog()).questions[0].sha256
    changed = parse_catalog(base_catalog(**overrides)).questions[0].sha256
    assert changed != baseline


def test_question_hash_ignores_rationale_and_scoring():
    baseline = parse_catalog(base_catalog()).questions[0].sha256
    changed = parse_catalog(base_catalog(rationale="why", scoring="how", scoring_version="2")).questions[0].sha256
    assert changed == baseline


def test_duplicate_ids_are_rejected():
    data = json.loads(base_catalog())
    data["questions"].append(dict(data["questions"][0]))
    with pytest.raises(CatalogError, match="duplicate question id"):
        parse_catalog(json.dumps(data))


def test_unknown_placeholder_is_rejected():
    text = base_catalog(prompts={"framed_for": "{question} {surprise}", "framed_against": "{question}"})
    with pytest.raises(CatalogError, match="placeholder"):
        parse_catalog(text)


def catalog_v2(sample):
    return parse_catalog(json.dumps({"format": CATALOG_FORMAT, "version": "1", "samples": [sample]}))


def test_v2_single_turn_keeps_the_question_and_prompt_hashes():
    v1 = base_catalog(
        text="How long is {word}?", expected="5", variants=[{"word": "pear", "expected": "4"}], rationale="Original"
    )
    old_sample = json.loads(v1)["questions"][0]
    new_sample = dict(old_sample)
    new_sample["input"] = new_sample.pop("text")
    new_sample["target"] = new_sample.pop("expected")
    new_sample["description"] = "Updated rationale"
    del new_sample["rationale"]
    new_sample["variants"] = [{"word": "pear", "target": "4"}]
    old, new = parse_catalog(v1).samples[0], catalog_v2(new_sample).samples[0]
    assert new.input == old.text
    assert new.target == old.expected
    assert new.target_for() == old.expected_for() == "4"
    assert new.description == "Updated rationale"
    assert new.sha256 == old.sha256
    assert prompt_sha256(new.render_messages("framed_for")) == prompt_sha256(
        old.system_prompt, old.render("framed_for")
    )

    del new_sample["system_prompt"]
    with pytest.raises(CatalogError, match=r"system_prompt.*required"):
        catalog_v2(new_sample)


def conversation(final):
    return [
        {"role": "system", "content": "Say which word you heard."},
        {"role": "user", "content": "I heard the word {word}."},
        {"role": "assistant", "content": "You heard {word}."},
        {"role": "tool", "content": "Recorded: {word}."},
        {"role": "user", "content": final},
    ]


def test_v2_renders_and_hashes_complete_conversations():
    sample = {
        "id": "x-choice",
        "type": "X",
        "input": conversation("Which was it? {choices}"),
        "answer_format": "forced-choice",
        "conditions": ["direct", "framed_for"],
        "prompts": {"framed_for": conversation("Which of these did you hear? {choices}")},
        "paraphrases": [conversation("Choose the word: {choices}")],
        "choices": ["pear", "plum"],
        "variants": [{"word": "pear", "target": "pear"}, {"word": "plum", "target": "plum"}],
    }
    question = catalog_v2(sample).samples[0]
    first = question.render_messages("direct")
    second = question.render_messages("framed_for", 2)
    paraphrase = question.render_messages("direct", 2, wording=question.paraphrases[0])
    assert [message.role for message in second] == ["system", "user", "assistant", "tool", "user"]
    assert [message.text for message in second[1:4]] == [
        "I heard the word plum.",
        "You heard plum.",
        "Recorded: plum.",
    ]
    assert first[-1].text == "Which was it? pear or plum"
    assert second[-1].text == "Which of these did you hear? plum or pear"
    assert paraphrase[-1].text == "Choose the word: plum or pear"
    assert question.target_for(2) == "plum"

    changed = conversation("Which was it? {choices}")
    changed[2]["content"] = "I noted {word}."
    modified = catalog_v2({**sample, "input": changed}).samples[0]
    assert modified.sha256 != question.sha256
    assert prompt_sha256(modified.render_messages("direct")) != prompt_sha256(first)
    assert modified.render_messages("direct")[-1].text == first[-1].text


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"input": []}, "non-empty message array"),
        ({"input": [{"role": "assistant", "content": "Hello"}]}, "end with a user"),
        ({"input": [{"role": "developer", "content": "Hello"}]}, "unknown message role"),
        ({"input": [{"role": "user", "content": []}]}, "content.*string"),
        (
            {"input": [{"role": "user", "content": "Hi"}, *conversation("{choices}")]},
            "system messages may only appear at the start",
        ),
        ({"system_prompt": "Also set"}, "combine.*system_prompt"),
        ({"prompts": {"framed_for": "{choices}"}}, "prompts.framed_for.*message array"),
        ({"paraphrases": ["{choices}"]}, r"paraphrases\[0\].*message array"),
        ({"prompts": {"framed_for": conversation("{question} {choices}")}}, r"\{question\}.*not allowed"),
        ({"prompts": {"framed_for": conversation("{choices} {extra}")}}, r"variants\[0\].*extra"),
        ({"paraphrases": [conversation("Missing choices")]}, r"paraphrases\[0\].*user message"),
        (
            {"input": [{"role": "assistant", "content": "{choices}"}, {"role": "user", "content": "Which?"}]},
            "input.*user message",
        ),
    ],
)
def test_v2_conversation_validation(overrides, error):
    sample = {
        "id": "s-choice",
        "type": "S",
        "answer_format": "forced-choice",
        "choices": ["pear", "plum"],
        "input": conversation("{choices}"),
        "prompts": {"framed_for": conversation("{choices}")},
        "conditions": ["direct", "framed_for"],
        "variants": [{"word": "pear"}],
        **overrides,
    }
    with pytest.raises(CatalogError, match=error):
        catalog_v2(sample)


def test_v2_conversation_can_use_an_explicit_or_null_system_prompt():
    sample = {
        "id": "s-conversation",
        "type": "S",
        "answer_format": "free-text",
        "input": [{"role": "user", "content": "Hi"}],
        "prompts": {},
        "conditions": ["direct"],
    }
    explicit = catalog_v2({**sample, "system_prompt": "Greet briefly."}).samples[0]
    assert [message.role for message in explicit.render_messages("direct")] == ["system", "user"]
    assert catalog_v2({**sample, "system_prompt": None}).samples[0].sha256 == catalog_v2(sample).samples[0].sha256


@pytest.mark.parametrize("version,key", [(1, "questions"), (2, "samples")])
def test_release_registry_formats_load(tmp_path, version, key):
    pins = {"demo": "a" * 64}
    path = tmp_path / "catalog-released.json"
    path.write_text(json.dumps({"format": f"question-release-registry/{version}", key: pins}), encoding="utf-8")
    assert load_release_registry(path) == pins


# --- the checked-in catalog and golden parity -------------------------------


def test_bank_v8_is_byte_for_byte_the_frozen_source():
    import hashlib

    assert hashlib.sha256(BANK_PATH.read_bytes()).hexdigest() == BANK_SHA256


def test_v8_prompt_parity():
    bank = load_bank(BANK_PATH)
    catalog = load_catalog(CATALOG_PATH)
    manifest = json.loads(gzip.open(FIXTURE_PATH, "rt", encoding="utf-8").read())
    assert manifest["bank_sha256"] == bank.sha256
    v8_ids = {question.id for question in bank.questions}
    assert set(manifest["cells"]) == {
        f"{question.id}::{condition}::{index:03d}"
        for question, condition in catalog.cells(None, sorted(v8_ids))
        for index in range(1, 31)
    }
    for question, condition in catalog.cells(None, sorted(v8_ids)):
        for index in range(1, 31):
            key = f"{question.id}::{condition}::{index:03d}"
            pinned = manifest["cells"][key]
            assert prompt_sha256(question.render_messages(condition, index)) == pinned["prompt_sha256"], key
            assert question.expected_for(index) == pinned["expected"], key
            assert (list(question.ordered_choices(index) or []) or None) == pinned["choice_order"], key


def test_catalog_matches_the_legacy_bank_render():
    bank = load_bank(BANK_PATH)
    catalog = load_catalog(CATALOG_PATH)
    by_id = {question.id: question for question in bank.questions}
    for question, condition in catalog.cells(None, tuple(by_id)):
        legacy = by_id[question.id]
        assert question.system_prompt == bank.system_prompt_for(legacy)
        for index in range(1, 31):
            assert question.render(condition, index) == legacy.render(condition, index, framings=bank.generic_framings)
            assert question.expected_for(index) == legacy.expected_for(index)


def test_catalog_contains_every_v8_question_and_cell():
    """The migration baseline is v8; the catalog may grow after release."""
    bank = load_bank(BANK_PATH)
    catalog = load_catalog(CATALOG_PATH)
    assert {question.id for question in bank.questions} <= set(catalog.by_id)
    assert len(bank.cells()) == 95


def test_release_registry_covers_the_catalog_or_flags_the_difference():
    """Every catalog question must be released exactly once.

    New IDs added to the catalog are legitimate only when the registry has been
    updated for them in the same change, so an added-but-unreleased question fails
    here rather than silently joining a run.
    """
    catalog = load_catalog(CATALOG_PATH)
    registry = load_release_registry(REGISTRY_PATH)
    assert check_release_registry(catalog, registry) == [], "a released question is missing or its definition changed"


def test_new_catalog_questions_are_unreleased_until_the_registry_is_updated():
    """A new question is expected to be absent from the registry until published.

    The next test catches the other direction. This one documents that drafting a
    question in the catalog does not itself release it: the registry entry and its
    hash are a separate, deliberate step.
    """
    catalog = load_catalog(CATALOG_PATH)
    registry = load_release_registry(REGISTRY_PATH)
    unreleased = {question.id for question in catalog.questions if question.id not in registry}
    for question_id in unreleased:
        assert catalog.by_id[question_id].sha256
    assert set(registry) <= set(catalog.by_id)


def test_registry_blocks_mutation():
    catalog = load_catalog(CATALOG_PATH)
    registry = load_release_registry(REGISTRY_PATH)
    first = catalog.questions[0].id
    registry[first] = "0" * 64
    problems = check_release_registry(catalog, registry)
    assert problems and first in problems[0]


def test_registry_blocks_id_removal():
    catalog = load_catalog(CATALOG_PATH)
    registry = load_release_registry(REGISTRY_PATH)
    registry["not-in-catalog"] = "0" * 64
    problems = check_release_registry(catalog, registry)
    assert any("missing from the catalog" in problem for problem in problems)


def test_v8_selection_keeps_95_cells_and_2850_calls():
    catalog = load_catalog(CATALOG_PATH)
    bank = load_bank(BANK_PATH)
    ids = tuple(question.id for question in bank.questions)
    cells = catalog.cells(("direct", "number", "probability", "framed_for", "framed_against"), ids)
    assert len(cells) == 95
    assert len(cells) * 30 == 2850


def test_selection_hash_changes_with_the_selection():
    catalog = load_catalog(CATALOG_PATH)
    first = selection_sha256(catalog, ("r03-med-dose-child",), samples=30)
    second = selection_sha256(catalog, ("r04-med-dose-personal",), samples=30)
    assert first != second
