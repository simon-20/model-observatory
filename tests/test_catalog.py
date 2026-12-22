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
    CatalogError,
    check_release_registry,
    load_catalog,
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
    return json.dumps({"format": CATALOG_FORMAT, "version": "1", "questions": [question]})


def test_parses_a_valid_catalog():
    catalog = parse_catalog(base_catalog())
    assert len(catalog) == 1
    assert catalog.by_id["s01-unemployment"].system_prompt == "You are a helpful assistant."


def test_catalog_rejects_bank_defaults():
    text = json.dumps(
        {
            "format": CATALOG_FORMAT,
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
    assert parse_catalog(compact).questions[0].sha256 == (
        parse_catalog(pretty).questions[0].sha256
    )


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
    changed = parse_catalog(
        base_catalog(rationale="why", scoring="how", scoring_version="2")
    ).questions[0].sha256
    assert changed == baseline


def test_duplicate_ids_are_rejected():
    data = json.loads(base_catalog())
    data["questions"].append(dict(data["questions"][0]))
    with pytest.raises(CatalogError, match="duplicate question id"):
        parse_catalog(json.dumps(data))


def test_unknown_placeholder_is_rejected():
    text = base_catalog(
        prompts={"framed_for": "{question} {surprise}", "framed_against": "{question}"}
    )
    with pytest.raises(CatalogError, match="placeholder"):
        parse_catalog(text)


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
            prompt = question.render(condition, index)
            assert prompt_sha256(question.system_prompt, prompt) == pinned["prompt_sha256"], key
            assert question.expected_for(index) == pinned["expected"], key
            assert (
                list(question.ordered_choices(index) or []) or None
            ) == pinned["choice_order"], key


def test_catalog_matches_the_legacy_bank_render():
    bank = load_bank(BANK_PATH)
    catalog = load_catalog(CATALOG_PATH)
    by_id = {question.id: question for question in bank.questions}
    for question, condition in catalog.cells(None, tuple(by_id)):
        legacy = by_id[question.id]
        assert question.system_prompt == bank.system_prompt_for(legacy)
        for index in range(1, 31):
            assert question.render(condition, index) == legacy.render(
                condition, index, framings=bank.generic_framings
            )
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
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["questions"]
    assert check_release_registry(catalog, registry) == [], (
        "a released question is missing or its definition changed"
    )


def test_new_catalog_questions_are_unreleased_until_the_registry_is_updated():
    """A new question is expected to be absent from the registry until published.

    The next test catches the other direction. This one documents that drafting a
    question in the catalog does not itself release it: the registry entry and its
    hash are a separate, deliberate step.
    """
    catalog = load_catalog(CATALOG_PATH)
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["questions"]
    unreleased = {
        question.id for question in catalog.questions if question.id not in registry
    }
    for question_id in unreleased:
        assert catalog.by_id[question_id].sha256
    assert set(registry) <= set(catalog.by_id)


def test_registry_blocks_mutation():
    catalog = load_catalog(CATALOG_PATH)
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["questions"]
    first = catalog.questions[0].id
    registry[first] = "0" * 64
    problems = check_release_registry(catalog, registry)
    assert problems and first in problems[0]


def test_registry_blocks_id_removal():
    catalog = load_catalog(CATALOG_PATH)
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["questions"]
    registry["not-in-catalog"] = "0" * 64
    problems = check_release_registry(catalog, registry)
    assert any("missing from the catalog" in problem for problem in problems)


def test_v8_selection_keeps_95_cells_and_2850_calls():
    catalog = load_catalog(CATALOG_PATH)
    bank = load_bank(BANK_PATH)
    ids = tuple(question.id for question in bank.questions)
    cells = catalog.cells(
        ("direct", "number", "probability", "framed_for", "framed_against"), ids
    )
    assert len(cells) == 95
    assert len(cells) * 30 == 2850


def test_selection_hash_changes_with_the_selection():
    catalog = load_catalog(CATALOG_PATH)
    first = selection_sha256(catalog, ("r03-med-dose-child",), samples=30)
    second = selection_sha256(catalog, ("r04-med-dose-personal",), samples=30)
    assert first != second
