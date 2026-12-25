#!/usr/bin/env python3
"""Generate `questions/catalog.jsonc` and `questions/catalog-released.json` from bank v8.

This is a one-off migration, not a recurring tool. It resolves the old bank
defaults into explicit question content, then verifies that the catalog renders
byte-for-byte identically to the frozen bank across every condition and sample
cycle. The bank is never edited.

Usage:
  uv run python scripts/migrate_bank_v8_to_catalog.py [--check]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model_observatory.catalog import (  # noqa: E402
    CATALOG_FORMAT,
    RELEASE_FORMAT,
    QuestionDefinition,
    check_release_registry,
    load_catalog,
    load_release_registry,
    released_registry_path,
)
from model_observatory.compat import write_legacy_map  # noqa: E402
from model_observatory.conditions import get_condition  # noqa: E402
from model_observatory.questions import load_bank  # noqa: E402

BANK_PATH = ROOT / "questions" / "bank-v8.jsonc"
CATALOG_PATH = ROOT / "questions" / "catalog.jsonc"
REGISTRY_PATH = released_registry_path(CATALOG_PATH)
COMPAT_PATH = ROOT / "src" / "model_observatory" / "data" / "legacy-v8-map.json"
#: The bank is the archival source of the migration, so its bytes are pinned.
BANK_SHA256 = "ff465b22bf64cf977434df1d620349c87da0237a529baca156a13a7bc996bd91"
SAMPLE_CYCLES = 30


def materialize(bank) -> list[QuestionDefinition]:
    """Resolve bank-level defaults into self-contained question definitions."""
    from model_observatory.catalog import question_sha256

    resolved: list[QuestionDefinition] = []
    for question in bank.questions:
        system_prompt = question.system_prompt_for(bank.system_prompt)
        # Every non-direct condition gets a complete prompt. A bank condition_text
        # override is already complete; otherwise the condition's built-in template
        # or the bank's generic framing is materialized with `{question}` in place.
        prompts: dict[str, str] = {}
        for condition in question.conditions:
            if condition == "direct":
                continue
            if condition in question.condition_text:
                prompts[condition] = question.condition_text[condition]
                continue
            template = get_condition(condition).template or bank.generic_framings[condition]
            prompts[condition] = template

        definition = QuestionDefinition(
            id=question.id,
            type=question.type,
            input=question.text,
            answer_format=question.answer_format,
            conditions=question.conditions,
            prompts=prompts,
            system_prompt=system_prompt,
            choices=question.choices,
            target=question.expected,
            paraphrases=question.paraphrases,
            variants=tuple(
                {"target" if key == "expected" else key: value for key, value in variant.items()}
                for variant in question.variants
            ),
            description=question.rationale,
            scoring=question.scoring,
            scoring_version="1",
            supersedes=None,
        )
        resolved.append(dataclasses.replace(definition, sha256=question_sha256(definition)))
    return resolved


def as_catalog_json(questions: list[QuestionDefinition]) -> str:
    payload = {
        "format": CATALOG_FORMAT,
        "version": "1",
        "created": "2026-12-04",
        "notes": (
            "Every question released into the catalog. Generated from bank-v8 by "
            "scripts/migrate_bank_v8_to_catalog.py; prompts are explicit and there are "
            "no bank-level defaults."
        ),
        "samples": [
            {
                "id": question.id,
                "type": question.type,
                "input": question.input,
                "answer_format": question.answer_format,
                "conditions": list(question.conditions),
                "prompts": dict(question.prompts),
                "system_prompt": question.system_prompt,
                "choices": list(question.choices) if question.choices is not None else None,
                "target": question.target,
                "paraphrases": list(question.paraphrases),
                "variants": [dict(variant) for variant in question.variants],
                "description": question.description,
                "scoring": question.scoring,
                "scoring_version": question.scoring_version,
                "supersedes": question.supersedes,
            }
            for question in questions
        ],
    }
    # Indented for review; rendered values are hashed, not this text.
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def as_registry_json(questions: list[QuestionDefinition]) -> str:
    payload = {
        "format": RELEASE_FORMAT,
        "samples": {question.id: question.sha256 for question in questions},
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def parity_problems(bank, catalog) -> list[str]:
    """Compare every catalog cell against the legacy bank's render."""
    problems: list[str] = []
    legacy_by_id = {question.id: question for question in bank.questions}
    for question, condition in catalog.cells():
        legacy = legacy_by_id[question.id]
        legacy_system = bank.system_prompt_for(legacy)
        if question.system_prompt != legacy_system:
            problems.append(f"{question.id}: system prompt {question.system_prompt!r} != {legacy_system!r}")
        for index in range(1, SAMPLE_CYCLES + 1):
            expected = legacy.render(condition, index, framings=bank.generic_framings)
            actual = question.render(condition, index)
            if expected != actual:
                problems.append(f"{question.id}::{condition}::{index:03d}: rendered prompt differs")
                break
            if question.expected_for(index) != legacy.expected_for(index):
                problems.append(f"{question.id}::{condition}::{index:03d}: expected answer differs")
                break
            if question.ordered_choices(index) != legacy.ordered_choices(index):
                problems.append(f"{question.id}::{condition}::{index:03d}: choice order differs")
                break
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the checked-in catalog regenerates and passes parity, writing nothing",
    )
    args = parser.parse_args(argv)

    raw = BANK_PATH.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != BANK_SHA256:
        print(f"bank hash is {actual}, expected {BANK_SHA256}", file=sys.stderr)
        return 1

    bank = load_bank(BANK_PATH)
    questions = materialize(bank)

    catalog_text = as_catalog_json(questions)
    registry_text = as_registry_json(questions)

    if not args.check:
        COMPAT_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_legacy_map(COMPAT_PATH, load_catalog(CATALOG_PATH), bank.sha256)

    if args.check:
        if not CATALOG_PATH.exists() or not REGISTRY_PATH.exists():
            print("catalog or registry is missing", file=sys.stderr)
            return 1
        if CATALOG_PATH.read_text(encoding="utf-8") != catalog_text:
            print("catalog.jsonc is out of date; regenerate it", file=sys.stderr)
            return 1
        if REGISTRY_PATH.read_text(encoding="utf-8") != registry_text:
            print(f"{REGISTRY_PATH.name} is out of date; regenerate it", file=sys.stderr)
            return 1
    else:
        CATALOG_PATH.write_text(catalog_text, encoding="utf-8")
        REGISTRY_PATH.write_text(registry_text, encoding="utf-8")

    catalog = load_catalog(CATALOG_PATH)
    registry = load_release_registry(REGISTRY_PATH)
    problems = parity_problems(bank, catalog)
    problems += check_release_registry(catalog, registry)
    if problems:
        for problem in problems[:20]:
            print(problem, file=sys.stderr)
        print(f"{len(problems)} parity problem(s)", file=sys.stderr)
        return 1

    print(
        f"{len(catalog)} question(s), {len(catalog.cells())} cell(s); "
        f"catalog {CATALOG_PATH.relative_to(ROOT)} sha256={catalog.sha256[:12]}…"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
