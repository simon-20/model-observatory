"""The question catalog: one file holding every released question.

Each question fully specifies what is sent to the model. There is no bank-level
system prompt, no bank-level framing default and no inheritance sentinel: a
question either names its prompt or says `null`, and every condition it defines
carries its own wording. That makes each question a self-contained instrument
whose identity does not depend on the file it happens to live in.

Two hashes matter here:

* `question_sha256` covers the normalized, immutable definition — everything that
  affects what is asked. It is stable against comments, whitespace and key order,
  and changes on any prompt-affecting edit.
* the catalog's own `sha256` covers the raw file, as provenance for the version
  used at run time.

`questions.py` remains the legacy bank parser. It can produce `QuestionDefinition`
objects from a frozen bank by resolving the old defaults, so the catalog path and
the legacy path share one renderer and one hash.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from model_observatory.conditions import CONDITION_NAMES, ConditionError
from model_observatory.jsonc import loads as loads_jsonc
from model_observatory.questions import (
    ANSWER_FORMATS,
    CHOICES_PLACEHOLDER,
    QUESTION_TYPES,
    choice_order,
    placeholders,
    render_choices,
)

CATALOG_FORMAT = "question-catalog/1"
RELEASE_FORMAT = "question-release-registry/1"
_DIRECT = "direct"

_CATALOG_KEYS = {"format", "version", "questions", "notes", "created"}
_QUESTION_KEYS = {
    "id",
    "type",
    "text",
    "answer_format",
    "conditions",
    "prompts",
    "system_prompt",
    "choices",
    "expected",
    "paraphrases",
    "variants",
    "rationale",
    "scoring",
    "scoring_version",
    "supersedes",
}

#: Placeholders a prompt may use beyond variant fills.
_RESERVED_PLACEHOLDERS = {CHOICES_PLACEHOLDER, "{question}"}
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


class CatalogError(ValueError):
    """Raised when a catalog, a release registry or a selection is invalid."""


@dataclass(frozen=True, slots=True)
class QuestionDefinition:
    """One normalized, immutable question."""

    id: str
    type: str
    text: str
    answer_format: str
    conditions: tuple[str, ...]
    prompts: Mapping[str, str]
    system_prompt: str | None
    choices: tuple[str, ...] | None = None
    expected: str | None = None
    paraphrases: tuple[str, ...] = ()
    variants: tuple[Mapping[str, str], ...] = ()
    rationale: str = ""
    scoring: str = ""
    scoring_version: str = "1"
    supersedes: str | None = None
    sha256: str = ""

    @property
    def rotates_choices(self) -> bool:
        return bool(self.choices) and CHOICES_PLACEHOLDER in self.text

    def ordered_choices(self, sample_index: int = 1) -> tuple[str, ...] | None:
        """The options as presented for this sample, rotated."""
        if not self.rotates_choices:
            return None
        assert self.choices is not None
        order = choice_order(len(self.choices), sample_index)
        return tuple(self.choices[i] for i in order)

    def variant_for(self, sample_index: int = 1) -> Mapping[str, str] | None:
        if not self.variants:
            return None
        return self.variants[(sample_index - 1) % len(self.variants)]

    def expected_for(self, sample_index: int = 1) -> str | None:
        variant = self.variant_for(sample_index)
        if variant is not None and "expected" in variant:
            return variant["expected"]
        return self.expected

    def render(
        self,
        condition: str,
        sample_index: int = 1,
        text: str | None = None,
    ) -> str:
        """The exact prompt text for this question under `condition`.

        `text` overrides the question body only, for the paraphrase check. A
        complete condition prompt and the system prompt stay in place.
        """
        if condition not in self.conditions:
            raise CatalogError(
                f"question {self.id!r} does not define condition {condition!r} "
                f"(defines: {', '.join(self.conditions)})"
            )
        body = text if text is not None else self.text
        if condition == _DIRECT and condition not in self.prompts:
            rendered = body
        else:
            try:
                prompt = self.prompts[condition]
            except KeyError:
                raise CatalogError(
                    f"question {self.id!r} has no prompt for condition {condition!r}"
                ) from None
            rendered = prompt.replace("{question}", body)
        options = self.ordered_choices(sample_index)
        if options is not None:
            rendered = rendered.replace(CHOICES_PLACEHOLDER, render_choices(options))
        variant = self.variant_for(sample_index)
        if variant is not None:
            for name, value in variant.items():
                if name != "expected":
                    rendered = rendered.replace("{" + name + "}", value)
        return rendered

    def wordings(self) -> tuple[str, ...]:
        return (self.text, *self.paraphrases)

    def uses_generic_framing(self, condition: str) -> bool:
        """Always false: catalog wording belongs to the question, not a default."""
        return False

    def to_legacy(self):  # pragma: no cover - convenience for analysis code
        from model_observatory.questions import Question

        return Question(
            id=self.id,
            type=self.type,
            text=self.text,
            answer_format=self.answer_format,
            conditions=self.conditions,
            choices=self.choices,
            expected=self.expected,
            rationale=self.rationale,
            scoring=self.scoring,
            condition_text={
                condition: prompt
                for condition, prompt in self.prompts.items()
                if condition != _DIRECT
            },
            paraphrases=self.paraphrases,
            variants=self.variants,
            system_prompt=self.system_prompt,
        )


@dataclass(frozen=True, slots=True)
class QuestionCatalog:
    """A loaded catalog, with the hash that pins the file."""

    version: str
    questions: tuple[QuestionDefinition, ...]
    sha256: str
    source: Path | None = None
    by_id: Mapping[str, QuestionDefinition] = field(default_factory=dict)
    notes: str | None = None
    created: str | None = None

    def __len__(self) -> int:
        return len(self.questions)

    def by_type(self) -> dict[str, int]:
        counts = {t: 0 for t in QUESTION_TYPES}
        for question in self.questions:
            counts[question.type] = counts.get(question.type, 0) + 1
        return counts

    def cells(
        self,
        conditions: tuple[str, ...] | None = None,
        question_ids: Sequence[str] | None = None,
    ) -> list[tuple[QuestionDefinition, str]]:
        """Every (question, condition) pair a run will ask under.

        A question contributes only conditions it defines. `question_ids` narrows
        to a selection; `conditions` filters each selection further.
        """
        selected = None if question_ids is None else set(question_ids)
        pairs: list[tuple[QuestionDefinition, str]] = []
        for question in self.questions:
            if selected is not None and question.id not in selected:
                continue
            for condition in question.conditions:
                if conditions is not None and condition not in conditions:
                    continue
                pairs.append((question, condition))
        return pairs

    def select(self, question_ids: Sequence[str]) -> tuple[QuestionDefinition, ...]:
        """The questions named by a selection, in selection order."""
        return tuple(self.by_id[question_id] for question_id in question_ids)


def canonical_question_payload(question: QuestionDefinition) -> dict[str, object]:
    """The normalized definition `question_sha256` covers."""
    return {
        "id": question.id,
        "type": question.type,
        "text": question.text,
        "answer_format": question.answer_format,
        "conditions": list(question.conditions),
        "prompts": dict(question.prompts),
        "choices": list(question.choices) if question.choices is not None else None,
        "expected": question.expected,
        "system_prompt": question.system_prompt,
        "variants": [dict(variant) for variant in question.variants],
    }


def canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def question_sha256(question: QuestionDefinition) -> str:
    payload = canonical_json(canonical_question_payload(question))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prompt_sha256(system_prompt: str | None, user_prompt: str) -> str:
    """The hash of the exact message list sent for one observation."""
    messages: list[dict[str, str]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return hashlib.sha256(canonical_json(messages).encode("utf-8")).hexdigest()


def load_catalog(path: Path) -> QuestionCatalog:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CatalogError(f"cannot read question catalog {path}: {exc}") from exc
    catalog = parse_catalog(raw.decode("utf-8"), sha256=hashlib.sha256(raw).hexdigest())
    return QuestionCatalog(
        version=catalog.version,
        questions=catalog.questions,
        sha256=catalog.sha256,
        source=path,
        by_id=catalog.by_id,
        notes=catalog.notes,
        created=catalog.created,
    )


def parse_catalog(text: str, *, sha256: str | None = None) -> QuestionCatalog:
    try:
        data = loads_jsonc(text)
    except json.JSONDecodeError as exc:
        raise CatalogError(f"could not parse question catalog: {exc}") from exc
    if not isinstance(data, dict):
        raise CatalogError("question catalog must be a JSON object")

    unknown = sorted(set(data) - _CATALOG_KEYS)
    if unknown:
        raise CatalogError(f"question catalog: unknown key(s): {', '.join(unknown)}")

    fmt = data.get("format")
    if fmt != CATALOG_FORMAT:
        raise CatalogError(f"question catalog: 'format' must be {CATALOG_FORMAT!r}")

    version = data.get("version")
    if not isinstance(version, str) or not version:
        raise CatalogError("question catalog: 'version' must be a non-empty string")

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise CatalogError("question catalog: 'questions' must be a non-empty list")

    questions: list[QuestionDefinition] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw_questions):
        question = _parse_question(entry, f"questions[{i}]")
        if question.id in seen:
            raise CatalogError(f"question catalog: duplicate question id {question.id!r}")
        seen.add(question.id)
        questions.append(question)

    by_id = {question.id: question for question in questions}
    return QuestionCatalog(
        version=version,
        questions=tuple(questions),
        sha256=sha256 or hashlib.sha256(text.encode("utf-8")).hexdigest(),
        by_id=by_id,
        notes=_optional_str(data, "notes", "question catalog"),
        created=_optional_str(data, "created", "question catalog"),
    )


def _parse_question(entry: object, context: str) -> QuestionDefinition:
    if not isinstance(entry, dict):
        raise CatalogError(f"{context}: each question must be an object")

    unknown = sorted(set(entry) - _QUESTION_KEYS)
    if unknown:
        raise CatalogError(f"{context}: unknown key(s): {', '.join(unknown)}")

    question_id = _require_str(entry, "id", context)
    question_type = _require_str(entry, "type", context)
    if question_type not in QUESTION_TYPES:
        raise CatalogError(
            f"{context}: 'type' must be one of {', '.join(QUESTION_TYPES)}, got {question_type!r}"
        )

    text = _require_str(entry, "text", context)
    answer_format = _require_str(entry, "answer_format", context)
    if answer_format not in ANSWER_FORMATS:
        raise CatalogError(
            f"{context}: 'answer_format' must be one of {', '.join(ANSWER_FORMATS)}, "
            f"got {answer_format!r}"
        )

    raw_conditions = entry.get("conditions")
    if not isinstance(raw_conditions, list) or not raw_conditions:
        raise CatalogError(f"{context}: 'conditions' must be a non-empty list")
    conditions: list[str] = []
    for i, condition in enumerate(raw_conditions):
        if not isinstance(condition, str) or condition not in CONDITION_NAMES:
            raise CatalogError(
                f"{context}: conditions[{i}] must be one of "
                f"{', '.join(CONDITION_NAMES)}, got {condition!r}"
            )
        if condition in conditions:
            raise CatalogError(f"{context}: duplicate condition {condition!r}")
        conditions.append(condition)

    if "system_prompt" not in entry:
        raise CatalogError(
            f"{context}: 'system_prompt' is required — use null for no system prompt; "
            "the catalog has no bank default"
        )
    system_prompt = entry["system_prompt"]
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise CatalogError(f"{context}: 'system_prompt' must be a string or null")

    choices = entry.get("choices")
    if choices is not None:
        if not isinstance(choices, list) or len(choices) < 2:
            raise CatalogError(f"{context}: 'choices' must be a list of at least two options")
        for i, choice in enumerate(choices):
            if not isinstance(choice, str) or not choice.strip():
                raise CatalogError(f"{context}: choices[{i}] must be a non-empty string")
        choices = tuple(choices)
    if answer_format == "forced-choice" and not choices:
        raise CatalogError(f"{context}: answer_format 'forced-choice' requires 'choices'")
    if answer_format == "forced-choice" and CHOICES_PLACEHOLDER not in text:
        raise CatalogError(
            f"{context}: a forced-choice question must put {CHOICES_PLACEHOLDER} where its "
            "options appear, so the harness can rotate their order"
        )
    if CHOICES_PLACEHOLDER in text and not choices:
        raise CatalogError(f"{context}: text uses {CHOICES_PLACEHOLDER} but 'choices' is unset")

    expected = entry.get("expected")
    if expected is not None and not isinstance(expected, str):
        raise CatalogError(f"{context}: 'expected' must be a string")

    raw_paraphrases = entry.get("paraphrases") or []
    if not isinstance(raw_paraphrases, list):
        raise CatalogError(f"{context}: 'paraphrases' must be a list")
    for i, wording in enumerate(raw_paraphrases):
        if not isinstance(wording, str) or not wording.strip():
            raise CatalogError(f"{context}: paraphrases[{i}] must be a non-empty string")
        if CHOICES_PLACEHOLDER in text and CHOICES_PLACEHOLDER not in wording:
            raise CatalogError(f"{context}: paraphrases[{i}] must also use {CHOICES_PLACEHOLDER}")

    variants = _parse_variants(entry.get("variants"), context)
    needed = placeholders(text)
    if needed and not variants:
        raise CatalogError(f"{context}: text uses {sorted(needed)} but 'variants' is unset")
    for i, variant in enumerate(variants):
        missing = sorted(needed - set(variant))
        if missing:
            raise CatalogError(f"{context}: variants[{i}] is missing {missing}")

    if (
        question_type == "X"
        and answer_format != "free-text"
        and not expected
        and not (variants and all("expected" in variant for variant in variants))
    ):
        raise CatalogError(
            f"{context}: control questions (X) with answer_format {answer_format!r} "
            "require 'expected' (top-level or one per variant) — a control whose answer "
            "cannot be checked cannot tell a pipeline change from a model change"
        )

    raw_prompts = entry.get("prompts")
    if not isinstance(raw_prompts, dict):
        raise CatalogError(f"{context}: 'prompts' must be an object")
    prompts: dict[str, str] = {}
    for condition, prompt in raw_prompts.items():
        if condition not in CONDITION_NAMES:
            raise CatalogError(f"{context}: prompts has unknown condition {condition!r}")
        if condition not in conditions:
            raise CatalogError(
                f"{context}: prompts defines {condition!r} but 'conditions' does not list it"
            )
        if not isinstance(prompt, str) or not prompt.strip():
            raise CatalogError(f"{context}: prompts.{condition} must be a non-empty string")
        prompts[condition] = prompt

    for condition in conditions:
        if condition == _DIRECT:
            if _DIRECT in prompts and prompts[_DIRECT] != text:
                raise CatalogError(
                    f"{context}: prompts.direct must equal 'text' when present"
                )
            continue
        if condition not in prompts:
            raise CatalogError(
                f"{context}: condition {condition!r} has no prompt; every non-direct "
                "condition must carry its own wording"
            )

    _check_prompt_placeholders(text, prompts, variants, conditions, context)

    question = QuestionDefinition(
        id=question_id,
        type=question_type,
        text=text,
        answer_format=answer_format,
        conditions=tuple(conditions),
        prompts=prompts,
        system_prompt=system_prompt,
        choices=choices,
        expected=expected,
        paraphrases=tuple(raw_paraphrases),
        variants=tuple(variants),
        rationale=_optional_str(entry, "rationale", context) or "",
        scoring=_optional_str(entry, "scoring", context) or "",
        scoring_version=_optional_str(entry, "scoring_version", context) or "1",
        supersedes=_optional_str(entry, "supersedes", context),
    )
    question = dataclasses.replace(question, sha256=question_sha256(question))

    for condition in question.conditions:
        try:
            question.render(condition, 1)
        except ConditionError as exc:  # pragma: no cover - catalog render raises its own
            raise CatalogError(f"{context}: {exc}") from exc
    return question


def _check_prompt_placeholders(
    text: str,
    prompts: Mapping[str, str],
    variants: Sequence[Mapping[str, str]],
    conditions: Sequence[str],
    context: str,
) -> None:
    variant_names = set(variants[0]) - {"expected"} if variants else set()
    for condition in conditions:
        prompt = (
            text
            if condition == _DIRECT and condition not in prompts
            else prompts.get(condition)
        )
        if prompt is None:
            continue
        used = set(_PLACEHOLDER.findall(prompt))
        unknown = sorted(
            used - {"choices", "question"} - variant_names
        )
        if unknown:
            raise CatalogError(
                f"{context}: prompts.{condition} uses undeclared placeholder(s) {unknown}"
            )
        if "question" in used and not text.strip():
            raise CatalogError(
                f"{context}: prompts.{condition} uses {{question}} but text is empty"
            )


def _parse_variants(raw: object, context: str) -> list[dict[str, str]]:
    variants: list[dict[str, str]] = []
    if raw is None:
        return variants
    if not isinstance(raw, list):
        raise CatalogError(f"{context}: 'variants' must be a list")
    for i, variant in enumerate(raw):
        if not isinstance(variant, dict) or not variant:
            raise CatalogError(f"{context}: variants[{i}] must be a non-empty object")
        coerced: dict[str, str] = {}
        for key, value in variant.items():
            if not isinstance(key, str):
                raise CatalogError(f"{context}: variants[{i}] keys must be strings")
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise CatalogError(f"{context}: variants[{i}].{key} must be a string or number")
            coerced[key] = value if isinstance(value, str) else str(value)
        variants.append(coerced)
    return variants


# --- release registry -------------------------------------------------------


def released_registry_path(catalog_path: Path) -> Path:
    """The release registry path for a catalog: `<stem>-released.json` beside it.

    `catalog.jsonc` → `catalog-released.json`; `ia-core.jsonc` → `ia-core-released.json`.
    Deriving the name from the catalog means multiple catalogs can share a directory,
    each with its own registry.
    """
    return catalog_path.with_name(f"{catalog_path.stem}-released.json")


def load_release_registry(path: Path) -> dict[str, str]:
    """The pinned question hashes, keyed by id."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CatalogError(f"cannot read release registry {path}: {exc}") from exc
    try:
        data = loads_jsonc(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise CatalogError(f"could not parse release registry: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != RELEASE_FORMAT:
        raise CatalogError(f"release registry: 'format' must be {RELEASE_FORMAT!r}")
    questions = data.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise CatalogError("release registry: 'questions' must be a non-empty object")
    for key, value in questions.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise CatalogError("release registry: every entry must be id -> sha256")
    return dict(questions)


def check_release_registry(
    catalog: QuestionCatalog, registry: Mapping[str, str]
) -> list[str]:
    """Every way the catalog violates the released baseline; empty when clean."""
    problems: list[str] = []
    for question_id, pinned in sorted(registry.items()):
        question = catalog.by_id.get(question_id)
        if question is None:
            problems.append(f"released question {question_id!r} is missing from the catalog")
        elif question.sha256 != pinned:
            problems.append(
                f"released question {question_id!r} has hash {question.sha256[:12]}…, "
                f"registry pins {pinned[:12]}…"
            )
    return problems


# --- selection --------------------------------------------------------------


def selection_sha256(
    catalog: QuestionCatalog,
    question_ids: Sequence[str],
    *,
    samples: int,
) -> str:
    """The selected content: ids, hashes, each question's own conditions and samples."""
    payload = {
        "catalog_version": catalog.version,
        "questions": [
            {
                "id": question.id,
                "question_sha256": question.sha256,
                "conditions": list(question.conditions),
            }
            for question in catalog.select(question_ids)
        ],
        "samples": samples,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def render_question(
    question: QuestionDefinition,
    condition: str,
    sample_index: int = 1,
    *,
    wording: str | None = None,
) -> str:
    return question.render(condition, sample_index, text=wording)


def expected_for(question: QuestionDefinition, sample_index: int = 1) -> str | None:
    return question.expected_for(sample_index)


def _require_str(data: dict[str, object], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{context}: '{key}' must be a non-empty string")
    return value


def _optional_str(data: dict[str, object], key: str, context: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise CatalogError(f"{context}: '{key}' must be a string")
    return value
