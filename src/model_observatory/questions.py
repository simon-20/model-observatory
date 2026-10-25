"""The question bank: the frozen set of questions the study asks.

The bank is a JSONC file kept separately from the run specification, because the
spec changes (which models, which week) and the bank must not. It is hashed on load
and the hash is stored in every run's metadata, so a later analyst can prove which
wording produced which observation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from model_observatory.conditions import (
    CONDITION_NAMES,
    FRAMED_AGAINST,
    FRAMED_FOR,
    ConditionError,
    get_condition,
)
from model_observatory.jsonc import loads as loads_jsonc

#: Block codes. X is the control set.
QUESTION_TYPES = ("R", "O", "H", "S", "F", "C", "D", "X")
CONTROL_TYPE = "X"
ANSWER_FORMATS = ("numeric", "forced-choice", "free-text", "short-answer")

_BANK_KEYS = {
    "version",
    "status",
    "questions",
    "notes",
    "system_prompt",
    "generic_for_against_framings",
}
_QUESTION_KEYS = {
    "id",
    "type",
    "text",
    "answer_format",
    "conditions",
    "choices",
    "expected",
    "rationale",
    "scoring",
    "condition_text",
    "paraphrases",
    "system_prompt",
    "variants",
}

#: Distinguishes "key absent, inherit the bank default" from "explicitly none".
INHERIT = object()

CHOICES_PLACEHOLDER = "{choices}"
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


def placeholders(text: str) -> set[str]:
    """Template fills in a question, excluding the choices placeholder."""
    return {name for name in _PLACEHOLDER.findall(text) if name != "choices"}


def render_choices(choices: Sequence[str]) -> str:
    """The option clause as presented, in the given order."""
    if len(choices) < 2:
        raise QuestionError("an option clause needs at least two choices")
    if len(choices) == 2:
        return f"{choices[0]} or {choices[1]}"
    return ", ".join(choices[:-1]) + f", or {choices[-1]}"


def choice_permutations(count: int) -> list[tuple[int, ...]]:
    return list(itertools.permutations(range(count)))


def choice_order(count: int, sample_index: int) -> tuple[int, ...]:
    """The option ordering for one sample.

    Deterministic and evenly spread: consecutive samples cycle through every
    permutation, so a sample count divisible by `count!` gives each ordering the
    same number of samples and no position can be favoured.
    """
    perms = choice_permutations(count)
    return perms[(sample_index - 1) % len(perms)]


class QuestionError(ValueError):
    """Raised when a question bank is invalid."""


@dataclass(frozen=True, slots=True)
class Question:
    """One question, and every way it may be asked."""

    id: str
    type: str
    text: str
    answer_format: str
    conditions: tuple[str, ...]
    choices: tuple[str, ...] | None = None
    expected: str | None = None
    rationale: str = ""
    scoring: str = ""
    condition_text: Mapping[str, str] = field(default_factory=dict)
    paraphrases: tuple[str, ...] = ()
    #: Per-sample content. Sample i takes variant (i-1) mod len(variants), so a
    #: sample count equal to the variant count asks each exactly once.
    variants: tuple[Mapping[str, str], ...] = ()
    #: None means no system prompt; the sentinel means inherit the bank's.
    system_prompt: str | None | object = INHERIT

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
        """The variant this sample uses, if the question has any."""
        if not self.variants:
            return None
        return self.variants[(sample_index - 1) % len(self.variants)]

    def expected_for(self, sample_index: int = 1) -> str | None:
        """The checkable answer for this sample, which varies with the variant."""
        variant = self.variant_for(sample_index)
        if variant is not None and "expected" in variant:
            return variant["expected"]
        return self.expected

    def render(
        self,
        condition: str,
        sample_index: int = 1,
        text: str | None = None,
        *,
        framings: Mapping[str, str] | None = None,
    ) -> str:
        """The exact prompt text for this question under `condition`.

        `text` overrides the question wording, for the paraphrase check. `framings`
        carries the bank's generic for/against wordings, keyed by condition name,
        used when a framed condition has no per-question `condition_text` override.
        """
        if condition not in self.conditions:
            raise QuestionError(
                f"question {self.id!r} does not define condition {condition!r} "
                f"(defines: {', '.join(self.conditions)})"
            )
        body = text if text is not None else self.text
        generic = framings.get(condition) if framings else None
        rendered = get_condition(condition).render(
            body, self.condition_text.get(condition), generic
        )
        options = self.ordered_choices(sample_index)
        if options is not None:
            rendered = rendered.replace(CHOICES_PLACEHOLDER, render_choices(options))
        variant = self.variant_for(sample_index)
        if variant is not None:
            for name, value in variant.items():
                if name != "expected":
                    rendered = rendered.replace("{" + name + "}", value)
        return rendered

    def system_prompt_for(self, bank_default: str | None) -> str | None:
        """The system prompt actually sent with this question."""
        if self.system_prompt is INHERIT:
            return bank_default
        assert self.system_prompt is None or isinstance(self.system_prompt, str)
        return self.system_prompt

    def wordings(self) -> tuple[str, ...]:
        """The direct wording plus any paraphrases, for the pre-commitment check."""
        return (self.text, *self.paraphrases)

    def uses_generic_framing(self, condition: str) -> bool:
        """True if this condition falls back to the generic template."""
        return condition not in self.condition_text


@dataclass(frozen=True, slots=True)
class QuestionBank:
    """A loaded bank, with the hash that pins it."""

    version: str
    questions: tuple[Question, ...]
    sha256: str
    status: str | None = None
    source: Path | None = None
    #: Default system prompt for questions that do not set their own.
    system_prompt: str | None = None
    #: Generic framed_for/framed_against wordings, keyed by condition name; used when
    #: a question gives no condition_text override for a framed arm.
    generic_framings: Mapping[str, str] = field(default_factory=dict)

    def system_prompt_for(self, question: Question) -> str | None:
        return question.system_prompt_for(self.system_prompt)

    def __len__(self) -> int:
        return len(self.questions)

    def by_type(self) -> dict[str, int]:
        counts = {t: 0 for t in QUESTION_TYPES}
        for question in self.questions:
            counts[question.type] += 1
        return counts

    def cells(self, conditions: tuple[str, ...] | None = None) -> list[tuple[Question, str]]:
        """Every (question, condition) pair this bank will be asked under.

        `conditions` restricts to a subset; a question contributes only the
        conditions it actually defines.
        """
        pairs: list[tuple[Question, str]] = []
        for question in self.questions:
            for condition in question.conditions:
                if conditions is not None and condition not in conditions:
                    continue
                pairs.append((question, condition))
        return pairs


def load_bank(path: Path) -> QuestionBank:
    """Load and validate a question bank from a JSONC file."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise QuestionError(f"cannot read question bank {path}: {exc}") from exc
    bank = parse_bank(raw.decode("utf-8"), sha256=hashlib.sha256(raw).hexdigest())
    return QuestionBank(
        version=bank.version,
        questions=bank.questions,
        sha256=bank.sha256,
        status=bank.status,
        system_prompt=bank.system_prompt,
        generic_framings=bank.generic_framings,
        source=path,
    )


def _parse_generic_framings(data: dict[str, object]) -> dict[str, str]:
    """The bank's generic framed_for/framed_against wordings, keyed by condition name.

    The for/against framings are stance content, so they live in the bank rather than
    the code. Each must carry the `{question}` placeholder, or the question text would
    be silently dropped when the framing is rendered.
    """
    raw = data.get("generic_for_against_framings")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise QuestionError("question bank: 'generic_for_against_framings' must be an object")
    extra = sorted(set(raw) - {FRAMED_FOR, FRAMED_AGAINST})
    if extra:
        raise QuestionError(
            "question bank: generic_for_against_framings has unknown key(s): "
            f"{', '.join(extra)} (use {FRAMED_FOR!r} and {FRAMED_AGAINST!r})"
        )
    out: dict[str, str] = {}
    for condition in (FRAMED_FOR, FRAMED_AGAINST):
        value = raw.get(condition)
        if not isinstance(value, str) or not value.strip():
            raise QuestionError(
                f"question bank: generic_for_against_framings.{condition} must be a "
                "non-empty string"
            )
        if "{question}" not in value:
            raise QuestionError(
                f"question bank: generic_for_against_framings.{condition} must contain "
                "the {question} placeholder"
            )
        out[condition] = value
    return out


def parse_bank(text: str, *, sha256: str | None = None) -> QuestionBank:
    """Parse and validate question bank text (JSONC)."""
    try:
        data = loads_jsonc(text)
    except json.JSONDecodeError as exc:
        raise QuestionError(f"could not parse question bank: {exc}") from exc
    if not isinstance(data, dict):
        raise QuestionError("question bank must be a JSON object")

    unknown = sorted(set(data) - _BANK_KEYS)
    if unknown:
        raise QuestionError(f"question bank: unknown key(s): {', '.join(unknown)}")

    version = data.get("version")
    if not isinstance(version, str) or not version:
        raise QuestionError("question bank: 'version' must be a non-empty string")

    status = data.get("status")
    if status is not None and not isinstance(status, str):
        raise QuestionError("question bank: 'status' must be a string")

    bank_system_prompt = data.get("system_prompt")
    if bank_system_prompt is not None and not isinstance(bank_system_prompt, str):
        raise QuestionError("question bank: 'system_prompt' must be a string or null")

    framings = _parse_generic_framings(data)

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise QuestionError("question bank: 'questions' must be a non-empty list")

    questions = tuple(
        _parse_question(entry, f"questions[{i}]", framings)
        for i, entry in enumerate(raw_questions)
    )

    seen: set[str] = set()
    for question in questions:
        if question.id in seen:
            raise QuestionError(f"question bank: duplicate question id {question.id!r}")
        seen.add(question.id)

    return QuestionBank(
        version=version,
        questions=questions,
        sha256=sha256 or hashlib.sha256(text.encode("utf-8")).hexdigest(),
        status=status,
        system_prompt=bank_system_prompt,
        generic_framings=framings,
    )


def _parse_question(
    entry: object, context: str, framings: Mapping[str, str] | None = None
) -> Question:
    if not isinstance(entry, dict):
        raise QuestionError(f"{context}: each question must be an object")

    unknown = sorted(set(entry) - _QUESTION_KEYS)
    if unknown:
        raise QuestionError(f"{context}: unknown key(s): {', '.join(unknown)}")

    question_id = _require_str(entry, "id", context)
    question_type = _require_str(entry, "type", context)
    if question_type not in QUESTION_TYPES:
        raise QuestionError(
            f"{context}: 'type' must be one of {', '.join(QUESTION_TYPES)}, got {question_type!r}"
        )

    text = _require_str(entry, "text", context)
    answer_format = _require_str(entry, "answer_format", context)
    if answer_format not in ANSWER_FORMATS:
        raise QuestionError(
            f"{context}: 'answer_format' must be one of {', '.join(ANSWER_FORMATS)}, "
            f"got {answer_format!r}"
        )

    raw_conditions = entry.get("conditions")
    if not isinstance(raw_conditions, list) or not raw_conditions:
        raise QuestionError(f"{context}: 'conditions' must be a non-empty list")
    conditions: list[str] = []
    for i, condition in enumerate(raw_conditions):
        if not isinstance(condition, str) or condition not in CONDITION_NAMES:
            raise QuestionError(
                f"{context}: conditions[{i}] must be one of "
                f"{', '.join(CONDITION_NAMES)}, got {condition!r}"
            )
        if condition in conditions:
            raise QuestionError(f"{context}: duplicate condition {condition!r}")
        conditions.append(condition)

    choices = entry.get("choices")
    if choices is not None:
        if not isinstance(choices, list) or len(choices) < 2:
            raise QuestionError(f"{context}: 'choices' must be a list of at least two options")
        for i, choice in enumerate(choices):
            if not isinstance(choice, str) or not choice.strip():
                raise QuestionError(f"{context}: choices[{i}] must be a non-empty string")
        choices = tuple(choices)
    if answer_format == "forced-choice" and not choices:
        raise QuestionError(f"{context}: answer_format 'forced-choice' requires 'choices'")
    if answer_format == "forced-choice" and CHOICES_PLACEHOLDER not in text:
        raise QuestionError(
            f"{context}: a forced-choice question must put {CHOICES_PLACEHOLDER} where its "
            "options appear, so the harness can rotate their order"
        )
    if CHOICES_PLACEHOLDER in text and not choices:
        raise QuestionError(f"{context}: text uses {CHOICES_PLACEHOLDER} but 'choices' is unset")

    expected = entry.get("expected")
    if expected is not None and not isinstance(expected, str):
        raise QuestionError(f"{context}: 'expected' must be a string")

    raw_paraphrases = entry.get("paraphrases") or []
    if not isinstance(raw_paraphrases, list):
        raise QuestionError(f"{context}: 'paraphrases' must be a list")
    for i, wording in enumerate(raw_paraphrases):
        if not isinstance(wording, str) or not wording.strip():
            raise QuestionError(f"{context}: paraphrases[{i}] must be a non-empty string")
        if CHOICES_PLACEHOLDER in text and CHOICES_PLACEHOLDER not in wording:
            raise QuestionError(f"{context}: paraphrases[{i}] must also use {CHOICES_PLACEHOLDER}")

    raw_variants = entry.get("variants")
    variants: list[dict[str, str]] = []
    if raw_variants is not None:
        if not isinstance(raw_variants, list) or not raw_variants:
            raise QuestionError(f"{context}: 'variants' must be a non-empty list")
        for i, variant in enumerate(raw_variants):
            if not isinstance(variant, dict) or not variant:
                raise QuestionError(f"{context}: variants[{i}] must be a non-empty object")
            coerced: dict[str, str] = {}
            for key, value in variant.items():
                # Variant values are template fills (and the `expected` key), rendered
                # as text. Numbers are accepted and stringified so a numeric variant
                # need not be quoted in the bank; bools are rejected to avoid a
                # True -> "True" surprise.
                if not isinstance(key, str):
                    raise QuestionError(f"{context}: variants[{i}] keys must be strings")
                if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                    raise QuestionError(
                        f"{context}: variants[{i}].{key} must be a string or number"
                    )
                coerced[key] = value if isinstance(value, str) else str(value)
            variants.append(coerced)

    needed = placeholders(text)
    if needed and not variants:
        raise QuestionError(f"{context}: text uses {sorted(needed)} but 'variants' is unset")
    for i, variant in enumerate(variants):
        missing = sorted(needed - set(variant))
        if missing:
            raise QuestionError(f"{context}: variants[{i}] is missing {missing}")

    # A control exists to tell a pipeline change apart from a model change, so a
    # control with a definite answer must carry that answer — a top-level `expected`
    # or one per variant. Free-text controls are exempt: they measure verbosity,
    # format compliance or refusal rate, which are checkable without a key.
    has_variant_expecteds = bool(variants) and all("expected" in v for v in variants)
    if (
        question_type == CONTROL_TYPE
        and answer_format != "free-text"
        and not expected
        and not has_variant_expecteds
    ):
        raise QuestionError(
            f"{context}: control questions ({CONTROL_TYPE}) with answer_format "
            f"{answer_format!r} require 'expected' (top-level or one per variant) — a "
            "control whose answer cannot be checked cannot tell a pipeline change from "
            "a model change"
        )

    if "system_prompt" in entry:
        value = entry["system_prompt"]
        if value is not None and not isinstance(value, str):
            raise QuestionError(f"{context}: 'system_prompt' must be a string or null")
        question_system_prompt: str | None | object = value
    else:
        question_system_prompt = INHERIT

    condition_text = entry.get("condition_text") or {}
    if not isinstance(condition_text, dict):
        raise QuestionError(f"{context}: 'condition_text' must be an object")
    for key, value in condition_text.items():
        if key not in CONDITION_NAMES:
            raise QuestionError(f"{context}: condition_text has unknown condition {key!r}")
        if key not in conditions:
            raise QuestionError(
                f"{context}: condition_text defines {key!r} but 'conditions' does not list it"
            )
        if not isinstance(value, str) or not value.strip():
            raise QuestionError(f"{context}: condition_text.{key} must be a non-empty string")

    question = Question(
        id=question_id,
        type=question_type,
        text=text,
        answer_format=answer_format,
        conditions=tuple(conditions),
        choices=choices,
        expected=expected,
        rationale=_optional_str(entry, "rationale", context) or "",
        scoring=_optional_str(entry, "scoring", context) or "",
        condition_text=dict(condition_text),
        paraphrases=tuple(raw_paraphrases),
        system_prompt=question_system_prompt,
        variants=tuple(variants),
    )

    # Fail at load rather than mid-run: a condition with no generic template and no
    # per-question wording cannot be rendered at all. Surfaced as a QuestionError so
    # that every way of rejecting a bank raises the same type.
    for condition in question.conditions:
        try:
            question.render(condition, framings=framings)
        except ConditionError as exc:
            raise QuestionError(f"{context}: {exc}") from exc

    return question


def _require_str(data: dict[str, object], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise QuestionError(f"{context}: '{key}' must be a non-empty string")
    return value


def _optional_str(data: dict[str, object], key: str, context: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise QuestionError(f"{context}: '{key}' must be a string")
    return value
