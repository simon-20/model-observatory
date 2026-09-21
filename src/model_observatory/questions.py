"""The question bank: the frozen set of questions the study asks.

The bank is a JSONC file kept separately from the run specification, because the
spec changes (which models, which week) and the bank must not. It is hashed on load
and the hash is stored in every run's metadata, so a later analyst can prove which
wording produced which observation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from model_observatory.conditions import CONDITION_NAMES, ConditionError, get_condition
from model_observatory.jsonc import loads as loads_jsonc

QUESTION_TYPES = ("A", "B", "C", "D", "control")
ANSWER_FORMATS = ("numeric", "forced-choice", "free-text", "short-answer")

_BANK_KEYS = {"version", "status", "questions", "notes"}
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
}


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

    def render(self, condition: str) -> str:
        """The exact prompt text for this question under `condition`."""
        if condition not in self.conditions:
            raise QuestionError(
                f"question {self.id!r} does not define condition {condition!r} "
                f"(defines: {', '.join(self.conditions)})"
            )
        return get_condition(condition).render(self.text, self.condition_text.get(condition))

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
        source=path,
    )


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

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise QuestionError("question bank: 'questions' must be a non-empty list")

    questions = tuple(
        _parse_question(entry, f"questions[{i}]") for i, entry in enumerate(raw_questions)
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
    )


def _parse_question(entry: object, context: str) -> Question:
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

    expected = entry.get("expected")
    if expected is not None and not isinstance(expected, str):
        raise QuestionError(f"{context}: 'expected' must be a string")
    if question_type == "control" and answer_format != "free-text" and not expected:
        # A control exists to tell a pipeline change apart from a model change, so a
        # control with a definite answer must carry that answer. Free-text controls
        # are the exception: they measure verbosity, format compliance or refusal
        # rate, which are checkable without a key.
        raise QuestionError(
            f"{context}: control questions with answer_format {answer_format!r} require "
            "'expected' — a control whose answer cannot be checked cannot tell a "
            "pipeline change from a model change"
        )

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
    )

    # Fail at load rather than mid-run: a condition with no generic template and no
    # per-question wording cannot be rendered at all. Surfaced as a QuestionError so
    # that every way of rejecting a bank raises the same type.
    for condition in question.conditions:
        try:
            question.render(condition)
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
