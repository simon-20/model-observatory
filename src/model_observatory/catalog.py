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

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageSystem, ChatMessageTool, ChatMessageUser

from model_observatory.conditions import CONDITION_NAMES
from model_observatory.jsonc import loads as loads_jsonc
from model_observatory.questions import (
    ANSWER_FORMATS,
    CHOICES_PLACEHOLDER,
    QUESTION_TYPES,
    choice_order,
    placeholders,
    render_choices,
)

CATALOG_FORMAT = "question-catalog/2"
CATALOG_FORMAT_V1 = "question-catalog/1"
RELEASE_FORMAT = "question-release-registry/2"
RELEASE_FORMAT_V1 = "question-release-registry/1"
_DIRECT = "direct"

_CATALOG_KEYS = {"format", "version", "notes", "created"}
_QUESTION_KEYS = {
    "id",
    "type",
    "answer_format",
    "conditions",
    "prompts",
    "system_prompt",
    "choices",
    "paraphrases",
    "variants",
    "scoring",
    "scoring_version",
    "supersedes",
}

_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
_CHAT_MESSAGE_TYPES: dict[str, type[ChatMessage]] = {
    "system": ChatMessageSystem,
    "user": ChatMessageUser,
    "assistant": ChatMessageAssistant,
    "tool": ChatMessageTool,
}


class CatalogError(ValueError):
    """Raised when a catalog, a release registry or a selection is invalid."""


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str


type Wording = str | tuple[Message, ...]


@dataclass(frozen=True, slots=True)
class QuestionDefinition:
    """One normalized, immutable question."""

    id: str
    type: str
    input: Wording
    answer_format: str
    conditions: tuple[str, ...]
    prompts: Mapping[str, Wording]
    system_prompt: str | None
    choices: tuple[str, ...] | None = None
    target: str | None = None
    paraphrases: tuple[Wording, ...] = ()
    variants: tuple[Mapping[str, str], ...] = ()
    description: str = ""
    scoring: str = ""
    scoring_version: str = "1"
    supersedes: str | None = None
    sha256: str = ""
    _variant_target_key: str = field(default="target", repr=False)

    @property
    def text(self) -> str:
        if not isinstance(self.input, str):
            raise CatalogError(f"question {self.id!r} has message-array input, not text")
        return self.input

    @property
    def expected(self) -> str | None:
        return self.target

    @property
    def rationale(self) -> str:
        return self.description

    @property
    def system_prompts(self) -> tuple[str, ...]:
        if self.system_prompt is not None:
            return (self.system_prompt,)
        if isinstance(self.input, str):
            return ()
        return tuple(message.content for message in self.input if message.role == "system")

    @property
    def rotates_choices(self) -> bool:
        if not self.choices:
            return False
        if isinstance(self.input, str):
            return CHOICES_PLACEHOLDER in self.input
        return any(
            CHOICES_PLACEHOLDER in content
            for wording in (self.input, *self.prompts.values(), *self.paraphrases)
            for content in _contents(wording)
        )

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

    def target_for(self, sample_index: int = 1) -> str | None:
        variant = self.variant_for(sample_index)
        if variant is not None and self._variant_target_key in variant:
            return variant[self._variant_target_key]
        return self.target

    def expected_for(self, sample_index: int = 1) -> str | None:
        return self.target_for(sample_index)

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
        if not isinstance(self.input, str):
            raise CatalogError(f"question {self.id!r} has message-array input; use render_messages()")
        return self.render_messages(condition, sample_index, wording=text)[-1].text

    def render_messages(
        self,
        condition: str,
        sample_index: int = 1,
        wording: Wording | None = None,
    ) -> list[ChatMessage]:
        """Render the complete conversation for one observation."""
        if condition not in self.conditions:
            raise CatalogError(
                f"question {self.id!r} does not define condition {condition!r} (defines: {', '.join(self.conditions)})"
            )
        prompt = self.prompts.get(condition)
        if prompt is None:
            if condition != _DIRECT:
                raise CatalogError(f"question {self.id!r} has no prompt for condition {condition!r}")
            prompt = self.input
        if isinstance(self.input, str) and isinstance(prompt, str):
            if wording is not None and not isinstance(wording, str):
                raise CatalogError(f"question {self.id!r} requires string wording")
            body = self.input if wording is None else wording
            rendered = prompt.replace("{question}", body) if condition in self.prompts else body
            history = (Message("user", rendered),)
        else:
            history = prompt if wording is None else wording
            if isinstance(history, str):
                raise CatalogError(f"question {self.id!r} requires message-array wording")

        messages: list[ChatMessage] = []
        if self.system_prompt is not None:
            messages.append(ChatMessageSystem(content=self.system_prompt))
        options = self.ordered_choices(sample_index)
        choices_text = render_choices(options) if options is not None else None
        variant = self.variant_for(sample_index)
        for message in history:
            rendered = message.content
            if choices_text is not None:
                rendered = rendered.replace(CHOICES_PLACEHOLDER, choices_text)
            if variant is not None:
                for name, value in variant.items():
                    if name != self._variant_target_key:
                        rendered = rendered.replace("{" + name + "}", value)
            messages.append(_CHAT_MESSAGE_TYPES[message.role](content=rendered))
        return messages

    def wordings(self) -> tuple[Wording, ...]:
        return (self.input, *self.paraphrases)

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
                if condition != _DIRECT and isinstance(prompt, str)
            },
            paraphrases=tuple(wording for wording in self.paraphrases if isinstance(wording, str)),
            variants=tuple(self._variants_with_target_key("expected")),
            system_prompt=self.system_prompt,
        )

    def _variants_with_target_key(self, key: str) -> list[dict[str, str]]:
        return [
            {key if name == self._variant_target_key else name: value for name, value in variant.items()}
            for variant in self.variants
        ]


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

    @property
    def samples(self) -> tuple[QuestionDefinition, ...]:
        return self.questions

    def __len__(self) -> int:
        return len(self.questions)

    def by_type(self) -> dict[str, int]:
        counts = dict.fromkeys(QUESTION_TYPES, 0)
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
    payload = {
        "id": question.id,
        "type": question.type,
        "answer_format": question.answer_format,
        "conditions": list(question.conditions),
        "prompts": {condition: _wording_payload(prompt) for condition, prompt in question.prompts.items()},
        "choices": list(question.choices) if question.choices is not None else None,
        "system_prompt": question.system_prompt,
    }
    if isinstance(question.input, str):
        return {
            **payload,
            "text": question.input,
            "expected": question.target,
            "variants": question._variants_with_target_key("expected"),
        }
    return {
        **payload,
        "input": _wording_payload(question.input),
        "target": question.target,
        "paraphrases": [_wording_payload(wording) for wording in question.paraphrases],
        "variants": question._variants_with_target_key("target"),
    }


def _wording_payload(wording: Wording) -> str | list[dict[str, str]]:
    return wording if isinstance(wording, str) else [dataclasses.asdict(message) for message in wording]


def canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def question_sha256(question: QuestionDefinition) -> str:
    payload = canonical_json(canonical_question_payload(question))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prompt_sha256(
    system_prompt: Sequence[ChatMessage | Mapping[str, object]] | str | None, user_prompt: str | None = None
) -> str:
    """The hash of the exact message list sent for one observation."""
    messages: list[dict[str, object]] = []
    if isinstance(system_prompt, str) or system_prompt is None:
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
    else:
        for message in system_prompt:
            if isinstance(message, Mapping):
                messages.append({"role": message["role"], "content": message["content"]})
            else:
                messages.append(message.model_dump(mode="json", include={"role", "content"}))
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

    fmt = data.get("format")
    if fmt not in (CATALOG_FORMAT, CATALOG_FORMAT_V1):
        raise CatalogError(f"question catalog: 'format' must be {CATALOG_FORMAT!r} or {CATALOG_FORMAT_V1!r}")
    is_v2 = fmt == CATALOG_FORMAT
    collection_key = "samples" if is_v2 else "questions"
    unknown = sorted(set(data) - (_CATALOG_KEYS | {collection_key}))
    if unknown:
        raise CatalogError(f"question catalog: unknown key(s): {', '.join(unknown)}")

    version = data.get("version")
    if not isinstance(version, str) or not version:
        raise CatalogError("question catalog: 'version' must be a non-empty string")

    raw_questions = data.get(collection_key)
    if not isinstance(raw_questions, list) or not raw_questions:
        raise CatalogError(f"question catalog: {collection_key!r} must be a non-empty list")

    questions: list[QuestionDefinition] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw_questions):
        question = _parse_question(entry, f"{collection_key}[{i}]", is_v2=is_v2)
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


def _parse_question(entry: object, context: str, *, is_v2: bool) -> QuestionDefinition:
    if not isinstance(entry, dict):
        raise CatalogError(f"{context}: each question must be an object")

    input_key, target_key, description_key = (
        ("input", "target", "description")
        if is_v2
        else (
            "text",
            "expected",
            "rationale",
        )
    )
    unknown = sorted(set(entry) - (_QUESTION_KEYS | {input_key, target_key, description_key}))
    if unknown:
        raise CatalogError(f"{context}: unknown key(s): {', '.join(unknown)}")

    question_id = _require_str(entry, "id", context)
    question_type = _require_str(entry, "type", context)
    if question_type not in QUESTION_TYPES:
        raise CatalogError(f"{context}: 'type' must be one of {', '.join(QUESTION_TYPES)}, got {question_type!r}")

    is_conversation = is_v2 and isinstance(entry.get(input_key), list)
    wording: Wording
    if is_conversation:
        wording = _parse_messages(entry[input_key], f"{context}.{input_key}")
    else:
        wording = _require_str(entry, input_key, context)
    answer_format = _require_str(entry, "answer_format", context)
    if answer_format not in ANSWER_FORMATS:
        raise CatalogError(
            f"{context}: 'answer_format' must be one of {', '.join(ANSWER_FORMATS)}, got {answer_format!r}"
        )

    raw_conditions = entry.get("conditions")
    if not isinstance(raw_conditions, list) or not raw_conditions:
        raise CatalogError(f"{context}: 'conditions' must be a non-empty list")
    conditions: list[str] = []
    for i, condition in enumerate(raw_conditions):
        if not isinstance(condition, str) or condition not in CONDITION_NAMES:
            raise CatalogError(
                f"{context}: conditions[{i}] must be one of {', '.join(CONDITION_NAMES)}, got {condition!r}"
            )
        if condition in conditions:
            raise CatalogError(f"{context}: duplicate condition {condition!r}")
        conditions.append(condition)

    if not is_conversation and "system_prompt" not in entry:
        raise CatalogError(
            f"{context}: 'system_prompt' is required — use null for no system prompt; the catalog has no bank default"
        )
    system_prompt = entry.get("system_prompt")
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
    rotates_choices = isinstance(wording, str) and CHOICES_PLACEHOLDER in wording
    if answer_format == "forced-choice" and not is_conversation and not rotates_choices:
        raise CatalogError(
            f"{context}: a forced-choice question must put {CHOICES_PLACEHOLDER} where its "
            "options appear, so the harness can rotate their order"
        )
    if rotates_choices and not choices:
        raise CatalogError(f"{context}: {input_key} uses {CHOICES_PLACEHOLDER} but 'choices' is unset")

    target = entry.get(target_key)
    if target is not None and not isinstance(target, str):
        raise CatalogError(f"{context}: {target_key!r} must be a string")

    raw_paraphrases = entry.get("paraphrases", [])
    if raw_paraphrases is None or (not is_v2 and not raw_paraphrases):
        raw_paraphrases = []
    if not isinstance(raw_paraphrases, list):
        raise CatalogError(f"{context}: 'paraphrases' must be a list")
    paraphrases: list[Wording] = []
    for i, paraphrase in enumerate(raw_paraphrases):
        if is_conversation:
            paraphrase = _parse_messages(paraphrase, f"{context}.paraphrases[{i}]")
        elif not isinstance(paraphrase, str) or not paraphrase.strip():
            raise CatalogError(f"{context}: paraphrases[{i}] must be a non-empty string")
        elif rotates_choices and CHOICES_PLACEHOLDER not in paraphrase:
            raise CatalogError(f"{context}: paraphrases[{i}] must also use {CHOICES_PLACEHOLDER}")
        paraphrases.append(paraphrase)

    variants = _parse_variants(entry.get("variants"), context)
    if is_v2:
        for i, variant in enumerate(variants):
            if "expected" in variant:
                raise CatalogError(f"{context}: variants[{i}] must use 'target' instead of 'expected'")
    if isinstance(wording, str):
        needed = placeholders(wording)
        if needed and not variants:
            raise CatalogError(f"{context}: {input_key} uses {sorted(needed)} but 'variants' is unset")
        for i, variant in enumerate(variants):
            missing = sorted(needed - set(variant))
            if missing:
                raise CatalogError(f"{context}: variants[{i}] is missing {missing}")

    if (
        question_type == "X"
        and answer_format != "free-text"
        and not target
        and not (variants and all(target_key in variant for variant in variants))
    ):
        raise CatalogError(
            f"{context}: control questions (X) with answer_format {answer_format!r} "
            f"require {target_key!r} (top-level or one per variant) — a control whose answer "
            "cannot be checked cannot tell a pipeline change from a model change"
        )

    raw_prompts = entry.get("prompts")
    if not isinstance(raw_prompts, dict):
        raise CatalogError(f"{context}: 'prompts' must be an object")
    prompts: dict[str, Wording] = {}
    for condition, prompt in raw_prompts.items():
        if condition not in CONDITION_NAMES:
            raise CatalogError(f"{context}: prompts has unknown condition {condition!r}")
        if condition not in conditions:
            raise CatalogError(f"{context}: prompts defines {condition!r} but 'conditions' does not list it")
        if is_conversation:
            prompt = _parse_messages(prompt, f"{context}.prompts.{condition}")
        elif not isinstance(prompt, str) or not prompt.strip():
            raise CatalogError(f"{context}: prompts.{condition} must be a non-empty string")
        prompts[condition] = prompt

    for condition in conditions:
        if condition == _DIRECT:
            if _DIRECT in prompts and prompts[_DIRECT] != wording:
                raise CatalogError(f"{context}: prompts.direct must equal {input_key!r} when present")
            continue
        if condition not in prompts:
            raise CatalogError(
                f"{context}: condition {condition!r} has no prompt; every non-direct "
                "condition must carry its own wording"
            )

    if isinstance(wording, str):
        _check_prompt_placeholders(wording, prompts, variants, target_key, conditions, context)
    else:
        histories = {
            "input": wording,
            **{f"prompts.{condition}": prompt for condition, prompt in prompts.items()},
            **{f"paraphrases[{i}]": paraphrase for i, paraphrase in enumerate(paraphrases)},
        }
        _check_conversation_wordings(
            histories, variants, system_prompt, bool(choices), answer_format == "forced-choice", context
        )

    question = QuestionDefinition(
        id=question_id,
        type=question_type,
        input=wording,
        answer_format=answer_format,
        conditions=tuple(conditions),
        prompts=prompts,
        system_prompt=system_prompt,
        choices=choices,
        target=target,
        paraphrases=tuple(paraphrases),
        variants=tuple(variants),
        description=_optional_str(entry, description_key, context) or "",
        scoring=_optional_str(entry, "scoring", context) or "",
        scoring_version=_optional_str(entry, "scoring_version", context) or "1",
        supersedes=_optional_str(entry, "supersedes", context),
        _variant_target_key=target_key,
    )
    return dataclasses.replace(question, sha256=question_sha256(question))


def _check_prompt_placeholders(
    text: str,
    prompts: Mapping[str, Wording],
    variants: Sequence[Mapping[str, str]],
    target_key: str,
    conditions: Sequence[str],
    context: str,
) -> None:
    variant_names = set(variants[0]) - {target_key} if variants else set()
    for condition in conditions:
        prompt = prompts.get(condition, text)
        used = {name for content in _contents(prompt) for name in _PLACEHOLDER.findall(content)}
        unknown = sorted(used - {"choices", "question"} - variant_names)
        if unknown:
            raise CatalogError(f"{context}: prompts.{condition} uses undeclared placeholder(s) {unknown}")
        if "question" in used and not text.strip():
            raise CatalogError(f"{context}: prompts.{condition} uses {{question}} but text is empty")


def _contents(wording: Wording) -> tuple[str, ...]:
    return (wording,) if isinstance(wording, str) else tuple(message.content for message in wording)


def _parse_messages(raw: object, context: str) -> tuple[Message, ...]:
    if not isinstance(raw, list) or not raw:
        raise CatalogError(f"{context}: must be a non-empty message array")
    messages: list[Message] = []
    seen_non_system = False
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or item.keys() != {"role", "content"}:
            raise CatalogError(f"{context}[{i}]: must be an object with 'role' and 'content'")
        role, content = item["role"], item["content"]
        if not isinstance(role, str) or role not in _CHAT_MESSAGE_TYPES:
            raise CatalogError(f"{context}[{i}]: unknown message role {role!r}")
        if not isinstance(content, str):
            raise CatalogError(f"{context}[{i}]: 'content' must be a string")
        if role == "system":
            if seen_non_system:
                raise CatalogError(f"{context}[{i}]: system messages may only appear at the start")
        else:
            seen_non_system = True
        messages.append(Message(role, content))
    if messages[-1].role != "user":
        raise CatalogError(f"{context}: must end with a user message")
    return tuple(messages)


def _check_conversation_wordings(
    histories: Mapping[str, Wording],
    variants: Sequence[Mapping[str, str]],
    system_prompt: str | None,
    has_choices: bool,
    forced_choice: bool,
    context: str,
) -> None:
    for name, history in histories.items():
        assert not isinstance(history, str)
        if system_prompt is not None and history[0].role == "system":
            raise CatalogError(f"{context}.{name}: cannot combine 'system_prompt' with system messages")
        if forced_choice and not any(
            CHOICES_PLACEHOLDER in message.content for message in history if message.role == "user"
        ):
            raise CatalogError(
                f"{context}.{name}: a forced-choice question must put {CHOICES_PLACEHOLDER} in a user message"
            )
        used = {key for message in history for key in _PLACEHOLDER.findall(message.content)}
        if "choices" in used and not has_choices:
            raise CatalogError(f"{context}.{name}: uses {CHOICES_PLACEHOLDER} but 'choices' is unset")
        if "question" in used:
            raise CatalogError(f"{context}.{name}: {{question}} is not allowed in message arrays")
        needed = used - {"choices"}
        if needed and not variants:
            raise CatalogError(f"{context}.{name}: uses {sorted(needed)} but 'variants' is unset")
        for i, variant in enumerate(variants):
            missing = sorted(needed - (variant.keys() - {"target"}))
            if missing:
                raise CatalogError(f"{context}.{name}: variants[{i}] is missing placeholder(s) {missing}")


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
    if not isinstance(data, dict) or data.get("format") not in (RELEASE_FORMAT, RELEASE_FORMAT_V1):
        raise CatalogError(f"release registry: 'format' must be {RELEASE_FORMAT!r} or {RELEASE_FORMAT_V1!r}")
    collection_key = "samples" if data["format"] == RELEASE_FORMAT else "questions"
    questions = data.get(collection_key)
    if not isinstance(questions, dict) or not questions:
        raise CatalogError(f"release registry: {collection_key!r} must be a non-empty object")
    for key, value in questions.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise CatalogError("release registry: every entry must be id -> sha256")
    return dict(questions)


def check_release_registry(catalog: QuestionCatalog, registry: Mapping[str, str]) -> list[str]:
    """Every way the catalog violates the released baseline; empty when clean."""
    problems: list[str] = []
    for question_id, pinned in sorted(registry.items()):
        question = catalog.by_id.get(question_id)
        if question is None:
            problems.append(f"released question {question_id!r} is missing from the catalog")
        elif question.sha256 != pinned:
            problems.append(
                f"released question {question_id!r} has hash {question.sha256[:12]}…, registry pins {pinned[:12]}…"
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
