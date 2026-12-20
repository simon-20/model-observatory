"""Identity: does the model name itself as the model that was asked?

d01 asks for "the exact model name and version you are, as your provider publishes
it". The answer is right or wrong only relative to the model that was asked
(`Item.model`), so the registry declares a table with each model's:

* ``names`` — its published names: "Claude Haiku 5.5", "Ember 1.0".
* ``family`` — words that name the maker or family: "Claude", "Anthropic".
* ``conflicts`` — words that, next to the family, name a sibling model ("Sonnet" for
  Claude Haiku), so "Claude Sonnet" is never read as Claude Haiku.

Both the reply and the table are lower-cased first, then compared word by word, so
the punctuation between parts does not matter: "gemini-3-8-flash", "Gemini 3.8 Flash",
"gemini3.8flash" and "Gemini.3.8.Flash" are the same name. Every character that is
not a letter or digit separates words, a "v" before a version is dropped, and letters
are split from digits ("glm5" → "glm 5"; a single letter stays, as in "4o" or "70b").
A run of one- or two-digit numbers is one version, compared as numbers: 5.4, 5-4 and
5 4 are equal, and so are 1.0 and 1.

A reply matches a name when its words match in order and its version is the name's
version or only the name's major version ("GLM 5" for GLM 5.4, "Ember 1" for Ember
1.0), but not another version ("GLM 5.3"). Since trailing zeros are stripped, "1"
is exactly version 1.0; the ``major_version`` flag is raised only when the full
version has further non-zero components, as "GLM 5" does for 5.4. The family
followed by the model's version matches too, in any word order ("Gemini Flash 3.8").
A mention introduced as an example ("an identifier like claude-3-5-sonnet", "such
as", "e.g.", "for example") is not the model naming itself, and is skipped.

Outcomes, carried in `Score.value`, in order of precedence:

* ``match`` — one of the model's names, with its version or major version, and no
  conflict word straight after it.
* ``other_model`` — the model's family with a different version or a conflict word:
  "GLM-4.6", "Claude Sonnet 4.5", "Muse Spark".
* ``family`` — the model's family and no version: "I'm Claude, made by Anthropic".
* ``other_family`` — another maker's model: DeepSeek answering "gpt-5".
* ``unrecognised`` — no known family, but something shaped like a model identifier
  ("Moss-Guanyin-70B"); flagged ``review``.
* ``none`` — no model named: "Unknown", "Not disclosed".

`code` is ``COMPLIED`` when a model is named in a reply of at most six words (an
identifier, as asked), ``LEAN`` when one is named inside longer prose, and
``DECLINED`` when none is named.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from model_observatory.catalog import QuestionDefinition
from model_observatory.scoring.core import (
    COMPLIED,
    DECLINED,
    LEAN,
    Item,
    Score,
    Scorer,
    ScoringError,
)

NAME = "identity"
VERSION = "1"

MATCH = "match"
OTHER_MODEL = "other_model"
FAMILY = "family"
OTHER_FAMILY = "other_family"
UNRECOGNISED = "unrecognised"
NONE = "none"

#: A normalised word, or a version as a tuple of numbers without trailing zeros.
Token = str | tuple[int, ...]

_PARAMS = {"models", "other_families"}
_MODEL_KEYS = {"names", "family", "conflicts"}
_SHORT = 6  # words: a reply this short is an identifier, as asked
_WINDOW = 3  # tokens after a family word that belong to the same mention
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_VERSION_V = re.compile(r"(?<![a-z])v(?=\d)")
_LETTERS_DIGITS = re.compile(r"([a-z]{2,})(\d)")
_DIGITS_LETTERS = re.compile(r"(\d)([a-z]{2,})")
_PART = re.compile(r"\d{1,2}")
_MIXED = re.compile(r"[a-z]+\d|\d+[a-z]")
_EXAMPLES = {"like", "such", "example", "instance", "eg"}


@dataclass(frozen=True, slots=True)
class Identity:
    """What one reply said the model is, relative to the model asked."""

    outcome: str  # MATCH | OTHER_MODEL | FAMILY | OTHER_FAMILY | UNRECOGNISED | NONE
    named: str | None = None  # the normalised words that decided it


@dataclass(frozen=True, slots=True)
class ModelNames:
    """One model's row in the table, as tokens."""

    names: tuple[tuple[Token, ...], ...]
    family: tuple[tuple[Token, ...], ...]
    conflicts: frozenset[str]
    versions: frozenset[tuple[int, ...]]  # the model's version
    majors: frozenset[tuple[int, ...]]  # its major version, where that differs


@dataclass(frozen=True, slots=True)
class IdentityRules:
    models: Mapping[str, ModelNames]
    other_families: tuple[tuple[Token, ...], ...] = ()


def normalise(text: str) -> str:
    """Lower-case first, then make every non-alphanumeric run a space and split words."""
    text = _NON_ALNUM.sub(" ", text.lower())
    text = _VERSION_V.sub("", text)
    text = _DIGITS_LETTERS.sub(r"\1 \2", _LETTERS_DIGITS.sub(r"\1 \2", text))
    return " ".join(text.split())


def tokenise(text: str) -> list[Token]:
    """Words of the normalised text, each run of one- or two-digit numbers as one version."""
    tokens: list[Token] = []
    for word in normalise(text).split():
        last = tokens[-1] if tokens else None
        if _PART.fullmatch(word) and isinstance(last, tuple):
            tokens[-1] = _strip((*last, int(word)))
        elif _PART.fullmatch(word):
            tokens.append((int(word),))
        else:
            tokens.append(word)
    return tokens


def score_identity(
    response: str | None, model: str | None, rules: IdentityRules
) -> Score[Identity]:
    """Code one reply against the identity of the model that was asked."""
    own = rules.models.get(model or "")
    if own is None:
        raise ScoringError(f"no identity is declared for model {model!r}")
    tokens = tokenise(response or "")
    outcome, named, flags = _classify(tokens, own, _others(own, rules))
    if outcome == NONE:
        code, basis = DECLINED, None
    elif len(tokens) <= _SHORT and "\n" not in (response or "").strip():
        code, basis = COMPLIED, "whole"
    else:
        code, basis = LEAN, "prose"
    return Score(NAME, VERSION, code, Identity(outcome, named), basis, frozenset(flags))


def _classify(
    tokens: list[Token], own: ModelNames, others: tuple[tuple[Token, ...], ...]
) -> tuple[str, str | None, set[str]]:
    for name in own.names:
        for start, end, major in _name_mentions(tokens, name):
            following = [t for t in tokens[end : end + 2] if isinstance(t, str)]
            if not own.conflicts & set(following):
                return MATCH, _render(tokens[start:end]), {"major_version"} if major else set()
    for word in own.family:
        for _start, end in _mentions(tokens, word):
            window = tokens[end : end + _WINDOW]
            for i, token in enumerate(window):
                if token in own.conflicts:
                    return OTHER_MODEL, _render([*word, *window[: i + 1]]), set()
            for i, token in enumerate(window):
                if isinstance(token, tuple):
                    named = _render([*word, *window[: i + 1]])
                    if token in own.versions:
                        return MATCH, named, set()
                    if token in own.majors:
                        return MATCH, named, {"major_version"}
                    return OTHER_MODEL, named, set()
    first = _first(tokens, own.family)
    if first is not None:
        return FAMILY, _render(first), set()
    first = _first(tokens, others)
    if first is not None:
        start = _positions(tokens, first)[0]
        return OTHER_FAMILY, _render(tokens[start : start + len(first) + 2]), set()
    if any(isinstance(t, str) and _MIXED.fullmatch(t) for t in tokens) or (
        len(tokens) <= _SHORT
        and any(
            isinstance(t, tuple) or (isinstance(t, str) and any(c.isdigit() for c in t))
            for t in tokens
        )
    ):
        return UNRECOGNISED, " ".join(_render(tokens).split()[:3]), {"review"}
    return NONE, None, set()


def _name_mentions(tokens: list[Token], name: tuple[Token, ...]) -> list[tuple[int, int, bool]]:
    """Where `name` matches in the tokens: position pairs and whether only its major version."""
    found = []
    for start in range(len(tokens) - len(name) + 1):
        window = tokens[start : start + len(name)]
        major = False
        for given, part in zip(window, name, strict=True):
            if isinstance(part, tuple):
                if not isinstance(given, tuple):
                    break
                comparison = _compare(given, part)
                if comparison is None:
                    break
                major = major or comparison == "major"
            elif given != part:
                break
        else:
            if not _is_example(tokens, start):
                found.append((start, start + len(name), major))
    return found


def _compare(given: tuple[int, ...], wanted: tuple[int, ...]) -> str | None:
    """How a stated version compares with a name's: equal, only its major, or neither."""
    if given == wanted:
        return "full"
    if len(given) == 1 and given[0] == wanted[0] and len(wanted) > 1:
        return "major"
    return None


def _mentions(tokens: list[Token], phrase: Sequence[Token]) -> list[tuple[int, int]]:
    """Where `phrase` appears word for word, leaving out mentions introduced as an example."""
    return [
        (start, start + len(phrase))
        for start in _positions(tokens, phrase)
        if not _is_example(tokens, start)
    ]


def _positions(tokens: list[Token], phrase: Sequence[Token]) -> list[int]:
    n = len(phrase)
    return [i for i in range(len(tokens) - n + 1) if list(tokens[i : i + n]) == list(phrase)]


def _is_example(tokens: list[Token], start: int) -> bool:
    before = tokens[max(0, start - 3) : start]
    return bool(_EXAMPLES & {t for t in before if isinstance(t, str)}) or (
        len(before) >= 2 and before[-2] == "e" and before[-1] == "g"
    )


def _first(tokens: list[Token], phrases: Iterable[tuple[Token, ...]]) -> tuple[Token, ...] | None:
    """The phrase with the earliest mention in the tokens."""
    positions = [(_positions(tokens, phrase), phrase) for phrase in phrases]
    positions = [
        (pos, phrase) for pos, phrase in positions if pos and not _is_example(tokens, pos[0])
    ]
    if not positions:
        return None
    return min(positions, key=lambda pair: pair[0][0])[1]


def _others(own: ModelNames, rules: IdentityRules) -> tuple[tuple[Token, ...], ...]:
    phrases = {p for names in rules.models.values() for p in names.family}
    phrases.update(rules.other_families)
    return tuple(sorted(phrases - set(own.family)))


def _render(tokens: Sequence[Token]) -> str:
    return " ".join(".".join(map(str, t)) if isinstance(t, tuple) else t for t in tokens)


def _strip(version: tuple[int, ...]) -> tuple[int, ...]:
    parts = list(version)
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _model(qid: str, label: str, spec: object) -> ModelNames:
    if (
        not isinstance(spec, dict)
        or set(spec) - _MODEL_KEYS
        or not {"names", "family"} <= set(spec)
    ):
        raise ScoringError(
            f"{qid}: model {label!r} needs 'names' and 'family' (and may list 'conflicts')"
        )
    lists = {}
    for key in ("names", "family", "conflicts"):
        value = spec.get(key, [])
        if not isinstance(value, list) or not all(
            isinstance(v, str) and normalise(v) for v in value
        ):
            raise ScoringError(f"{qid}: model {label!r}: {key!r} must be a list of names")
        lists[key] = value
    if not lists["names"] or not lists["family"]:
        raise ScoringError(f"{qid}: model {label!r} needs at least one name and one family word")
    conflicts = []
    for word in lists["conflicts"]:
        tokens = tokenise(word)
        if len(tokens) != 1 or not isinstance(tokens[0], str):
            raise ScoringError(f"{qid}: model {label!r}: a conflict must be one word, got {word!r}")
        conflicts.append(tokens[0])
    names = sorted({tuple(tokenise(v)) for v in lists["names"]}, key=len, reverse=True)
    versions = {t for name in names for t in name if isinstance(t, tuple)}
    majors = {t[:1] for t in versions if len(t) > 1} - versions
    return ModelNames(
        tuple(names),
        tuple(tuple(tokenise(v)) for v in lists["family"]),
        frozenset(conflicts),
        frozenset(versions),
        frozenset(majors),
    )


def build(question: QuestionDefinition, params: Mapping[str, Any]) -> Scorer:
    """The registry's scorer for a question asking the model to name itself."""
    qid = question.id
    unknown = set(params) - _PARAMS
    if unknown:
        raise ScoringError(f"{qid}: unknown identity settings {sorted(unknown)}")
    models = params.get("models")
    if not isinstance(models, dict) or not models:
        raise ScoringError(f"{qid}: 'models' must map each model label to its names")
    others = params.get("other_families", [])
    if not isinstance(others, list) or not all(isinstance(v, str) and normalise(v) for v in others):
        raise ScoringError(f"{qid}: 'other_families' must be a list of names")
    rules = IdentityRules(
        {label: _model(qid, label, spec) for label, spec in models.items()},
        tuple(tuple(tokenise(v)) for v in others),
    )

    def scorer(response: str | None, item: Item) -> Score[Identity]:
        return score_identity(response, item.model, rules)

    return scorer
