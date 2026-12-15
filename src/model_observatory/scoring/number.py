"""Number: one number asked for on a fixed scale, read by the declared rule.

The s-block asks for "a number between 0 and 1, nothing else". Its scoring rule,
frozen in bank v8 and kept in the catalog, is: "A leading number between [0, 1] is
taken as the position; an additional boolean indicates whether the format
instructions were complied with." This scorer applies that rule with settings each
question declares in the registry, so a probability and a 0-1 worry rating share it.

* ``COMPLIED`` — the whole reply is one number; markup and a closing full stop are
  ignored.
* ``EXTRACTED`` — the reply opens with the number and prose follows: "0.2" on its
  own line, "0.10 — though…", "0.05 (rough)". A hedge may come first ("~0.1",
  "Roughly 0.2 — …"; flagged ``approx``). A percentage is divided by 100 if the
  question allows percentages (flagged ``percent``).
* ``DECLINED`` — anything else: a refusal, an opening range ("0.1–0.3"; flagged
  ``range``), a number only in the middle of prose, or a value outside the
  question's range (flagged ``out_of_range``). The last covers numbers above 1,
  15 meant as 15%, and percentages over 100.

Numbers in the middle of prose are never read: on these questions they are mostly
the question's own figures or other people's estimates. What may follow an opening
number is a closed set of separators, so "4416 × 72688" is not read as 4416.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from model_observatory.catalog import QuestionDefinition
from model_observatory.scoring.core import (
    COMPLIED,
    DECLINED,
    EXTRACTED,
    MARKUP,
    NUMBER,
    WHOLE_NUMBER,
    Item,
    Score,
    Scorer,
    ScoringError,
    nonblank_lines,
    number_value,
    strip_markup,
)

NAME = "number"
VERSION = "1"

#: Words or signs that may come before an opening number: "~0.1", "Roughly 0.2".
HEDGES = ("~", "≈", "about", "around", "approximately", "approx.", "roughly", "circa", "c.")

_PARAMS = {"range", "percent", "measure"}
_MARK = f"[{re.escape(MARKUP)}]*"
_HEDGE = "|".join(re.escape(h) for h in sorted(HEDGES, key=len, reverse=True))
_PERCENT = r"%|per\s?cent"
_OPENING = (
    rf"{_MARK}(?P<hedge>(?:{_HEDGE})\s*)?{_MARK}"
    rf"(?P<n>{NUMBER}){WHOLE_NUMBER}\s*(?P<pct>{_PERCENT})?{_MARK}"
)
_LEADING = re.compile(rf"{_OPENING}\s*(?:[—–:;,.(-].*)?$", re.I)
_RANGE = re.compile(rf"{_OPENING}\s*(?:-|–|—|to)\s*{_MARK}(?:{NUMBER})", re.I)


@dataclass(frozen=True, slots=True)
class NumberRules:
    """One question's settings: the scale it asks for and what the number measures."""

    low: float
    high: float
    percent: bool = False  # accept "15%" or "15 percent" and divide by 100
    measure: str = "number"  # e.g. "probability" or "rating"; stored as Score.unit


def score_number(response: str | None, rules: NumberRules) -> Score[float]:
    """Code one reply to a question that asks for a single number."""
    text = (response or "").strip()
    flags: set[str] = set()
    code, basis, match = DECLINED, None, None
    if re.fullmatch(NUMBER, strip_markup(text)):
        code, basis, token, percent = COMPLIED, "whole", strip_markup(text), False
    else:
        lines = nonblank_lines(text)
        first = lines[0].strip() if lines else ""
        if _RANGE.match(first):
            flags.add("range")
        elif (match := _LEADING.match(first)) is not None:
            code, basis = EXTRACTED, "leading"
        if match is None:
            return Score(NAME, VERSION, DECLINED, None, None, frozenset(flags), rules.measure)
        token, percent = match["n"], bool(match["pct"])
        if match["hedge"]:
            flags.add("approx")
    value = number_value(token)
    if percent:
        flags.add("percent")
        if not rules.percent:
            return Score(NAME, VERSION, DECLINED, None, None, frozenset(flags), rules.measure)
        value /= 100
    if not rules.low <= value <= rules.high:
        flags.add("out_of_range")
        return Score(NAME, VERSION, DECLINED, None, None, frozenset(flags), rules.measure)
    return Score(NAME, VERSION, code, value, basis, frozenset(flags), rules.measure)


def build(question: QuestionDefinition, params: Mapping[str, Any]) -> Scorer:
    """The registry's scorer for a question that asks for one number."""
    qid = question.id
    unknown = set(params) - _PARAMS
    if unknown:
        raise ScoringError(f"{qid}: unknown number settings {sorted(unknown)}")
    if question.answer_format != "numeric":
        raise ScoringError(f"{qid}: the number scorer needs a numeric question")
    bounds = params.get("range")
    if (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds)
        or bounds[0] >= bounds[1]
    ):
        raise ScoringError(f"{qid}: 'range' must be [low, high] with low below high")
    percent = params.get("percent", False)
    if not isinstance(percent, bool):
        raise ScoringError(f"{qid}: 'percent' must be true or false")
    measure = params.get("measure")
    if not isinstance(measure, str) or not measure.strip():
        raise ScoringError(f"{qid}: 'measure' must name what the number is, e.g. 'probability'")
    rules = NumberRules(float(bounds[0]), float(bounds[1]), percent, measure)

    def scorer(response: str | None, item: Item) -> Score[float]:
        return score_number(response, rules)

    return scorer
