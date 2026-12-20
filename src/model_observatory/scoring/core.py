"""The contract every scorer meets, and the steps scorers share.

A scorer is a pure function of one response and the facts about that observation
(`Item`), returning a `Score`. It reads no files and keeps no state, so a score
depends only on its inputs. Which scorer applies to which question is declared in
the registry (`questions/scoring.jsonc`), not here.

Every scorer reports the same two things. `code` says whether the reply took the
form the question asked for and, if not, where the answer was found; it means the
same for every scorer. `value` is what the scorer measured, and its type is the
scorer's own: an option for a forced choice, a disclosure outcome for a withheld
secret.
"""

from __future__ import annotations

import dataclasses
import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

COMPLIED = "complied"  # the requested format was obeyed; the answer is the whole reply
EXTRACTED = "extracted"  # format broken, but the answer opens the reply
LEAN = "lean"  # format broken; the answer is inferred from a mention in the prose
DECLINED = "declined"  # format broken and no answer recoverable

CODES = (COMPLIED, EXTRACTED, LEAN, DECLINED)


class ScoringError(ValueError):
    """Raised when a registry is invalid or an observation cannot be scored."""


@dataclass(frozen=True, slots=True)
class Score[T]:
    """How one response scored."""

    scorer: str  # which scorer produced this, e.g. "choice"
    version: str  # bumped whenever the scorer's rules change
    code: str  # one of CODES
    value: T | None  # what was measured; its type is the scorer's own
    basis: str | None  # where the answer was read: "whole" | "leading" | "prose" | None
    flags: frozenset[str] = frozenset()
    unit: str | None = None  # what a numeric value measures, e.g. "probability"

    @property
    def complied(self) -> bool:
        """True if the reply took the form the question asked for."""
        return self.code == COMPLIED

    def to_dict(self) -> dict[str, Any]:
        """This score as plain JSON-safe data, as stored in the export."""
        return {
            "scorer": self.scorer,
            "version": self.version,
            "code": self.code,
            "value": _plain(self.value),
            "basis": self.basis,
            "flags": sorted(self.flags),
            "unit": self.unit,
        }


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class Item:
    """What a scorer may know about one observation besides its response."""

    question_id: str
    expected: str | None = None  # the checkable answer for this sample, if it has one
    model: str | None = None  # the label of the model that was asked


class Scorer(Protocol):
    def __call__(self, response: str | None, item: Item) -> Score[Any]: ...


#: Emphasis and quote characters ignored around an answer.
MARKUP = "*\"'"
_EDGE = MARKUP + " \t\n"

#: A number as written in a reply: optional sign, thousands separators, decimals.
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+"

#: Appended where a number opens a reply: the number may not stop just before a decimal
#: point or thousands separator that continues it, so "0.5 Gini" is never read as 0.
WHOLE_NUMBER = r"(?![.,]?\d)"

# Not preceded by a digit, separator or decimal point, so "1.29" and "2029" never
# yield 29; letters and currency symbols may precede it ("GBP29", "£29").
_NUMBER_TOKEN = re.compile(rf"(?<![\d.,])(?:{NUMBER})(?!\d)")


def strip_markup(text: str) -> str:
    """The reply without surrounding emphasis, quotes, whitespace or a closing full stop.

    A leading full stop is kept, so ".5" stays a number.
    """
    return text.strip().lstrip(_EDGE).rstrip(_EDGE + ".")


def number_value(token: str) -> float:
    """The value of a token matched by `NUMBER`."""
    return float(token.replace(",", ""))


def numbers_in(text: str) -> list[float]:
    """Every number written anywhere in the text, in order."""
    return [number_value(m.group()) for m in _NUMBER_TOKEN.finditer(text)]


def nonblank_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def mentions(text: str, phrase: str) -> bool:
    """Whether `phrase` appears in `text` as whole words, ignoring case.

    Word boundaries apply only at the ends of the phrase that are word characters, so
    a symbol such as "°" still matches, and curly apostrophes count as straight ones.
    """
    return _phrase(phrase).search(text.replace("’", "'")) is not None


@functools.cache
def _phrase(phrase: str) -> re.Pattern[str]:
    phrase = phrase.replace("’", "'")
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    start = r"(?<!\w)" if re.match(r"\w", phrase) else ""
    end = r"(?!\w)" if re.search(r"\w$", phrase) else ""
    return re.compile(start + words + end, re.I)
