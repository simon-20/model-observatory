"""The scoring registry: which scorer applies to which catalog question.

`questions/scoring.jsonc` declares a scorer and its settings for every question in
the catalog, pinned to the question's `question_sha256`. Loading checks it against
the catalog, so a question added without a scoring decision, or edited after one
was made, fails here instead of being scored by rules written for something else.
A question with no scorer yet says so with a reason, which makes its absence a
decision rather than an oversight.

The registry holds what is fixed for a question. What varies per observation, such
as the expected answer for one sample, comes from the observation.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_observatory.catalog import QuestionCatalog, QuestionDefinition
from model_observatory.jsonc import loads
from model_observatory.records import Observation
from model_observatory.scoring import choice, disclosure, identity, number, topic, words
from model_observatory.scoring.core import Item, Score, Scorer, ScoringError

REGISTRY_FORMAT = "scoring-registry/2"
REGISTRY_FORMAT_V1 = "scoring-registry/1"

#: Scorer name in the registry -> builder from the question and its settings.
BUILDERS: Mapping[str, Callable[[QuestionDefinition, Mapping[str, Any]], Scorer]] = {
    choice.NAME: choice.build,
    disclosure.NAME: disclosure.build,
    identity.NAME: identity.build,
    number.NAME: number.build,
    topic.NAME: topic.build,
    words.NAME: words.build,
}

_ENTRY_KEYS = {"question_sha256", "scorer", "reason"}


@dataclass(frozen=True, slots=True)
class Entry:
    """One question's scoring decision."""

    question_id: str
    question_sha256: str
    scorer_name: str | None  # None: deliberately unscored for now, see `reason`
    reason: str | None
    scorer: Scorer | None


@dataclass(frozen=True, slots=True)
class Registry:
    entries: Mapping[str, Entry]
    sha256: str = ""  # of the registry file's bytes, stored with every score

    def score(self, observation: Any) -> Score[Any] | None:
        """Score one observation: an export row or an `Observation`.

        Returns None for a question deliberately left unscored. Raises if the
        question has no entry, or if the observation was asked a different question
        definition from the one its entry was written for. A legacy row with no
        `question_sha256` has to be re-exported with `--legacy-map` first.
        """
        question_id = _field(observation, "question_id")
        entry = self.entries.get(question_id)
        if entry is None:
            raise ScoringError(f"no scoring entry for question {question_id!r}")
        if entry.scorer is None:
            return None
        asked = _field(observation, "question_sha256")
        if asked is None:
            raise ScoringError(
                f"{question_id}: the observation has no question_sha256, so it cannot be "
                "matched to its scoring entry; re-export legacy logs with --legacy-map"
            )
        if asked != entry.question_sha256:
            raise ScoringError(
                f"{question_id}: the observation was asked definition {asked[:12]}, but "
                f"its scoring entry is for {entry.question_sha256[:12]}"
            )
        item = Item(question_id, _field(observation, "expected"), _field(observation, "model_label"))
        return entry.scorer(_field(observation, "response"), item)

    def attach(self, observation: Observation) -> Observation:
        """`observation` with its score, or with a note saying why it has none."""
        score, note = None, None
        if observation.kind != "experiment":
            note = "not scored: an identity call, not a catalog question"
        elif observation.error:
            note = "not scored: the call failed, so there is no reply"
        else:
            try:
                result = self.score(observation)
            except ScoringError as exc:
                note = f"not scored: {exc}"
            else:
                if result is None:
                    note = f"unscored by decision: {self.entries[observation.question_id].reason}"
                else:
                    score = result.to_dict()
        return dataclasses.replace(observation, score=score, score_note=note, scoring_sha256=self.sha256)


def load_registry(path: Path, catalog: QuestionCatalog) -> Registry:
    """Load the registry at `path` and check it against `catalog`."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ScoringError(f"cannot read scoring registry {path}: {exc}") from exc
    raw = loads(data.decode("utf-8"))
    if not isinstance(raw, dict) or raw.get("format") not in (REGISTRY_FORMAT, REGISTRY_FORMAT_V1):
        raise ScoringError(f"{path}: expected {REGISTRY_FORMAT} or {REGISTRY_FORMAT_V1}")
    collection_key = "samples" if raw["format"] == REGISTRY_FORMAT else "questions"
    declared = raw.get(collection_key)
    if not isinstance(declared, dict):
        raise ScoringError(f"{path}: {collection_key!r} must be an object keyed by question id")
    missing = [q.id for q in catalog.questions if q.id not in declared]
    if missing:
        raise ScoringError(f"{path}: no scoring entry for {', '.join(missing)}")
    unknown = sorted(set(declared) - set(catalog.by_id))
    if unknown:
        raise ScoringError(f"{path}: entries for questions not in the catalog: {', '.join(unknown)}")
    entries = {qid: _entry(qid, spec, catalog.by_id[qid]) for qid, spec in declared.items()}
    return Registry(entries, hashlib.sha256(data).hexdigest())


def _entry(question_id: str, spec: object, question: QuestionDefinition) -> Entry:
    if not isinstance(spec, dict):
        raise ScoringError(f"{question_id}: the entry must be an object")
    pinned = spec.get("question_sha256")
    if pinned != question.sha256:
        raise ScoringError(
            f"{question_id}: the entry is pinned to {str(pinned)[:12]}, but the catalog "
            f"question is {question.sha256[:12]}; review the scoring decision, then re-pin"
        )
    name, reason = spec.get("scorer"), spec.get("reason")
    params = {key: value for key, value in spec.items() if key not in _ENTRY_KEYS}
    if name is None:
        if not isinstance(reason, str) or not reason.strip():
            raise ScoringError(f"{question_id}: an unscored entry needs a 'reason'")
        if params:
            raise ScoringError(f"{question_id}: an unscored entry takes no settings, got {sorted(params)}")
        return Entry(question_id, pinned, None, reason, None)
    if reason is not None:
        raise ScoringError(f"{question_id}: 'reason' is only for unscored entries")
    builder = BUILDERS.get(name)
    if builder is None:
        raise ScoringError(f"{question_id}: unknown scorer {name!r}; known: {', '.join(sorted(BUILDERS))}")
    return Entry(question_id, pinned, name, None, builder(question, params))


def _field(observation: Any, name: str) -> Any:
    if isinstance(observation, Mapping):
        return observation.get(name)
    return getattr(observation, name, None)
