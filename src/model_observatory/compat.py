"""Joining legacy bank rows to catalog question identity.

A legacy observation records the bank hash and question id, not a per-question
definition hash. It can still be joined to the catalog, but only where the join
is verifiable: the stored prompts must render identically from the catalog's v8
definition. When they do not, the row is preserved and marked `unresolved` rather
than guessed at.

The map is pinned data, generated from the catalog's v8 entries under the frozen
bank hash. It is deliberately small: a JSON object of bank hash -> id -> hash.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_observatory.catalog import prompt_sha256
from model_observatory.records import Observation


class CompatibilityError(ValueError):
    """Raised when a pinned compatibility map is malformed."""


@dataclass(frozen=True, slots=True)
class LegacyIdentity:
    """Catalog identity for one legacy (bank_hash, question_id) pair."""

    question_sha256: str
    #: Expected prompt hashes, keyed `condition::NNN`, for every rendered cell.
    prompts: Mapping[str, str]

    def prompt_for(self, condition: str, sample_index: int) -> str | None:
        return self.prompts.get(f"{condition}::{sample_index:03d}") or self.prompts.get(
            f"{condition}::*"
        )


def load_legacy_map(path: Path) -> dict[str, dict[str, LegacyIdentity]]:
    """Load a pinned `bank_sha256 -> question_id -> identity` map."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CompatibilityError(f"cannot read compatibility map {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CompatibilityError(f"could not parse compatibility map: {exc}") from exc
    if not isinstance(data, dict):
        raise CompatibilityError("compatibility map must be a JSON object")
    out: dict[str, dict[str, LegacyIdentity]] = {}
    for bank_hash, entries in data.items():
        if not isinstance(bank_hash, str) or not isinstance(entries, dict):
            raise CompatibilityError("compatibility map: every bank must map to an object")
        by_id: dict[str, LegacyIdentity] = {}
        for question_id, value in entries.items():
            if not isinstance(question_id, str) or not isinstance(value, dict):
                raise CompatibilityError("compatibility map: every entry must be an object")
            question_hash = value.get("question_sha256")
            prompts = value.get("prompts")
            if not isinstance(question_hash, str) or not isinstance(prompts, dict):
                raise CompatibilityError(
                    "compatibility map: each entry needs question_sha256 and prompts"
                )
            by_id[question_id] = LegacyIdentity(question_hash, dict(prompts))
        out[bank_hash] = by_id
    return out


def resolve_legacy_identity(
    observation: Observation, legacy_map: Mapping[str, Mapping[str, LegacyIdentity]] | None
) -> Observation:
    """Attach verified catalog identity to a legacy row, or mark it unresolved.

    A catalog row is already identified by the run itself and passes through. A
    legacy row with no map is left unresolved but usable by its bank identity.
    """
    if observation.question_sha256 is not None:
        return observation
    if legacy_map is None:
        return dataclasses.replace(observation, question_hash_source="unresolved")
    by_id = legacy_map.get(observation.bank_sha256 or "")
    identity = by_id.get(observation.question_id) if by_id else None
    if identity is None:
        return dataclasses.replace(observation, question_hash_source="unresolved")
    expected = identity.prompt_for(observation.condition, observation.sample_index)
    if expected is None or observation.prompt_sha256 != expected:
        return dataclasses.replace(observation, question_hash_source="unresolved")
    return dataclasses.replace(
        observation,
        question_sha256=identity.question_sha256,
        question_hash_source="legacy_v8_join",
    )


def write_legacy_map(path: Path, catalog: Any, bank_sha256: str, samples: int = 30) -> None:
    """Generate the pinned map from a loaded catalog's v8 definitions.

    Every cell's expected prompt hash is what a legacy row's stored prompts must
    reproduce before the join is accepted.
    """
    entries: dict[str, Any] = {}
    for question in catalog.questions:
        prompts: dict[str, str] = {}
        rotating = question.rotates_choices or bool(question.variants)
        for condition in question.conditions:
            if rotating:
                for index in range(1, samples + 1):
                    rendered = question.render(condition, index)
                    prompts[f"{condition}::{index:03d}"] = prompt_sha256(
                        question.system_prompt, rendered
                    )
            else:
                rendered = question.render(condition, 1)
                prompts[f"{condition}::*"] = prompt_sha256(question.system_prompt, rendered)
        entries[question.id] = {
            "question_sha256": question.sha256,
            "prompts": prompts,
        }
    path.write_text(json.dumps({bank_sha256: entries}, indent=2) + "\n", encoding="utf-8")
