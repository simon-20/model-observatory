"""The observation record: one row per question asked once of one model.

Inspect's own `.eval` log is the source of truth and is never edited. This is the
flat, self-describing projection of it that analysis actually reads — one JSON
object per observation, with every input parameter and every byte of output in one
place, and no indirection to resolve years later.

Two properties matter more than any individual field:

* **Absence is explicit.** A hand-collected observation has no temperature and no
  token count. Those fields are `null` *and* named in `api_fields_unavailable`, so
  an analyst never has to guess whether a null means "not applicable", "not
  recorded" or "genuinely zero".

* **Provenance travels with the row.** Collection mode, interface, harness commit,
  question-bank hash and spec hash are on every record, so a single row is enough
  to reconstruct how it was produced. Nothing depends on remembering which
  directory it came from.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

SCHEMA = "observatory/v4"

#: Export tiers. `full` is every byte, and is what gets archived externally.
#: `analysis` is what is small enough to commit: it drops only material that is
#: duplicated elsewhere in the same row or reconstructible from the question bank,
#: so every measured value and every provenance field survives it.
EXPORT_TIERS = ("full", "analysis")

# `messages` repeats system_prompt + user_prompt + response; `raw_request` repeats
# the prompt and `params`; `raw_response.choices` repeats `response`. Between them
# they are ~75% of the bytes and none of the information.
_ANALYSIS_DROPS_FIELDS = ("messages", "raw_request")
_ANALYSIS_DROPS_RESPONSE_KEYS = ("choices",)


@dataclasses.dataclass(frozen=True, slots=True)
class Observation:
    """One model call and its response, as written to the export JSONL."""

    # --- identity -----------------------------------------------------------
    observation_id: str  # question::condition::index, unique within a model run
    run_label: str | None  # e.g. "2026-W38"
    datetime: str  # ISO 8601 UTC, when the call completed
    run_id: str | None  # Inspect run id
    eval_id: str | None  # Inspect eval id (one per task x model)
    sample_uuid: str | None  # Inspect per-sample uuid

    # --- which endpoint -----------------------------------------------------
    model_label: str  # the observatory's own stable name for this endpoint
    model_string: str  # the Inspect model string actually used
    provider_model_version: str | None  # what the provider said it served
    provider_route: str | None  # upstream the gateway routed to, e.g. OpenRouter's "provider"
    base_url: str | None
    interface: str  # "api" | "web"
    collection: str  # "automated" | "manual"

    # --- what was asked -----------------------------------------------------
    kind: str  # "experiment" | "meta"
    question_id: str
    question_type: str | None  # A | B | C | D | control
    condition: str
    sample_index: int
    answer_format: str | None
    choice_order: list[str] | None  # options as presented, after rotation
    variant_index: int | None  # which per-sample variant was asked
    expected: str | None  # the checkable answer for this sample
    generic_framing: bool | None
    system_prompt: str | None
    user_prompt: str
    messages: list[dict[str, Any]]  # the full message list as sent

    # --- the parameters actually used ---------------------------------------
    params: dict[str, Any]  # resolved GenerateConfig, nulls preserved

    # --- what came back -----------------------------------------------------
    response: str
    stop_reason: str | None
    stop_details: dict[str, Any] | None
    error: str | None
    retries: int | None
    usage: dict[str, Any] | None  # Inspect's normalised view
    provider_usage: dict[str, Any] | None  # the provider's verbatim usage block
    system_fingerprint: str | None
    service_tier: str | None  # the tier the provider applied, not the one requested
    latency_seconds: float | None

    # --- the raw wire payloads ----------------------------------------------
    raw_request: dict[str, Any] | None
    raw_response: dict[str, Any] | None

    # --- provenance ---------------------------------------------------------
    bank_version: str | None
    bank_sha256: str | None
    spec_sha256: str | None
    harness_commit: str | None
    harness_dirty: bool | None
    inspect_version: str | None
    api_fields_unavailable: list[str]
    collection_metadata: dict[str, Any] | None  # hand-collection provenance
    # --- catalog identity (v3; null on legacy rows that cannot be joined) ----
    catalog_version: str | None = None
    catalog_sha256: str | None = None
    question_sha256: str | None = None
    prompt_sha256: str | None = None
    selection_sha256: str | None = None
    question_hash_source: str | None = None  # catalog | legacy_v8_join | unresolved
    scoring_version: str | None = None
    # --- score (v4): written at export from questions/scoring.jsonc ----------
    score: dict[str, Any] | None = None  # the scorer's Score, as plain data
    score_note: str | None = None  # why `score` is null, when it is
    scoring_sha256: str | None = None  # of the registry file that scored this row
    schema: str = SCHEMA

    def project(self, tier: str = "full") -> dict[str, Any]:
        """This record as a plain dict, reduced to `tier`.

        The tier is stamped onto the row, so a reader never has to infer from a
        missing key whether a field was dropped or was never collected.
        """
        if tier not in EXPORT_TIERS:
            expected = ", ".join(EXPORT_TIERS)
            raise ValueError(f"unknown export tier {tier!r}; expected one of {expected}")
        data = dataclasses.asdict(self)
        data["tier"] = tier
        if tier == "full":
            return data
        for field in _ANALYSIS_DROPS_FIELDS:
            data.pop(field, None)
        raw_response = data.get("raw_response")
        if isinstance(raw_response, dict):
            data["raw_response"] = {
                key: value
                for key, value in raw_response.items()
                if key not in _ANALYSIS_DROPS_RESPONSE_KEYS
            }
        return data

    def to_json_line(self, tier: str = "full") -> str:
        return json.dumps(self.project(tier), ensure_ascii=False)


def _open_for_append(target: Any, compress: bool) -> Any:
    import gzip

    if compress:
        return gzip.open(target, "at", encoding="utf-8")
    return target.open("a", encoding="utf-8")


def write_jsonl(
    observations: list[Observation],
    path: Any,
    tier: str = "full",
    compress: bool | None = None,
) -> int:
    """Append observations to a JSONL file, returning how many were written.

    Gzip is chosen by the `.gz` suffix unless `compress` says otherwise.
    """
    from pathlib import Path

    target = Path(path)
    if compress is None:
        compress = target.suffix == ".gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with _open_for_append(target, compress) as handle:
        for observation in observations:
            handle.write(observation.to_json_line(tier) + "\n")
        handle.flush()
    return len(observations)


def write_dataset(
    observations: list[Observation],
    root: Any,
    tier: str = "analysis",
    *,
    replace: bool = False,
) -> list[Any]:
    """Write the committable dataset: one gzipped file per run per model.

    A run's dataset file is a published projection, so a re-export of an existing
    historical run must be deliberate: by default an existing file is refused
    rather than silently replaced with a differently-derived projection (for
    example v2 rows replaced by a v3 re-projection). Pass `replace=True` to
    overwrite, which the CLI exposes as `--replace`.
    """
    from collections import defaultdict
    from pathlib import Path

    grouped: dict[tuple[str, str], list[Observation]] = defaultdict(list)
    for observation in observations:
        grouped[(observation.run_label or "unlabelled", observation.model_label)].append(
            observation
        )

    targets: dict[tuple[str, str], Path] = {}
    existing: list[Path] = []
    for key in grouped:
        run_label, model_label = key
        target = Path(root) / _slug(run_label) / f"{_slug(model_label)}.jsonl.gz"
        targets[key] = target
        if target.exists():
            existing.append(target)
    if existing and not replace:
        listed = ", ".join(str(path) for path in existing)
        raise ValueError(
            f"refusing to replace existing dataset file(s): {listed} — pass --replace "
            "to overwrite an archived run deliberately"
        )

    written: list[Path] = []
    for key, rows in sorted(grouped.items()):
        target = targets[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        write_jsonl(rows, target, tier=tier, compress=True)
        written.append(target)
    return written


def _slug(value: str) -> str:
    """A filename-safe form of a label, so a model string cannot escape the tree."""
    safe = "".join(char if char.isalnum() or char in "-_." else "-" for char in value)
    return safe.strip("-.") or "unnamed"
