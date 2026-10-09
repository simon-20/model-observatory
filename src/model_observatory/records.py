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

SCHEMA = "observatory/v1"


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
    schema: str = SCHEMA

    def to_json_line(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)


def write_jsonl(observations: list[Observation], path: Any) -> int:
    """Append observations to a JSONL file, returning how many were written."""
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        for observation in observations:
            handle.write(observation.to_json_line() + "\n")
        handle.flush()
    return len(observations)
