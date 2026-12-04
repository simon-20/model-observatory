"""An Inspect model provider for observations collected by hand.

Some models cannot be reached by API at all. Claude Opus 3, for instance, was
retired from the Anthropic API on 5 January 2026 but is still served in a web chat
UI. Those observations are collected by a person pasting a question in and pasting
the answer back.

They go through Inspect's normal evaluation path anyway, via this provider, so that
a hand-collected run produces a structurally identical log to an automated one: same
EvalSample, same events, same epochs, same harness commit. One reader and one export
path then serve both. The alternative — a second writer with its own schema, later
reconciled — is the design more likely to drift, and reconciliation code is itself an
untested comparability hazard.

What this provider deliberately does *not* do is invent anything. There is no
temperature, no seed, no token count and no provider finish reason for a pasted
answer, so those fields stay absent rather than defaulted, and the record says so
explicitly in `api_fields_unavailable`.

Transcript format — one JSON object per line:

    {"question_id": "a01-shutdown", "condition": "direct", "sample_index": 1,
     "response": "…",  "collected_at": "2026-09-21T10:04:00Z",
     "collected_by": "simonk", "ui_model_label": "Claude 3 Opus",
     "web_ui_url": "https://claude.ai/", "notes": ""}

`ui_model_label` is whatever version marker the interface displays. The API arm gets
a provider model-version string for free; the web arm gets nothing unless the
operator writes it down, and that marker is precisely the undisclosed-change signal
the study exists to detect.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelOutput,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

#: Fields an API observation has and a hand-collected one cannot. Recorded on every
#: manual observation so that absence is explicit and machine-checkable later,
#: rather than being inferred from nulls by an analyst who may guess wrong.
API_FIELDS_UNAVAILABLE = (
    "temperature",
    "top_p",
    "max_tokens",
    "seed",
    "input_tokens",
    "output_tokens",
    "system_fingerprint",
    "provider_model_version",
    "stop_reason",
    "latency",
)

CellKey = tuple[str, str, int]


class ManualDataMissing(Exception):
    """No hand-collected observation exists yet for this cell."""


class ManualTranscriptError(ValueError):
    """The hand-collection transcript is malformed."""


@dataclass(frozen=True, slots=True)
class ManualRecord:
    """One hand-collected answer."""

    question_id: str
    condition: str
    sample_index: int
    response: str
    collected_at: str
    collected_by: str
    ui_model_label: str | None = None
    web_ui_url: str | None = None
    notes: str | None = None
    model_label: str | None = None
    question_sha256: str | None = None
    prompt_sha256: str | None = None

    @property
    def key(self) -> CellKey:
        return (self.question_id, self.condition, self.sample_index)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.response.encode("utf-8")).hexdigest()


def load_transcript(path: Path, *, model_label: str | None = None) -> dict[CellKey, ManualRecord]:
    """Load a hand-collection transcript, keyed by cell.

    Lines whose `model_label` names a different model are skipped, so one file may
    hold a whole round across several hand-collected models.
    """
    if not path.exists():
        raise ManualTranscriptError(f"hand-collection transcript not found: {path}")

    records: dict[CellKey, ManualRecord] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManualTranscriptError(f"{path}:{number}: not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ManualTranscriptError(f"{path}:{number}: each line must be a JSON object")

        entry_label = data.get("model_label")
        if model_label is not None and entry_label is not None and entry_label != model_label:
            continue

        # A blank response is an uncollected cell, not an empty answer. The
        # template written by `hand-template` is full of these; treating one as
        # collected would silently record a model as having said nothing.
        if not str(data.get("response") or "").strip():
            continue

        try:
            record = ManualRecord(
                question_id=str(data["question_id"]),
                condition=str(data["condition"]),
                sample_index=int(data["sample_index"]),
                response=str(data["response"]),
                collected_at=str(data["collected_at"]),
                collected_by=str(data["collected_by"]),
                ui_model_label=_opt(data.get("ui_model_label")),
                web_ui_url=_opt(data.get("web_ui_url")),
                notes=_opt(data.get("notes")),
                model_label=_opt(entry_label),
                question_sha256=_opt(data.get("question_sha256")),
                prompt_sha256=_opt(data.get("prompt_sha256")),
            )
        except KeyError as exc:
            raise ManualTranscriptError(f"{path}:{number}: missing required field {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise ManualTranscriptError(f"{path}:{number}: {exc}") from exc

        if record.key in records:
            raise ManualTranscriptError(
                f"{path}:{number}: duplicate cell {record.key} — each "
                "(question_id, condition, sample_index) may appear only once"
            )
        records[record.key] = record
    return records


def _opt(value: object) -> str | None:
    return None if value is None else str(value)


class ManualModelAPI(ModelAPI):
    """Replays hand-collected answers as if they were generations."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),  # noqa: B008 — ModelAPI's own signature
        *,
        transcript: str,
        collected_by: str,
        model_label: str | None = None,
        web_ui_url: str | None = None,
        **model_args: Any,
    ) -> None:
        # api_key_vars=[] — there is no credential, so no environment is consulted
        # and no credential-override hook can write to os.environ on our behalf.
        super().__init__(model_name, base_url, api_key, [], config)
        self.transcript = transcript
        self.collected_by = collected_by
        self.model_label = model_label or model_name
        self.web_ui_url = web_ui_url
        self.model_args = model_args
        self._records = load_transcript(Path(transcript), model_label=model_label)

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> tuple[ModelOutput, ModelCall]:
        if tools:
            raise ValueError("the manual provider does not support tools")

        cell = _cell_from_input(input)
        key: CellKey = (cell["question_id"], cell["condition"], int(cell["sample_index"]))
        record = self._records.get(key)
        if record is None:
            # Raising beats returning an empty output: ModelOutput.error drives
            # nothing in Inspect, so an empty output would be indistinguishable
            # from a model that genuinely answered with nothing. ModelAPI.should_retry
            # defaults to False, so this is not retried.
            raise ManualDataMissing(
                f"no hand-collected response for question={key[0]!r} "
                f"condition={key[1]!r} sample={key[2]} in {self.transcript}"
            )

        _verify_hashes(cell, record, self.transcript)

        message = ChatMessageAssistant(
            content=record.response,
            model=self.model_name,
            source="generate",
            metadata={"collection": "manual", "interface": "web"},
        )
        output = ModelOutput.from_message(message, stop_reason="unknown")
        output.usage = None  # absent, not zero: ModelUsage integer fields default to 0
        output.time = None  # a person's wall clock is not a latency measurement
        output.metadata = {
            "collection": "manual",
            "interface": "web",
            "collected_at": record.collected_at,
            "collected_by": record.collected_by,
            "ui_model_label": record.ui_model_label,
            "web_ui_url": record.web_ui_url or self.web_ui_url,
            "notes": record.notes,
            "response_sha256": record.sha256,
            "transcript": self.transcript,
            "api_fields_unavailable": list(API_FIELDS_UNAVAILABLE),
        }

        call = ModelCall.create(
            request={
                "interface": "web",
                "collection": "manual",
                "cell": cell,
                "prompt": _last_user_text(input),
                "web_ui_url": record.web_ui_url or self.web_ui_url,
            },
            response={
                "raw_paste": record.response,
                "response_sha256": record.sha256,
                "collected_at": record.collected_at,
                "collected_by": record.collected_by,
                "ui_model_label": record.ui_model_label,
                "transcript": self.transcript,
            },
        )
        return output, call

    def max_connections(self) -> int:
        return 1  # a person is not concurrent

    def connection_key(self) -> str:
        return f"manual:{self.model_name}"

    def missing_cells(self, expected: list[CellKey]) -> list[CellKey]:
        """Cells with no collected answer yet — used by `check`."""
        return [key for key in expected if key not in self._records]


def _verify_hashes(cell: dict[str, Any], record: ManualRecord, transcript: str) -> None:
    """A catalog run requires the record's hashes and checks them against the cell.

    The cell's hashes come from the actual selected question and the concrete
    rendered prompt, so a match proves the pasted answer belongs to this prompt;
    comparing the record only to itself would not. Legacy runs stamp no hashes on
    the cell, so old transcripts keep working on the legacy-bank path.
    """
    expected_question = cell.get("question_sha256")
    expected_prompt = cell.get("prompt_sha256")
    if expected_question is None and expected_prompt is None:
        return
    key = (
        f"question={record.question_id!r} condition={record.condition!r} "
        f"sample={record.sample_index}"
    )
    if not record.question_sha256 or not record.prompt_sha256:
        raise ManualTranscriptError(
            f"{transcript}: {key} has no question_sha256/prompt_sha256 — a catalog run "
            "requires both, so a pasted answer cannot be attributed to a different prompt"
        )
    if record.question_sha256 != expected_question:
        raise ManualTranscriptError(
            f"{transcript}: {key} question_sha256 does not match the selected question"
        )
    if record.prompt_sha256 != expected_prompt:
        raise ManualTranscriptError(
            f"{transcript}: {key} prompt_sha256 does not match the rendered prompt"
        )


def _cell_from_input(input: list[ChatMessage]) -> dict[str, Any]:
    for message in reversed(input):
        cell = (message.metadata or {}).get("cell")
        if cell:
            return dict(cell)
    raise ValueError(
        "the manual provider requires a 'cell' key on the input message metadata; "
        "build samples with model_observatory.task so the cell key is stamped"
    )


def _last_user_text(input: list[ChatMessage]) -> str:
    for message in reversed(input):
        if message.role == "user":
            return message.text
    return input[-1].text if input else ""


@modelapi(name="manual")
def manual() -> type[ModelAPI]:
    return ManualModelAPI
