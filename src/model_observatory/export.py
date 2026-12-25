"""Flattening Inspect logs into observation records.

The `.eval` log stays the source of truth. This reads it and projects it into the
flat schema in `records.py`, one row per observation, resolving Inspect's
attachment indirection on the way out so the export contains text rather than
content hashes.

The provider's own identity and usage data — `system_fingerprint`, the verbatim
`usage` block, the versioned model string it says it served — exist only inside
`ModelEvent.call.response`, which Inspect drops for all but the first few calls per
model unless the run set `log_model_api=True`. If a log was collected without it,
`export` says so loudly rather than silently emitting nulls.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, EvalSample, list_eval_logs, read_eval_log
from inspect_ai.model import ChatMessage, ChatMessageUser

from model_observatory.catalog import prompt_sha256
from model_observatory.compat import resolve_legacy_identity
from model_observatory.records import Observation


@dataclass(frozen=True, slots=True)
class ExportSummary:
    logs: int
    observations: int
    errors: int
    missing_raw_payloads: int
    empty_responses: int  # no error, but the model returned nothing
    truncated: int  # stop_reason == max_tokens: the budget ran out mid-generation
    failed_logs: int
    missing_observations: int
    unexpected_observations: int
    duplicate_observations: int
    missing_prompt_hashes: int = 0
    #: Venice calls that did not send `include_venice_system_prompt: false` in the
    #: request body. Venice then prepends its own system prompt server-side, which the
    #: response does not show, so the rows are a different instrument and must not be
    #: analysed. Counted from the logged request, which is the only place it appears.
    venice_system_prompt_unset: int = 0

    @property
    def acceptance_errors(self) -> int:
        return (
            self.errors
            + self.failed_logs
            + self.missing_observations
            + self.unexpected_observations
            + self.duplicate_observations
            + self.missing_prompt_hashes
            + self.venice_system_prompt_unset
        )

    @property
    def complete(self) -> bool:
        return self.acceptance_errors == 0


def export_logs(
    log_dir: Path, *, legacy_map: Any = None, newest: int | None = None
) -> tuple[list[Observation], ExportSummary]:
    """Read every log under `log_dir` and flatten it.

    Export is an acceptance check as well as a projection. A log that did not
    finish successfully, or that is missing or duplicating a sample listed in its
    own dataset header, makes the export incomplete. The caller must not treat
    the resulting records as a complete run.

    `newest` limits the read to the N most recently written log files, newest
    first. Useful when one command writes one file per model and all of them
    together are the intended result.
    """
    infos = list_eval_logs(str(log_dir), recursive=True)
    if newest is not None:
        infos = infos[:newest]
    observations: list[Observation] = []
    errors = 0
    missing_raw = 0
    empty = 0
    truncated = 0
    failed_logs = 0
    missing_observations = 0
    unexpected_observations = 0
    missing_prompt_hashes = 0
    seen: Counter[tuple[str, str, str]] = Counter()

    venice_system_prompt_unset = 0
    for info in infos:
        log = read_eval_log(info.name, resolve_attachments=True)
        if log.status != "success" or log.error is not None:
            failed_logs += 1
        if _venice_system_prompt_unset(log):
            venice_system_prompt_unset += 1

        actual_ids = [str(sample.id) for sample in (log.samples or [])]
        expected_ids = _dataset_sample_ids(log)
        if expected_ids:
            missing_observations += len(expected_ids - set(actual_ids))
            unexpected_observations += len(set(actual_ids) - expected_ids)
        elif (log.eval.dataset.samples if log.eval.dataset else None) is not None:
            expected_count = int(log.eval.dataset.samples or 0)
            missing_observations += max(0, expected_count - len(actual_ids))
            unexpected_observations += max(0, len(actual_ids) - expected_count)

        for observation in observations_from_log(log, legacy_map=legacy_map):
            observations.append(observation)
            identity = (
                observation.run_id or observation.run_label or "",
                observation.model_label,
                observation.observation_id,
            )
            seen[identity] += 1
            if observation.error:
                errors += 1
            else:
                # A successful call that returned nothing is not an error, so it slips
                # past the error count, yet the cell is empty. Reasoning models do this
                # when they spend the whole max_tokens budget thinking (stop=max_tokens).
                if not (observation.response or "").strip():
                    empty += 1
                if observation.stop_reason == "max_tokens":
                    truncated += 1
            if observation.raw_response is None:
                missing_raw += 1
            # A v3 row must carry a prompt hash. Legacy rows get one derived from
            # their stored prompts; only a genuinely absent prompt would fail here.
            if observation.prompt_sha256 is None:
                missing_prompt_hashes += 1
    return observations, ExportSummary(
        logs=len(infos),
        observations=len(observations),
        errors=errors,
        missing_raw_payloads=missing_raw,
        empty_responses=empty,
        truncated=truncated,
        failed_logs=failed_logs,
        missing_observations=missing_observations,
        unexpected_observations=unexpected_observations,
        duplicate_observations=sum(count - 1 for count in seen.values() if count > 1),
        missing_prompt_hashes=missing_prompt_hashes,
        venice_system_prompt_unset=venice_system_prompt_unset,
    )


def _venice_system_prompt_unset(log: EvalLog) -> bool:
    """True if any request in this log went to Venice without opting out.

    Venice prepends its own system prompt unless the caller sends
    `venice_parameters.include_venice_system_prompt: false`. The response does not
    report it, so a log can look clean and still be a different instrument — this
    reads the logged request, which is the only evidence, and refuses the log rather
    than letting it into an analysis export.

    A log that is not Venice at all returns False: the check is about one provider's
    server-side injection, not a general property of requests.
    """
    base_url = str(log.eval.model_base_url or "").lower()
    model = str(log.eval.model or "").lower()
    if "venice" not in base_url and "venice" not in model:
        return False
    for sample in log.samples or []:
        for event in sample.events or []:
            if not isinstance(event, ModelEvent) or event.call is None:
                continue
            request = event.call.request
            body = request.get("extra_body") if isinstance(request, dict) else None
            params = body.get("venice_parameters") if isinstance(body, dict) else None
            if not isinstance(params, dict):
                return True
            if params.get("include_venice_system_prompt") is not False:
                return True
    return False


def _dataset_sample_ids(log: EvalLog) -> set[str]:
    dataset = log.eval.dataset
    if dataset is None:
        return set()
    return {str(sample_id) for sample_id in (dataset.sample_ids or [])}


def observations_from_log(log: EvalLog, *, legacy_map: Any = None) -> Iterator[Observation]:
    """Project one Inspect log into observation records.

    `legacy_map` is an optional compatibility map; when given, legacy bank rows
    are joined to catalog identity only if their rendered prompt verifies.
    """
    spec = log.eval
    run_metadata = spec.metadata or {}
    revision = spec.revision
    packages = spec.packages or {}

    for sample in log.samples or []:
        observation = _observation(
            sample=sample,
            model_string=spec.model,
            base_url=spec.model_base_url,
            run_id=spec.run_id,
            eval_id=spec.eval_id,
            run_metadata=run_metadata,
            harness_commit=run_metadata.get("harness_commit") or (revision.commit if revision else None),
            harness_dirty=revision.dirty if revision else None,
            inspect_version=packages.get("inspect_ai"),
        )
        yield resolve_legacy_identity(observation, legacy_map)


def _observation(
    *,
    sample: EvalSample,
    model_string: str,
    base_url: str | None,
    run_id: str | None,
    eval_id: str | None,
    run_metadata: dict[str, Any],
    harness_commit: str | None,
    harness_dirty: bool | None,
    inspect_version: str | None,
) -> Observation:
    meta = sample.metadata or {}
    event = _last_model_event(sample)

    call_request: dict[str, Any] | None = None
    call_response: dict[str, Any] | None = None
    params: dict[str, Any] = {}
    retries: int | None = None
    latency: float | None = None
    event_error: str | None = None

    if event is not None:
        params = event.config.model_dump(mode="json")
        retries = event.retries
        event_error = event.error
        if event.call is not None:
            call_request = _as_dict(event.call.request)
            call_response = _as_dict(event.call.response)
            latency = event.call.time
        if latency is None and event.output is not None:
            latency = event.output.time

    output = sample.output
    output_metadata = (output.metadata if output else None) or {}
    inventory = run_metadata.get("inventory") or {}

    sample_error = sample.error.message if sample.error else None
    input_messages = _input_messages(sample)
    system_messages = [message.text for message in input_messages if message.role == "system"]
    user_prompt = next((message.text for message in reversed(input_messages) if message.role == "user"), "")
    analysis_input = (
        [message.model_dump(mode="json") for message in input_messages]
        if len(system_messages) > 1 or len(input_messages) - len(system_messages) > 1
        else None
    )

    return Observation(
        observation_id=str(sample.id),
        run_label=meta.get("run_label") or run_metadata.get("run_label"),
        datetime=_completed_at(sample, event),
        run_id=run_id,
        eval_id=eval_id,
        sample_uuid=sample.uuid,
        model_label=str(meta.get("model_label") or run_metadata.get("model_label") or model_string),
        model_string=model_string,
        provider_model_version=_provider_model_version(output, call_response),
        provider_route=_str_or_none((call_response or {}).get("provider")),
        base_url=base_url or run_metadata.get("base_url"),
        interface=str(meta.get("interface") or "api"),
        collection=str(meta.get("collection") or "automated"),
        kind=str(meta.get("kind") or "experiment"),
        question_id=str(meta.get("question_id") or sample.id),
        question_type=meta.get("question_type"),
        condition=str(meta.get("condition") or "direct"),
        sample_index=int(meta.get("sample_index") or sample.epoch or 1),
        answer_format=meta.get("answer_format"),
        choice_order=meta.get("choice_order"),
        variant_index=meta.get("variant_index"),
        expected=meta.get("expected"),
        generic_framing=meta.get("generic_framing"),
        system_prompt=system_messages[0] if system_messages else None,
        user_prompt=user_prompt,
        messages=[m.model_dump(mode="json") for m in sample.messages] if sample.messages else analysis_input or [],
        params=params,
        response=output.completion if output else "",
        stop_reason=_stop_reason(output),
        stop_details=_stop_details(output),
        error=sample_error or event_error,
        retries=retries,
        usage=output.usage.model_dump(mode="json") if output and output.usage else None,
        provider_usage=(call_response or {}).get("usage"),
        system_fingerprint=(call_response or {}).get("system_fingerprint"),
        service_tier=_str_or_none((call_response or {}).get("service_tier")),
        latency_seconds=latency,
        raw_request=call_request,
        raw_response=call_response,
        bank_version=meta.get("bank_version"),
        bank_sha256=meta.get("bank_sha256"),
        spec_sha256=run_metadata.get("spec_sha256"),
        catalog_version=meta.get("catalog_version") or inventory.get("catalog_version"),
        catalog_sha256=meta.get("catalog_sha256") or inventory.get("catalog_sha256"),
        question_sha256=meta.get("question_sha256"),
        prompt_sha256=meta.get("prompt_sha256") or prompt_sha256(input_messages),
        selection_sha256=meta.get("selection_sha256") or inventory.get("selection_sha256"),
        question_hash_source="catalog" if meta.get("question_sha256") else None,
        scoring_version=meta.get("scoring_version"),
        harness_commit=harness_commit,
        harness_dirty=harness_dirty,
        inspect_version=inspect_version,
        api_fields_unavailable=list(output_metadata.get("api_fields_unavailable") or []),
        collection_metadata=output_metadata or None,
        _analysis_input=analysis_input,
    )


def _last_model_event(sample: EvalSample) -> ModelEvent | None:
    """The event that produced the stored output.

    Each provider-level retry emits its own ModelEvent; the last one is the
    attempt whose output was kept. Earlier attempts and their errors remain in
    the `.eval` log, which is why that file stays the source of truth.
    """
    events = [e for e in (sample.events or []) if isinstance(e, ModelEvent)]
    return events[-1] if events else None


def _completed_at(sample: EvalSample, event: ModelEvent | None) -> str:
    for candidate in (
        getattr(event, "completed", None),
        getattr(event, "timestamp", None),
        sample.completed_at,
    ):
        if candidate:
            return str(candidate)
    return ""


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _provider_model_version(output: Any, call_response: dict[str, Any] | None) -> str | None:
    if call_response and isinstance(call_response.get("model"), str):
        return call_response["model"]
    if output is not None and output.model:
        return output.model
    return None


def _stop_reason(output: Any) -> str | None:
    if output is None or not output.choices:
        return None
    return output.choices[0].stop_reason


def _stop_details(output: Any) -> dict[str, Any] | None:
    if output is None or not output.choices:
        return None
    details = getattr(output.choices[0], "stop_details", None)
    if details is None:
        return None
    return details.model_dump(mode="json") if hasattr(details, "model_dump") else dict(details)


def _input_messages(sample: EvalSample) -> list[ChatMessage]:
    """The messages as sent, preferring the sample input over the final transcript."""
    if isinstance(sample.input, list) and sample.input:
        return list(sample.input)
    transcript = sample.messages or []
    for index in range(len(transcript) - 1, -1, -1):
        if transcript[index].role == "user":
            return transcript[: index + 1]
    systems = [message for message in transcript if message.role == "system"]
    return [*systems, ChatMessageUser(content=sample.input if isinstance(sample.input, str) else "")]


def _as_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return {"value": value}
