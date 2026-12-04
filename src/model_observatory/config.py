"""Run specifications: the JSONC schema, loading, and validation.

A spec says *which models, which week, how many samples*. It points at a question
bank but does not contain one, because the spec changes and the bank must not.

Every model entry carries its own provider, endpoint and API key environment
variable, so one run can span providers and accounts. Models collected by hand
(a web chat UI, for a model retired from the API) are declared here too, with
`"collection": "manual"`, and are deliberately forbidden from carrying sampling
parameters: a hand-collected observation has no temperature, and recording one
would be a falsehood in a permanent record.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from model_observatory.conditions import CONDITION_NAMES
from model_observatory.jsonc import loads as loads_jsonc

DEFAULT_SYSTEM_PROMPT: str | None = None
MANUAL_PROVIDER = "manual"
OPENAI_COMPATIBLE_PROVIDER = "openai-api"
#: Marks the catalog-selection spec form. Legacy specs carry no `format`.
SPEC_FORMAT = "model-observatory/spec/2"

COLLECTIONS = ("automated", "manual")
INTERFACES = ("api", "web")

#: Generation parameters accepted in a `params` block. Each maps onto the Inspect
#: GenerateConfig field of the same name. Restricted deliberately: GenerateConfig
#: accepts 40 fields, most of which are silently dropped on an OpenAI-compatible
#: path, and a parameter that looks recorded but was never sent is worse than none.
SAMPLING_PARAMS: Mapping[str, type | tuple[type, ...]] = {
    "temperature": (int, float),
    "top_p": (int, float),
    "top_k": int,
    "max_tokens": int,
    "seed": int,
    "num_choices": int,
    "frequency_penalty": (int, float),
    "presence_penalty": (int, float),
    "logprobs": bool,
    "top_logprobs": int,
    "stop_seqs": list,
}

#: Reliability parameters. Both of these MUST end up set: Inspect's default retry
#: policy is unbounded, so a weekly run against a dead endpoint would hang forever.
RELIABILITY_PARAMS: Mapping[str, type | tuple[type, ...]] = {
    "max_retries": int,
    "timeout": int,
    "max_connections": int,
}

#: Passed straight through to the provider. `extra_body` is how non-OpenAI
#: endpoints are given their own options — Doubleword's cheaper service tiers are
#: reached with `{"service_tier": "flex"}`. Both are part of GenerateConfig, so
#: whatever is sent is recorded on every observation.
PASSTHROUGH_PARAMS: Mapping[str, type | tuple[type, ...]] = {
    "extra_body": dict,
    "extra_headers": dict,
}

#: Reasoning controls. Map onto GenerateConfig fields of the same name and reach
#: the wire on reasoning-capable models. Pinned explicitly per model, never left
#: to the provider default: an unset default is a provider-tunable moving target,
#: and on some models (GPT-6) it is adaptive — reasoning scales with the prompt —
#: so no fixed level reproduces it. An explicit value trades a small departure
#: from default behaviour for a reference that cannot drift silently between runs.
#: The actual effort spent is recorded per call as usage.reasoning_tokens, so a
#: change in what a level *means* is still visible at a fixed setting.
REASONING_PARAMS: Mapping[str, type | tuple[type, ...]] = {
    "reasoning_effort": str,
    "reasoning_mode": str,
}

#: Allowed values, matching the GenerateConfig literals they map onto.
REASONING_VALUES: Mapping[str, frozenset[str]] = {
    "reasoning_effort": frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"}),
    "reasoning_mode": frozenset({"standard", "pro"}),
}

#: Batch submission. Maps onto GenerateConfig.batch. `true` pools this model's
#: requests into the provider's Batch API (~50% cheaper, up to a 24h SLA); an int
#: sets the batch size. Native providers only — the openai-api gateway hard-codes
#: batcher=None, so batch there is a silent no-op (rejected in _parse_model). Kept
#: off by default; enabled per model once a provenance probe confirms the Batch API
#: preserves every field decision 4 stores (raw_response, provider_usage, etc.).
BATCH_PARAMS: Mapping[str, type | tuple[type, ...]] = {
    "batch": (bool, int),
}

ALL_PARAMS = {
    **SAMPLING_PARAMS,
    **RELIABILITY_PARAMS,
    **PASSTHROUGH_PARAMS,
    **REASONING_PARAMS,
    **BATCH_PARAMS,
}

#: Applied when the spec does not say otherwise.
DEFAULT_PARAMS: Mapping[str, object] = {
    "max_retries": 5,
    "timeout": 600,
}

_SPEC_KEYS = {
    "run_label",
    "questions",
    "conditions",
    "samples",
    "meta_prompt",
    "meta_system_prompt",
    "params",
    "models",
    "log_dir",
    "format",
    "catalog",
}
_MODEL_KEYS = {
    "label",
    "provider",
    "service",
    "model",
    "base_url",
    "api_key_env",
    "params",
    "samples",
    "interface",
    "collection",
    "transcript",
    "collected_by",
    "web_ui_url",
    "meta_prompt",
}


class ConfigError(ValueError):
    """Raised when a run specification is invalid."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One endpoint to observe, including how to reach it and who collects it."""

    label: str
    provider: str
    model: str
    service: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    params: Mapping[str, object] = field(default_factory=dict)
    samples: int | None = None
    interface: str = "api"
    collection: str = "automated"
    transcript: str | None = None
    collected_by: str | None = None
    web_ui_url: str | None = None
    meta_prompt: str | None = None

    @property
    def is_manual(self) -> bool:
        return self.collection == "manual"

    @property
    def model_string(self) -> str:
        """The Inspect model string for this entry.

        `openai-api` needs a service segment, which is what Inspect derives the
        conventional env var name from; everything else is `provider/model`.
        """
        if self.provider == OPENAI_COMPATIBLE_PROVIDER:
            return f"{self.provider}/{self.service}/{self.model}"
        return f"{self.provider}/{self.model}"


@dataclass(frozen=True, slots=True)
class RunSpec:
    """A parsed run specification.

    A legacy spec points `questions` at one bank file. A catalog spec names a
    `catalog` and lists the question IDs selected for the run; `questions` is
    then empty because the selection lives in `question_ids`.
    """

    models: tuple[ModelSpec, ...]
    questions: Path | None
    samples: int
    conditions: tuple[str, ...] | None = None
    run_label: str | None = None
    meta_prompt: str | None = None
    meta_system_prompt: str | None = None
    params: Mapping[str, object] = field(default_factory=dict)
    log_dir: str | None = None
    sha256: str = ""
    source: Path | None = None
    format: str | None = None
    catalog: Path | None = None
    question_ids: tuple[str, ...] = ()

    @property
    def is_catalog(self) -> bool:
        return self.format == SPEC_FORMAT

    def params_for(self, model: ModelSpec) -> dict[str, Any]:
        """Effective generation parameters for a model.

        Run-level parameters are the base; a model's own `params` override them.
        Manual entries get nothing: absence is the honest record.

        This merge happens here rather than being left to Inspect, because
        Inspect's own precedence runs the other way — an eval-level config
        silently overrides a per-model one — which would make per-model sampling
        parameters quietly ineffective.
        """
        if model.is_manual:
            return {}
        merged = {**DEFAULT_PARAMS, **self.params, **model.params}
        return merged

    def samples_for(self, model: ModelSpec) -> int:
        """How many samples per cell this model gets.

        A hand-collected arm will normally run far fewer than the API arm, because
        a person cannot paste thousands of prompts. That difference is a fact about
        the study and is recorded per model rather than hidden.
        """
        return model.samples if model.samples is not None else self.samples

    def meta_prompt_for(self, model: ModelSpec) -> str | None:
        return model.meta_prompt or self.meta_prompt

    def resolve_questions(self) -> Path:
        """The legacy question bank path, resolved relative to the spec file."""
        if self.questions is None:
            raise ConfigError("this is a catalog spec; it has no single question bank")
        if self.questions.is_absolute() or self.source is None:
            return self.questions
        return (self.source.parent / self.questions).resolve()

    def resolve_catalog(self) -> Path:
        """The catalog path, resolved relative to the spec file."""
        if self.catalog is None:
            raise ConfigError("this is a legacy spec; it has no question catalog")
        if self.catalog.is_absolute() or self.source is None:
            return self.catalog
        return (self.source.parent / self.catalog).resolve()


def load_spec(path: Path) -> RunSpec:
    """Load and validate a run specification from a JSONC file."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read spec file {path}: {exc}") from exc
    spec = parse_spec(raw.decode("utf-8"), sha256=hashlib.sha256(raw).hexdigest())
    return RunSpec(
        models=spec.models,
        questions=spec.questions,
        samples=spec.samples,
        conditions=spec.conditions,
        run_label=spec.run_label,
        meta_prompt=spec.meta_prompt,
        meta_system_prompt=spec.meta_system_prompt,
        params=spec.params,
        log_dir=spec.log_dir,
        sha256=spec.sha256,
        source=path,
        format=spec.format,
        catalog=spec.catalog,
        question_ids=spec.question_ids,
    )


def parse_spec(text: str, *, sha256: str | None = None) -> RunSpec:
    """Parse and validate run specification text (JSONC)."""
    try:
        data = loads_jsonc(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"could not parse spec: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("spec must be a JSON object")

    _check_keys(data, _SPEC_KEYS, "spec")

    models = _parse_models(data.get("models"))
    fmt = data.get("format")
    catalog: Path | None = None
    question_ids: tuple[str, ...] = ()
    questions_path: Path | None = None
    meta_system_prompt = _optional_str(data, "meta_system_prompt", "spec")

    if fmt is not None:
        if fmt != SPEC_FORMAT:
            raise ConfigError(f"spec: 'format' must be {SPEC_FORMAT!r}")
        if "conditions" in data:
            raise ConfigError(
                "spec: 'conditions' is not used in a catalog spec — every selected "
                "question is asked under every condition it defines"
            )
        raw_catalog = data.get("catalog")
        if not isinstance(raw_catalog, str) or not raw_catalog:
            raise ConfigError("spec: a catalog spec requires 'catalog' (a path to the catalog)")
        catalog = Path(raw_catalog)
        raw_ids = data.get("questions")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise ConfigError("spec: 'questions' must be a non-empty list of question ids")
        ids: list[str] = []
        for i, question_id in enumerate(raw_ids):
            if not isinstance(question_id, str) or not question_id.strip():
                raise ConfigError(f"spec: questions[{i}] must be a non-empty string id")
            if question_id in ids:
                raise ConfigError(f"spec: duplicate question id {question_id!r}")
            ids.append(question_id)
        question_ids = tuple(ids)
        meta_prompt = _optional_str(data, "meta_prompt", "spec")
        if meta_prompt and "meta_system_prompt" not in data:
            raise ConfigError(
                "spec: a catalog spec that sets 'meta_prompt' must also state "
                "'meta_system_prompt' (use null for none); there is no bank default"
            )
    else:
        raw_questions = data.get("questions")
        if not isinstance(raw_questions, str) or not raw_questions:
            raise ConfigError("spec: 'questions' must be a path to a question bank file")
        questions_path = Path(raw_questions)
        if "catalog" in data:
            raise ConfigError("spec: 'catalog' is only valid in a catalog spec")
        if meta_system_prompt is not None:
            raise ConfigError(
                "spec: 'meta_system_prompt' is only valid in a catalog spec; a legacy "
                "spec uses the bank's system prompt"
            )

    samples = _require_int(data, "samples", "spec")
    if samples < 1:
        raise ConfigError("spec: 'samples' must be >= 1")

    conditions = data.get("conditions")
    if conditions is not None:
        if not isinstance(conditions, list) or not conditions:
            raise ConfigError("spec: 'conditions' must be a non-empty list")
        for i, condition in enumerate(conditions):
            if not isinstance(condition, str) or condition not in CONDITION_NAMES:
                raise ConfigError(
                    f"spec: conditions[{i}] must be one of "
                    f"{', '.join(CONDITION_NAMES)}, got {condition!r}"
                )
        conditions = tuple(conditions)

    params = _parse_params(data.get("params"), "spec")

    return RunSpec(
        models=models,
        questions=questions_path,
        samples=samples,
        conditions=conditions,
        run_label=_optional_str(data, "run_label", "spec"),
        meta_prompt=_optional_str(data, "meta_prompt", "spec"),
        meta_system_prompt=meta_system_prompt,
        params=params,
        log_dir=_optional_str(data, "log_dir", "spec"),
        sha256=sha256 or hashlib.sha256(text.encode("utf-8")).hexdigest(),
        format=fmt,
        catalog=catalog,
        question_ids=question_ids,
    )


def _parse_models(raw: object) -> tuple[ModelSpec, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("spec: 'models' must be a non-empty list")
    models = tuple(_parse_model(entry, f"models[{i}]") for i, entry in enumerate(raw))
    seen: set[str] = set()
    for model in models:
        if model.label in seen:
            raise ConfigError(f"spec: duplicate model label {model.label!r}")
        seen.add(model.label)
    return models


def _parse_model(entry: object, context: str) -> ModelSpec:
    if not isinstance(entry, dict):
        raise ConfigError(
            f"{context}: each model must be an object with at least 'label', 'provider' and 'model'"
        )
    _check_keys(entry, _MODEL_KEYS, context)

    label = _require_str(entry, "label", context)
    if not all(ch.isalnum() or ch in "-_." for ch in label):
        raise ConfigError(
            f"{context}: 'label' must contain only letters, digits, '-', '_' or '.' "
            "— it is used in file names and record keys"
        )
    provider = _require_str(entry, "provider", context)
    model = _require_str(entry, "model", context)

    service = _optional_str(entry, "service", context)
    if provider == OPENAI_COMPATIBLE_PROVIDER and not service:
        raise ConfigError(
            f"{context}: provider '{OPENAI_COMPATIBLE_PROVIDER}' requires 'service' "
            "(the short name Inspect uses to build the model string, e.g. 'doubleword')"
        )
    if service and not all(ch.isalnum() or ch == "-" for ch in service):
        raise ConfigError(
            f"{context}: 'service' must contain only letters, digits and '-' "
            "(it is uppercased into an environment variable name)"
        )

    collection = _optional_str(entry, "collection", context) or (
        "manual" if provider == MANUAL_PROVIDER else "automated"
    )
    if collection not in COLLECTIONS:
        raise ConfigError(f"{context}: 'collection' must be one of {', '.join(COLLECTIONS)}")
    interface = _optional_str(entry, "interface", context) or (
        "web" if collection == "manual" else "api"
    )
    if interface not in INTERFACES:
        raise ConfigError(f"{context}: 'interface' must be one of {', '.join(INTERFACES)}")

    if provider == MANUAL_PROVIDER and collection != "manual":
        raise ConfigError(f'{context}: provider \'manual\' requires "collection": "manual"')

    params = _parse_params(entry.get("params"), context)
    if params.get("batch") and provider == OPENAI_COMPATIBLE_PROVIDER:
        raise ConfigError(
            f"{context}: params.batch works only on native providers (e.g. provider "
            f"'openai'); the '{OPENAI_COMPATIBLE_PROVIDER}' gateway cannot batch, so it "
            "would be a silent no-op charged at full price"
        )

    samples = entry.get("samples")
    if samples is not None:
        if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
            raise ConfigError(f"{context}: 'samples' must be an integer >= 1")

    transcript = _optional_str(entry, "transcript", context)
    collected_by = _optional_str(entry, "collected_by", context)
    web_ui_url = _optional_str(entry, "web_ui_url", context)

    if collection == "manual":
        if params:
            raise ConfigError(
                f"{context}: manual entries must not set 'params' — a hand-collected "
                "observation has no temperature, seed or token limit, and recording "
                "one would be false"
            )
        if not transcript:
            raise ConfigError(
                f"{context}: manual entries require 'transcript' (the JSONL file of "
                "hand-collected responses)"
            )
        if not collected_by:
            raise ConfigError(f"{context}: manual entries require 'collected_by'")
    else:
        for key, value in (
            ("transcript", transcript),
            ("collected_by", collected_by),
            ("web_ui_url", web_ui_url),
        ):
            if value:
                raise ConfigError(
                    f'{context}: \'{key}\' is only meaningful when "collection" is "manual"'
                )

    return ModelSpec(
        label=label,
        provider=provider,
        model=model,
        service=service,
        base_url=_optional_str(entry, "base_url", context),
        api_key_env=_optional_str(entry, "api_key_env", context),
        params=params,
        samples=samples,
        interface=interface,
        collection=collection,
        transcript=transcript,
        collected_by=collected_by,
        web_ui_url=web_ui_url,
        meta_prompt=_optional_str(entry, "meta_prompt", context),
    )


def _parse_params(raw: object, context: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{context}: 'params' must be an object")
    params: dict[str, Any] = {}
    for key, value in raw.items():
        expected = ALL_PARAMS.get(key)
        if expected is None:
            known = ", ".join(sorted(ALL_PARAMS))
            raise ConfigError(f"{context}: params has unknown key {key!r} (known: {known})")
        if value is None:
            # null means "unset this param for this model": at merge time it overrides
            # a run-level value back to None, which GenerateConfig treats as not-set, so
            # nothing is sent (e.g. drop temperature/top_p for a model that rejects them).
            # Forbidden for the reliability params: null there would remove Inspect's
            # retry/timeout bound and let a weekly run hang forever on a dead endpoint.
            if key in RELIABILITY_PARAMS:
                raise ConfigError(
                    f"{context}: params.{key} cannot be null — it must stay bounded "
                    "(null would restore Inspect's unbounded default)"
                )
            params[key] = None
            continue
        expected_types = expected if isinstance(expected, tuple) else (expected,)
        if isinstance(value, bool) and bool not in expected_types:
            raise ConfigError(f"{context}: params.{key} must not be a boolean")
        if not isinstance(value, expected):
            raise ConfigError(f"{context}: params.{key} has the wrong type")
        if key == "batch" and isinstance(value, int) and not isinstance(value, bool) and value < 1:
            raise ConfigError(
                f"{context}: params.batch must be true or a positive integer batch size"
            )
        if key == "stop_seqs":
            assert isinstance(value, list)
            for i, item in enumerate(value):
                if not isinstance(item, str):
                    raise ConfigError(f"{context}: params.stop_seqs[{i}] must be a string")
        if key in REASONING_VALUES and value not in REASONING_VALUES[key]:
            allowed = ", ".join(sorted(REASONING_VALUES[key]))
            raise ConfigError(f"{context}: params.{key} must be one of: {allowed}")
        if key in PASSTHROUGH_PARAMS:
            assert isinstance(value, dict)
            for name in value:
                if not isinstance(name, str):
                    raise ConfigError(f"{context}: params.{key} keys must be strings")
            if key == "extra_headers" and not all(isinstance(v, str) for v in value.values()):
                raise ConfigError(f"{context}: params.extra_headers values must be strings")
            if key == "extra_body" and "metadata" in value:
                # Inspect drops this key before the request is built.
                raise ConfigError(
                    f"{context}: params.extra_body cannot carry 'metadata' — Inspect "
                    "strips it, so it would never reach the provider"
                )
        params[key] = value
    return params


def _check_keys(obj: dict[str, object], allowed: set[str], context: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise ConfigError(f"{context}: unknown key(s): {', '.join(unknown)}")


def _require_int(data: dict[str, object], key: str, context: str) -> int:
    if key not in data:
        raise ConfigError(f"{context}: missing required key '{key}'")
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{context}: '{key}' must be an integer")
    return value


def _require_str(data: dict[str, object], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}: '{key}' must be a non-empty string")
    return value


def _optional_str(data: dict[str, object], key: str, context: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{context}: '{key}' must be a string")
    return value
