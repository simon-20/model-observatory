"""Turning model specifications into Inspect models.

Each entry in a run specification becomes one Inspect `Model`, carrying its own
provider, endpoint, credential and generation parameters. Inspect's model cache is
keyed on all of those, including the API key, so two entries that differ only by
credential really are two separate clients with separate connection pools.

Two deliberate choices here:

* The API key is always passed explicitly rather than left to Inspect's environment
  conventions. An explicit key means the environment is never consulted for that
  instance, which rules out a stray `INSPECT_EVAL_MODEL_BASE_URL` or a credential
  hook silently redirecting or rewriting a request. For a study whose subject is
  *undisclosed change*, ambient configuration is the enemy.

* Generation parameters are resolved per model here and attached to that model,
  never passed at eval level. Inspect merges an eval-level config *over* a
  per-model one, so passing sampling parameters to `eval()` would silently defeat
  per-model settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from inspect_ai.model import GenerateConfig, Model, get_model

# Importing the registry registers the `manual` provider prefix with Inspect.
from model_observatory import registry  # noqa: F401
from model_observatory.config import (
    MANUAL_PROVIDER,
    OPENAI_COMPATIBLE_PROVIDER,
    ModelSpec,
    RunSpec,
)

#: Conventional key variables for providers Inspect knows natively. Only consulted
#: when a model entry does not name its own `api_key_env`.
DEFAULT_API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "groq": "GROQ_API_KEY",
    "together": "TOGETHER_API_KEY",
    "grok": "GROK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

#: Providers that need no credential at all.
KEYLESS_PROVIDERS = {MANUAL_PROVIDER, "mockllm", "ollama", "vllm", "hf", "sglang"}


class ModelBuildError(RuntimeError):
    """Raised when a model entry cannot be turned into an Inspect model."""


@dataclass(frozen=True, slots=True)
class KeyStatus:
    """Whether a model's credential is available, for `check` to report."""

    label: str
    env_var: str | None
    present: bool
    required: bool


def api_key_env_for(spec: ModelSpec) -> str | None:
    """The environment variable holding this model's API key, if it needs one."""
    if spec.api_key_env:
        return spec.api_key_env
    if spec.provider in KEYLESS_PROVIDERS:
        return None
    if spec.provider == OPENAI_COMPATIBLE_PROVIDER:
        # Inspect's own convention for the generic provider: the service segment,
        # uppercased with hyphens turned into underscores.
        assert spec.service is not None  # guaranteed by config validation
        return f"{spec.service.upper().replace('-', '_')}_API_KEY"
    return DEFAULT_API_KEY_ENV.get(spec.provider)


def key_status(spec: ModelSpec) -> KeyStatus:
    env_var = api_key_env_for(spec)
    present = bool(env_var and os.environ.get(env_var))
    required = spec.provider not in KEYLESS_PROVIDERS
    return KeyStatus(label=spec.label, env_var=env_var, present=present, required=required)


def generate_config_for(spec: ModelSpec, run: RunSpec) -> GenerateConfig:
    """The frozen generation parameters for one model.

    Manual entries get an empty config: every field stays None, so temperature,
    top_p and seed serialise as null in the permanent record rather than as a
    default nobody chose.
    """
    return GenerateConfig(**run.params_for(spec))


def build_model(spec: ModelSpec, run: RunSpec) -> Model:
    """Construct the Inspect model for one specification entry."""
    config = generate_config_for(spec, run)

    if spec.is_manual:
        transcript = spec.transcript
        assert transcript is not None  # guaranteed by config validation
        return get_model(
            spec.model_string,
            config=config,
            memoize=False,  # holds loaded transcript state; never share instances
            transcript=resolve_path(transcript, run),
            collected_by=spec.collected_by,
            model_label=spec.label,
            web_ui_url=spec.web_ui_url,
        )

    env_var = api_key_env_for(spec)
    api_key = os.environ.get(env_var) if env_var else None
    if env_var and not api_key and spec.provider not in KEYLESS_PROVIDERS:
        raise ModelBuildError(
            f"model {spec.label!r}: {env_var} is not set, so calls to "
            f"{spec.model_string} would fail"
        )

    try:
        return get_model(
            spec.model_string,
            base_url=spec.base_url,
            api_key=api_key,
            config=config,
        )
    except ModelBuildError:
        raise
    except Exception as exc:  # provider not installed, unknown prefix, bad args
        raise ModelBuildError(f"model {spec.label!r} ({spec.model_string}): {exc}") from exc


def build_models(run: RunSpec) -> list[Model]:
    """Construct every model in a run specification, in spec order."""
    return [build_model(spec, run) for spec in run.models]


def resolve_path(path: str, run: RunSpec) -> str:
    """Resolve a spec-relative path against the spec file's directory."""
    candidate = Path(path)
    if candidate.is_absolute() or run.source is None:
        return str(candidate)
    return str((run.source.parent / candidate).resolve())
