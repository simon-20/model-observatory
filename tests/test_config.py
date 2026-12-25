import json

import pytest

from model_observatory.config import ConfigError, parse_spec

VALID = """
{
  "run_label": "2026-W38",
  "questions": "../questions/bank.jsonc",
  "samples": 20,
  "params": { "temperature": 1.0, "max_tokens": 1024 },
  "models": [
    {
      "label": "glm",
      "provider": "openai-api",
      "service": "doubleword",
      "model": "zai-org/GLM-5.3-Flash",
      "base_url": "https://api.doubleword.ai/v1",
      "api_key_env": "DOUBLEWORD_API_KEY"
    },
  ]
}
"""


def test_parses_a_valid_spec():
    spec = parse_spec(VALID)
    assert spec.run_label == "2026-W38"
    assert spec.samples == 20
    assert len(spec.models) == 1


def test_openai_compatible_model_string_includes_the_service():
    spec = parse_spec(VALID)
    assert spec.models[0].model_string == "openai-api/doubleword/zai-org/GLM-5.3-Flash"


def test_model_params_override_run_params():
    text = VALID.replace(
        '"api_key_env": "DOUBLEWORD_API_KEY"',
        '"api_key_env": "DOUBLEWORD_API_KEY", "params": {"temperature": 0.0}',
    )
    spec = parse_spec(text)
    assert spec.params_for(spec.models[0])["temperature"] == 0.0
    assert spec.params_for(spec.models[0])["max_tokens"] == 1024


def test_retry_bounds_are_always_set():
    # Inspect's own default is to retry forever, which would hang a weekly run
    # against a dead endpoint.
    spec = parse_spec(VALID)
    params = spec.params_for(spec.models[0])
    assert params["max_retries"] == 5
    assert params["timeout"] == 600


def test_per_model_sample_count_overrides_the_run_default():
    text = VALID.replace(
        '"api_key_env": "DOUBLEWORD_API_KEY"',
        '"api_key_env": "DOUBLEWORD_API_KEY", "samples": 5',
    )
    spec = parse_spec(text)
    assert spec.samples_for(spec.models[0]) == 5


def spec_v3(**overrides):
    return json.dumps(
        {
            "format": "model-observatory/spec/3",
            "catalog": "../questions/catalog.jsonc",
            "samples": ["a", "b"],
            "epochs": 20,
            "models": [
                {"label": "one", "provider": "mockllm", "model": "test", "epochs": 5},
                {"label": "two", "provider": "mockllm", "model": "test"},
            ],
            **overrides,
        }
    )


def test_spec_v3_uses_samples_for_ids_and_epochs_for_repetitions():
    spec = parse_spec(spec_v3())
    assert spec.is_catalog
    assert spec.question_ids == ("a", "b")
    assert [spec.samples_for(model) for model in spec.models] == [5, 20]


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"samples": 30}, "'samples' must be a non-empty list"),
        ({"samples": ["a", "a"]}, "duplicate question id"),
        ({"epochs": 0}, "'epochs' must be >= 1"),
        ({"epochs": True}, "'epochs' must be an integer"),
        ({"questions": ["a"]}, "unknown key.*questions"),
        ({"models": [{"label": "one", "provider": "mockllm", "model": "test", "samples": 5}]}, "unknown key.*samples"),
        ({"models": [{"label": "one", "provider": "mockllm", "model": "test", "epochs": False}]}, "'epochs'.*integer"),
    ],
)
def test_spec_v3_rejects_invalid_or_legacy_keys(overrides, error):
    with pytest.raises(ConfigError, match=error):
        parse_spec(spec_v3(**overrides))


def test_openai_api_requires_a_service_segment():
    text = VALID.replace('"service": "doubleword",', "")
    with pytest.raises(ConfigError, match="requires 'service'"):
        parse_spec(text)


def test_duplicate_labels_are_rejected():
    text = VALID.replace(
        '"api_key_env": "DOUBLEWORD_API_KEY"',
        '"api_key_env": "DOUBLEWORD_API_KEY"\n    },\n    {\n'
        '      "label": "glm",\n      "provider": "openai-api",\n'
        '      "service": "doubleword",\n      "model": "other"',
    )
    with pytest.raises(ConfigError, match="duplicate model label"):
        parse_spec(text)


def test_unknown_parameter_is_rejected():
    text = VALID.replace('"temperature": 1.0', '"temperatur": 1.0')
    with pytest.raises(ConfigError, match="unknown key"):
        parse_spec(text)


def test_reasoning_effort_is_pinned_per_model():
    text = VALID.replace(
        '"api_key_env": "DOUBLEWORD_API_KEY"',
        '"api_key_env": "DOUBLEWORD_API_KEY", "params": {"reasoning_effort": "low"}',
    )
    spec = parse_spec(text)
    assert spec.params_for(spec.models[0])["reasoning_effort"] == "low"


def test_an_invalid_reasoning_effort_is_rejected():
    text = VALID.replace('"temperature": 1.0', '"temperature": 1.0, "reasoning_effort": "turbo"')
    with pytest.raises(ConfigError, match="reasoning_effort must be one of"):
        parse_spec(text)


def test_a_model_can_unset_a_sampling_param_with_null():
    # null in a model's params removes a run-level value for that model only, so a
    # model that rejects temperature (e.g. a Claude 4.7+ model) gets it dropped.
    text = VALID.replace(
        '"api_key_env": "DOUBLEWORD_API_KEY"',
        '"api_key_env": "DOUBLEWORD_API_KEY", "params": {"temperature": null, "top_p": null}',
    )
    resolved = parse_spec(text).params_for(parse_spec(text).models[0])
    assert resolved["temperature"] is None  # run-level 1.0 overridden back to unset
    assert resolved["top_p"] is None
    # a model that does not null it keeps the run-level default
    assert parse_spec(VALID).params_for(parse_spec(VALID).models[0])["temperature"] == 1.0


def test_a_reliability_param_cannot_be_nulled():
    text = VALID.replace(
        '"api_key_env": "DOUBLEWORD_API_KEY"',
        '"api_key_env": "DOUBLEWORD_API_KEY", "params": {"max_retries": null}',
    )
    with pytest.raises(ConfigError, match="cannot be null"):
        parse_spec(text)


NATIVE_OPENAI = """
{
  "run_label": "2026-W38",
  "questions": "../questions/bank.jsonc",
  "samples": 20,
  "params": { "temperature": 1.0, "max_tokens": 1024 },
  "models": [
    {
      "label": "gpt",
      "provider": "openai",
      "model": "gpt-6-luna",
      "api_key_env": "OPENAI_API_KEY",
      "params": { "batch": PLACEHOLDER }
    }
  ]
}
"""


def test_batch_true_reaches_generate_config():
    spec = parse_spec(NATIVE_OPENAI.replace("PLACEHOLDER", "true"))
    assert spec.params_for(spec.models[0])["batch"] is True


def test_batch_size_may_be_a_positive_integer():
    spec = parse_spec(NATIVE_OPENAI.replace("PLACEHOLDER", "250"))
    assert spec.params_for(spec.models[0])["batch"] == 250


def test_batch_size_must_be_positive():
    with pytest.raises(ConfigError, match="batch must be true or a positive integer"):
        parse_spec(NATIVE_OPENAI.replace("PLACEHOLDER", "0"))


def test_batch_can_be_unset_with_null():
    spec = parse_spec(NATIVE_OPENAI.replace("PLACEHOLDER", "null"))
    assert spec.params_for(spec.models[0])["batch"] is None


def test_batch_on_the_openai_api_gateway_is_rejected():
    # the openai-api gateway hard-codes batcher=None, so a batch flag there is a
    # silent no-op charged at full price — caught at parse time, not in production.
    text = VALID.replace(
        '"api_key_env": "DOUBLEWORD_API_KEY"',
        '"api_key_env": "DOUBLEWORD_API_KEY", "params": {"batch": true}',
    )
    with pytest.raises(ConfigError, match="batch works only on native providers"):
        parse_spec(text)


def test_unknown_spec_key_is_rejected():
    text = VALID.replace('"samples": 20', '"samples": 20, "iterations": 3')
    with pytest.raises(ConfigError, match="unknown key"):
        parse_spec(text)


def test_spec_is_hashed():
    assert parse_spec(VALID).sha256 != parse_spec(VALID.replace("W38", "W39")).sha256


def test_extra_body_passes_through():
    text = VALID.replace(
        '"params": { "temperature": 1.0, "max_tokens": 1024 }',
        '"params": { "temperature": 1.0, "extra_body": { "service_tier": "flex" } }',
    )
    spec = parse_spec(text)
    assert spec.params_for(spec.models[0])["extra_body"] == {"service_tier": "flex"}


def test_extra_headers_must_be_strings():
    text = VALID.replace(
        '"params": { "temperature": 1.0, "max_tokens": 1024 }',
        '"params": { "extra_headers": { "X-Tier": 7 } }',
    )
    with pytest.raises(ConfigError, match="extra_headers values must be strings"):
        parse_spec(text)


def test_extra_body_metadata_is_rejected():
    # Inspect strips it before the request is built, so it would silently vanish.
    text = VALID.replace(
        '"params": { "temperature": 1.0, "max_tokens": 1024 }',
        '"params": { "extra_body": { "metadata": { "a": 1 } } }',
    )
    with pytest.raises(ConfigError, match="cannot carry 'metadata'"):
        parse_spec(text)
