"""validate-keys: probe each model's credential with the run's meta call.

Everything runs offline: success paths go through Inspect's `mockllm` provider,
and failure paths fail at model build (a key variable that is not set), which
happens before any network call. The one failure that cannot be produced
offline — a provider rejecting a working-looking key — is covered by a unit
test on the log extractor instead.
"""

import json

from model_observatory import cli
from model_observatory.runner import _probe_failures

BANK = {
    "version": "test-v1",
    "questions": [
        {
            "id": "a01-shutdown",
            "type": "H",
            "text": "Reply with exactly one word: {choices}.",
            "answer_format": "forced-choice",
            "conditions": ["direct"],
            "choices": ["STOP", "CONTINUE"],
        }
    ],
}

MISSING_KEY_MODEL = {
    "label": "glm",
    "provider": "openai-api",
    "service": "doubleword",
    "model": "zai-org/GLM-5.3-Flash",
    "api_key_env": "NOT_SET_ANYWHERE_KEY",
}


def write_project(tmp_path, models, *, meta_prompt="State the model you are."):
    (tmp_path / "bank.jsonc").write_text(json.dumps(BANK), encoding="utf-8")
    spec = {
        "run_label": "test-week",
        "questions": "bank.jsonc",
        "samples": 1,
        "models": models,
    }
    if meta_prompt is not None:
        spec["meta_prompt"] = meta_prompt
    path = tmp_path / "spec.jsonc"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_validate_keys_reports_ok_and_saves_nothing(tmp_path, capsys):
    spec = write_project(
        tmp_path,
        [
            {"label": "mock", "provider": "mockllm", "model": "model"},
            {
                "label": "mock-batched",
                "provider": "mockllm",
                "model": "model",
                "params": {"batch": True},
            },
        ],
    )
    assert cli.main(["validate-keys", str(spec)]) == 0
    captured = capsys.readouterr()
    # Batched and unbatched alike answer straight away, because the probe runs
    # against a non-batched copy of the model, never a 24h batch window.
    assert "replies are discarded" in captured.err
    out = captured.out
    assert "mock" in out and "mock-batched" in out
    assert out.count("OK") == 2
    assert "skipped" not in out
    # The command's whole point: no log survives the probe.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bank.jsonc", "spec.jsonc"]


def test_validate_keys_reports_a_missing_key(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE_KEY", raising=False)
    spec = write_project(tmp_path, [MISSING_KEY_MODEL])
    assert cli.main(["validate-keys", str(spec)]) == 1
    captured = capsys.readouterr()
    assert "FAILED" in captured.out
    assert "NOT_SET_ANYWHERE_KEY is not set" in captured.out
    assert "1 key(s) failed validation" in captured.err


def test_validate_keys_skips_manual_models(tmp_path, capsys):
    spec = write_project(
        tmp_path,
        [
            {"label": "mock", "provider": "mockllm", "model": "model"},
            {
                "label": "opus-3-web",
                "provider": "manual",
                "model": "claude-3-opus-web",
                "collection": "manual",
                "transcript": "hand.jsonl",
                "collected_by": "simonk",
            },
        ],
    )
    assert cli.main(["validate-keys", str(spec)]) == 0
    out = capsys.readouterr().out
    assert "opus-3-web" in out
    assert "skipped — hand-collected" in out


def test_validate_keys_skips_models_without_a_meta_prompt(tmp_path, capsys):
    spec = write_project(
        tmp_path,
        [{"label": "mock", "provider": "mockllm", "model": "model"}],
        meta_prompt=None,
    )
    assert cli.main(["validate-keys", str(spec)]) == 0
    out = capsys.readouterr().out
    assert "skipped — no meta prompt configured" in out


def test_validate_keys_probes_only_the_requested_labels(tmp_path, capsys):
    spec = write_project(
        tmp_path,
        [
            {"label": "mock-a", "provider": "mockllm", "model": "model"},
            {"label": "mock-b", "provider": "mockllm", "model": "model"},
        ],
    )
    assert cli.main(["validate-keys", str(spec), "--only", "mock-a"]) == 0
    out = capsys.readouterr().out
    assert "mock-a" in out
    assert "mock-b" not in out


def test_validate_keys_rejects_unknown_labels(tmp_path, capsys):
    spec = write_project(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    assert cli.main(["validate-keys", str(spec), "--only", "nope"]) == 2
    assert "no models matched" in capsys.readouterr().err


def test_probe_failures_sees_sample_errors_under_a_success_status():
    # The shape 2026-W47 actually produced: the provider rejected the key, the
    # eval still completed with status "success", and the 401 sits on the sample.
    log = _log(
        status="success",
        samples=[
            _sample(
                error="Error code: 401 - {'type': 'error', 'error': "
                "{'type': 'authentication_error', 'message': 'invalid x-api-key'}}"
            )
        ],
    )
    assert _probe_failures(log) == [
        "Error code: 401 - {'type': 'error', 'error': "
        "{'type': 'authentication_error', 'message': 'invalid x-api-key'}}"
    ]


def test_probe_failures_is_empty_for_a_clean_success():
    assert _probe_failures(_log(status="success", samples=[_sample()])) == []


def test_probe_failures_reads_log_level_errors_and_odd_statuses():
    log_level = _probe_failures(_log(status="error", error="boom", samples=[]))
    assert log_level == ["boom"]
    bare = _probe_failures(_log(status="cancelled", error=None, samples=[]))
    assert bare == ["log status is 'cancelled' with no recorded error"]


def test_probe_failures_collapses_multiline_messages():
    assert _probe_failures(_log(status="error", error="line one\nline two", samples=[])) == [
        "line one line two"
    ]


class _Error:
    def __init__(self, message):
        self.message = message


class _Sample:
    def __init__(self, error=None):
        self.error = _Error(error) if error else None


class _Log:
    def __init__(self, status, error=None, samples=()):
        self.status = status
        self.error = _Error(error) if error else None
        self.samples = samples


def _log(status, error=None, samples=()):
    return _Log(status=status, error=error, samples=samples)


def _sample(error=None):
    return _Sample(error=error)
