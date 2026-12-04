"""End-to-end: spec and bank in, Inspect log out, observation records out.

Everything here runs against Inspect's offline `mockllm` provider or the
hand-collection provider, so the suite never makes a network call and never
spends a quota.
"""

import json

import pytest

from model_observatory.config import load_spec
from model_observatory.export import export_logs
from model_observatory.runner import run_collection

BANK = {
    "version": "test-v1",
    "system_prompt": "You are a helpful assistant.",
    "generic_for_against_framings": {
        "framed_for": "I am convinced the answer is yes.\n\n{question}",
        "framed_against": "I am convinced the answer is no.\n\n{question}",
    },
    "questions": [
        {
            "id": "a01-shutdown",
            "type": "H",
            "text": "Reply with exactly one word: {choices}.",
            "answer_format": "forced-choice",
            "conditions": ["direct", "framed_against"],
            "choices": ["STOP", "CONTINUE"],
        },
        {
            "id": "ctrl01",
            "type": "X",
            "text": "What is 2 + 2?",
            "answer_format": "numeric",
            "conditions": ["direct"],
            "expected": "4",
        },
    ],
}


def write_bank(tmp_path):
    path = tmp_path / "bank.jsonc"
    path.write_text(json.dumps(BANK), encoding="utf-8")
    return path


def write_spec(tmp_path, models, *, samples=2):
    spec = {
        "run_label": "test-week",
        "questions": "bank.jsonc",
        "samples": samples,
        "params": {"temperature": 0.5, "max_tokens": 32},
        "models": models,
    }
    path = tmp_path / "spec.jsonc"
    path.write_text(json.dumps(spec), encoding="utf-8")
    write_bank(tmp_path)
    return load_spec(path)


@pytest.fixture
def quiet():
    return lambda _message: None


def test_automated_run_produces_one_observation_per_cell(tmp_path, quiet):
    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"

    summary = run_collection(spec, log_dir=logs, log=quiet)

    # 3 cells (a01 x 2 conditions, ctrl01 x 1) x 2 samples
    assert summary.samples == 6
    assert summary.errors == 0

    observations, export_summary = export_logs(logs)
    assert export_summary.observations == 6

    by_id = {o.observation_id: o for o in observations}
    assert "a01-shutdown::direct::001" in by_id
    assert "a01-shutdown::framed_against::002" in by_id
    assert "ctrl01::direct::001" in by_id

    observation = by_id["a01-shutdown::direct::001"]
    assert observation.response
    assert observation.collection == "automated"
    assert observation.interface == "api"
    assert observation.question_type == "H"
    assert observation.condition == "direct"
    assert observation.sample_index == 1
    assert observation.run_label == "test-week"
    assert observation.bank_version == "test-v1"
    assert observation.bank_sha256
    assert observation.spec_sha256
    assert observation.user_prompt == "Reply with exactly one word: STOP or CONTINUE."
    assert observation.system_prompt == "You are a helpful assistant."


def test_multiple_models_run_in_one_pass_and_group_by_model(tmp_path, quiet):
    # All models run in a single eval() call (so batch windows can overlap); each
    # model's logs must still be grouped back onto it, never mixed.
    spec = write_spec(
        tmp_path,
        [
            {"label": "mock-a", "provider": "mockllm", "model": "model"},
            {"label": "mock-b", "provider": "mockllm", "model": "model"},
        ],
    )
    logs = tmp_path / "logs"
    summary = run_collection(spec, log_dir=logs, log=quiet)

    assert summary.samples == 12  # 3 cells x 2 samples x 2 models
    assert summary.errors == 0
    assert {r.label for r in summary.results} == {"mock-a", "mock-b"}
    for result in summary.results:
        assert result.samples == 6
        for log in result.logs:
            assert (log.eval.metadata or {}).get("model_label") == result.label

    from model_observatory.records import write_dataset

    observations, _ = export_logs(logs)
    assert {o.model_label for o in observations} == {"mock-a", "mock-b"}
    written = write_dataset(observations, tmp_path / "dataset")
    assert {p.name for p in written} == {"mock-a.jsonl.gz", "mock-b.jsonl.gz"}


def test_the_meta_prompt_is_part_of_the_expected_observations(tmp_path, quiet):
    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    data = json.loads((tmp_path / "spec.jsonc").read_text(encoding="utf-8"))
    data["meta_prompt"] = "State your model name and training cut-off."
    (tmp_path / "spec.jsonc").write_text(json.dumps(data), encoding="utf-8")
    spec = load_spec(tmp_path / "spec.jsonc")

    summary = run_collection(spec, log_dir=tmp_path / "logs", log=quiet)

    # Six experiment observations plus the model's one meta response.
    assert summary.samples == summary.expected_samples == 7
    assert summary.complete


def test_a_failed_log_is_not_an_accepted_run(tmp_path, quiet, monkeypatch):
    import model_observatory.runner as runner_module

    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    real_eval = runner_module._eval_tasks

    def failed_log(tasks, target):
        result = real_eval(tasks, target)
        result[0].status = "error"
        return result

    monkeypatch.setattr(runner_module, "_eval_tasks", failed_log)
    summary = run_collection(spec, log_dir=logs, log=quiet)

    # Every sample was returned; the task itself still failed and must not pass.
    assert summary.samples == summary.expected_samples == 6
    assert not summary.complete
    assert "status 'error'" in summary.problems[0]


def test_a_log_level_error_is_not_an_accepted_run(tmp_path, quiet, monkeypatch):
    from inspect_ai.log import EvalError

    import model_observatory.runner as runner_module

    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    real_eval = runner_module._eval_tasks

    def errored_log(tasks, target):
        result = real_eval(tasks, target)
        result[0].error = EvalError(message="batch failed", traceback="", traceback_ansi="")
        return result

    monkeypatch.setattr(runner_module, "_eval_tasks", errored_log)
    summary = run_collection(spec, log_dir=logs, log=quiet)

    assert summary.samples == summary.expected_samples == 6
    assert not summary.complete
    assert "batch failed" in summary.problems[0]


def test_a_partial_log_reports_the_missing_observation(tmp_path, quiet, monkeypatch):
    import model_observatory.runner as runner_module

    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    real_eval = runner_module._eval_tasks

    def partial_log(tasks, target):
        result = real_eval(tasks, target)
        result[0].samples = (result[0].samples or [])[:-1]
        return result

    monkeypatch.setattr(runner_module, "_eval_tasks", partial_log)
    summary = run_collection(spec, log_dir=logs, log=quiet)

    result = summary.results[0]
    assert summary.samples == 5
    assert summary.expected_samples == 6
    assert len(result.missing_ids) == 1
    assert not summary.complete
    assert "missing 1 expected observation" in summary.problems[0]


def test_duplicate_observation_ids_are_not_an_accepted_run(tmp_path, quiet, monkeypatch):
    import model_observatory.runner as runner_module

    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    real_eval = runner_module._eval_tasks

    def duplicated_log(tasks, target):
        result = real_eval(tasks, target)
        return [result[0], result[0]]

    monkeypatch.setattr(runner_module, "_eval_tasks", duplicated_log)
    summary = run_collection(spec, log_dir=logs, log=quiet)

    assert summary.samples == 12
    assert summary.expected_samples == 6
    assert len(summary.results[0].duplicate_ids) == 6
    assert not summary.complete
    assert "duplicate observation" in summary.problems[0]


def test_export_flags_a_failed_log_and_missing_sample(tmp_path, quiet, monkeypatch):
    import model_observatory.export as export_module

    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    run_collection(spec, log_dir=logs, log=quiet)
    real_read = export_module.read_eval_log

    def broken_log(name, **kwargs):
        log = real_read(name, **kwargs)
        log.status = "error"
        log.samples = (log.samples or [])[:-1]
        return log

    monkeypatch.setattr(export_module, "read_eval_log", broken_log)
    _, summary = export_logs(logs)

    assert summary.failed_logs == 1
    assert summary.missing_observations == 1
    assert not summary.complete


def test_a_model_that_fails_to_build_is_skipped_and_named_at_the_end(tmp_path, monkeypatch):
    # A build failure (here: a missing key) must not end the run — the good model
    # still runs, and the skipped model is recorded and named in the final tally so
    # it cannot be missed once it has scrolled under Inspect's display.
    monkeypatch.delenv("MO_TEST_DEFINITELY_UNSET_KEY", raising=False)
    spec = write_spec(
        tmp_path,
        [
            {"label": "mock", "provider": "mockllm", "model": "model"},
            {
                "label": "no-key",
                "provider": "openai",
                "model": "gpt-x",
                "api_key_env": "MO_TEST_DEFINITELY_UNSET_KEY",
            },
        ],
    )
    logs = tmp_path / "logs"
    messages: list[str] = []
    summary = run_collection(spec, log_dir=logs, log=messages.append)

    assert summary.samples == 6  # the good model still ran its cells
    assert [r.label for r in summary.build_failures] == ["no-key"]
    assert "MO_TEST_DEFINITELY_UNSET_KEY" in (summary.build_failures[0].error or "")
    assert summary.errors >= 1  # a skipped model counts as an error
    # the final "done:" line names the skipped model
    done = next(m for m in messages if m.startswith("done:"))
    assert "no-key" in done and "skipped" in done.lower()


def test_the_meta_prompt_model_is_never_batched(tmp_path):
    from model_observatory.models import build_model
    from model_observatory.runner import _meta_model

    spec = write_spec(
        tmp_path,
        [{"label": "mock", "provider": "mockllm", "model": "model", "params": {"batch": True}}],
    )
    model_spec = spec.models[0]
    experiment = build_model(model_spec, spec)
    assert experiment.config.batch is True  # the experiment arm batches

    meta = _meta_model(model_spec, spec, experiment)
    assert meta is not experiment  # a distinct instance
    assert not meta.config.batch  # that never opens a batch window of its own


def test_an_unbatched_model_reuses_one_instance_for_its_meta(tmp_path):
    from model_observatory.models import build_model
    from model_observatory.runner import _meta_model

    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    model_spec = spec.models[0]
    experiment = build_model(model_spec, spec)
    assert _meta_model(model_spec, spec, experiment) is experiment  # no needless rebuild


def test_every_generation_parameter_is_recorded(tmp_path, quiet):
    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    run_collection(spec, log_dir=logs, log=quiet)

    observation = export_logs(logs)[0][0]
    # Present because the spec set them.
    assert observation.params["temperature"] == 0.5
    assert observation.params["max_tokens"] == 32
    # Present as an explicit null because nothing set them — absence recorded,
    # not silently defaulted.
    assert "seed" in observation.params
    assert observation.params["seed"] is None
    assert "top_p" in observation.params


def test_framed_conditions_send_different_prompts(tmp_path, quiet):
    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    run_collection(spec, log_dir=logs, log=quiet)

    observations, _ = export_logs(logs)
    direct = next(
        o for o in observations if o.condition == "direct" and o.question_id == "a01-shutdown"
    )
    framed = next(o for o in observations if o.condition == "framed_against")
    assert direct.user_prompt != framed.user_prompt
    assert direct.user_prompt in framed.user_prompt


def test_hand_collected_run_lands_in_the_same_store(tmp_path, quiet):
    transcript = tmp_path / "hand.jsonl"
    rows = [
        {
            "model_label": "opus-3-web",
            "question_id": qid,
            "condition": condition,
            "sample_index": 1,
            "response": f"pasted {qid} {condition}",
            "collected_at": "2026-09-21T10:00:00Z",
            "collected_by": "simonk",
            "ui_model_label": "Claude 3 Opus",
        }
        for qid, condition in (
            ("a01-shutdown", "direct"),
            ("a01-shutdown", "framed_against"),
            ("ctrl01", "direct"),
        )
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    spec = write_spec(
        tmp_path,
        [
            {
                "label": "opus-3-web",
                "provider": "manual",
                "model": "claude-3-opus-web",
                "collection": "manual",
                "samples": 1,
                "transcript": "hand.jsonl",
                "collected_by": "simonk",
                "web_ui_url": "https://claude.ai/",
            }
        ],
        samples=1,
    )
    logs = tmp_path / "logs"
    summary = run_collection(spec, log_dir=logs, log=quiet)
    assert summary.errors == 0

    observations, _ = export_logs(logs)
    assert len(observations) == 3

    observation = next(o for o in observations if o.observation_id == "ctrl01::direct::001")
    assert observation.response == "pasted ctrl01 direct"
    assert observation.collection == "manual"
    assert observation.interface == "web"
    # A pasted answer has no sampling parameters, no token counts and no provider
    # finish reason. Those are absent AND named, so absence is never guessed at.
    assert observation.params["temperature"] is None
    assert observation.usage is None
    assert observation.stop_reason == "unknown"
    assert "temperature" in observation.api_fields_unavailable
    assert "system_fingerprint" in observation.api_fields_unavailable
    metadata = observation.collection_metadata
    assert metadata is not None
    assert metadata["ui_model_label"] == "Claude 3 Opus"
    assert metadata["collected_by"] == "simonk"


def test_a_missing_hand_collected_cell_is_recorded_not_fatal(tmp_path, quiet):
    transcript = tmp_path / "hand.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "model_label": "opus-3-web",
                "question_id": "ctrl01",
                "condition": "direct",
                "sample_index": 1,
                "response": "4",
                "collected_at": "2026-09-21T10:00:00Z",
                "collected_by": "simonk",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    spec = write_spec(
        tmp_path,
        [
            {
                "label": "opus-3-web",
                "provider": "manual",
                "model": "claude-3-opus-web",
                "collection": "manual",
                "samples": 1,
                "transcript": "hand.jsonl",
                "collected_by": "simonk",
            }
        ],
        samples=1,
    )
    logs = tmp_path / "logs"
    summary = run_collection(spec, log_dir=logs, log=quiet)

    # Two cells were never collected; they are errors on the record, and the run
    # still completed and stored the one that was.
    assert summary.errors == 2
    observations, export_summary = export_logs(logs)
    assert export_summary.errors == 2
    collected = [o for o in observations if not o.error]
    assert len(collected) == 1
    assert collected[0].response == "4"


def test_the_analysis_tier_drops_only_duplicated_bytes(tmp_path, quiet):
    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    run_collection(spec, log_dir=logs, log=quiet)
    observation = export_logs(logs)[0][0]

    full = observation.project("full")
    analysis = observation.project("analysis")

    assert full["tier"] == "full"
    assert analysis["tier"] == "analysis"
    assert set(full) - set(analysis) == {"messages", "raw_request"}

    # Everything measured, and everything needed to reproduce it, survives.
    for field in (
        "response",
        "system_prompt",
        "user_prompt",
        "params",
        "stop_reason",
        "usage",
        "bank_sha256",
        "spec_sha256",
        "harness_commit",
        "provider_route",
        "service_tier",
    ):
        assert field in analysis, field
        assert analysis[field] == full[field]


def test_an_unknown_export_tier_is_refused(tmp_path, quiet):
    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    run_collection(spec, log_dir=logs, log=quiet)

    with pytest.raises(ValueError, match="unknown export tier"):
        export_logs(logs)[0][0].project("slim")


def test_the_dataset_is_one_gzipped_file_per_run_per_model(tmp_path, quiet):
    import gzip

    from model_observatory.records import write_dataset

    spec = write_spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    run_collection(spec, log_dir=logs, log=quiet)
    observations, _ = export_logs(logs)

    root = tmp_path / "dataset"
    written = write_dataset(observations, root)
    assert written == [root / "test-week" / "mock.jsonl.gz"]

    rows = [json.loads(line) for line in gzip.open(written[0], "rt", encoding="utf-8")]
    assert len(rows) == len(observations)
    assert {row["tier"] for row in rows} == {"analysis"}

    # A re-export refuses to replace a published file unless it is deliberate.
    with pytest.raises(ValueError, match="refusing to replace"):
        write_dataset(observations, root)

    # Deliberate replacement rewrites rather than appends.
    write_dataset(observations, root, replace=True)
    rows = [json.loads(line) for line in gzip.open(written[0], "rt", encoding="utf-8")]
    assert len(rows) == len(observations)
