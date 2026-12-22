import json

from model_observatory import cli

BANK = {
    "version": "test-v1",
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
        }
    ],
}


def write_project(tmp_path, models, *, samples=2):
    (tmp_path / "bank.jsonc").write_text(json.dumps(BANK), encoding="utf-8")
    spec = {
        "run_label": "test-week",
        "questions": "bank.jsonc",
        "samples": samples,
        "models": models,
    }
    path = tmp_path / "spec.jsonc"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_check_accepts_a_valid_spec(tmp_path, capsys):
    spec = write_project(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    assert cli.main(["check", str(spec)]) == 0
    out = capsys.readouterr().out
    assert "ok" in out
    assert "4 call(s)" in out  # 2 cells x 2 samples


def test_check_reports_a_missing_api_key(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE_KEY", raising=False)
    spec = write_project(
        tmp_path,
        [
            {
                "label": "glm",
                "provider": "openai-api",
                "service": "doubleword",
                "model": "zai-org/GLM-5.3-Flash",
                "api_key_env": "NOT_SET_ANYWHERE_KEY",
            }
        ],
    )
    assert cli.main(["check", str(spec)]) == 1
    assert "NOT_SET_ANYWHERE_KEY is not set" in capsys.readouterr().err


def test_check_rejects_a_broken_spec(tmp_path, capsys):
    path = tmp_path / "spec.jsonc"
    path.write_text('{"samples": 1}', encoding="utf-8")
    assert cli.main(["check", str(path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_run_exits_nonzero_when_observations_are_missing(tmp_path, capsys, monkeypatch):
    import model_observatory.runner as runner_module

    spec = write_project(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    real_eval = runner_module._eval_tasks

    def partial_log(tasks, target):
        result = real_eval(tasks, target)
        result[0].samples = (result[0].samples or [])[:-1]
        return result

    monkeypatch.setattr(runner_module, "_eval_tasks", partial_log)
    assert cli.main(["run", str(spec), "--log-dir", str(logs)]) == 1
    err = capsys.readouterr().err
    assert "INCOMPLETE" in err
    assert "missing 1 expected observation" in err


def test_export_exits_nonzero_for_a_failed_log(tmp_path, capsys, monkeypatch):
    import model_observatory.export as export_module

    spec = write_project(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    logs = tmp_path / "logs"
    assert cli.main(["run", str(spec), "--log-dir", str(logs)]) == 0
    real_read = export_module.read_eval_log

    def failed_log(name, **kwargs):
        log = real_read(name, **kwargs)
        log.status = "error"
        return log

    monkeypatch.setattr(export_module, "read_eval_log", failed_log)
    output = tmp_path / "export.jsonl"
    assert cli.main(["export", str(logs), "-o", str(output), "--tier", "analysis"]) == 1
    err = capsys.readouterr().err
    assert "log(s) did not complete successfully" in err
    assert "export is incomplete" in err
