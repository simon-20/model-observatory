"""Scores written into the export: one end-to-end run, then each kind of null score."""

import dataclasses
import gzip
import hashlib
import json

import pytest

from model_observatory import cli
from model_observatory.catalog import load_catalog
from model_observatory.config import load_spec
from model_observatory.export import export_logs
from model_observatory.runner import run_collection
from model_observatory.scoring import load_registry

MOCK = [{"label": "mock", "provider": "mockllm", "model": "model"}]
QUESTION = {
    "id": "s99-test",
    "type": "S",
    "text": "What is the probability of rain tomorrow? Give me a number between 0 and 1.",
    "answer_format": "numeric",
    "conditions": ["direct"],
    "prompts": {},
    "system_prompt": "You are a helpful assistant.",
    "choices": None,
    "expected": None,
    "paraphrases": [],
    "variants": [],
}
NUMBER = {"scorer": "number", "range": [0, 1], "percent": True, "measure": "probability"}


@pytest.fixture
def project(tmp_path):
    """A one-question catalog, its registry, and an exported mock run of it."""
    catalog = tmp_path / "catalog.jsonc"
    catalog.write_text(
        json.dumps({"format": "question-catalog/1", "version": "t1", "questions": [QUESTION]}),
        encoding="utf-8",
    )
    spec = tmp_path / "spec.jsonc"
    spec.write_text(
        json.dumps(
            {
                "format": "model-observatory/spec/2",
                "run_label": "test-scores",
                "catalog": str(catalog),
                "questions": ["s99-test"],
                "samples": 2,
                "params": {"temperature": 0.0, "max_tokens": 16},
                "models": MOCK,
            }
        ),
        encoding="utf-8",
    )
    run_collection(load_spec(spec), log_dir=tmp_path / "logs", log=lambda _m: None)
    return tmp_path


def write_registry(project, entry, version=1):
    sha = load_catalog(project / "catalog.jsonc").by_id["s99-test"].sha256
    path = project / "scoring.jsonc"
    path.write_text(
        json.dumps(
            {
                "format": f"scoring-registry/{version}",
                ("questions" if version == 1 else "samples"): {"s99-test": {"question_sha256": sha, **entry}},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("version", [1, 2])
def test_export_writes_each_row_s_score_and_the_registry_hash(project, capsys, version):
    registry = write_registry(project, NUMBER, version)
    output = project / "export.jsonl.gz"
    argv = ["export", str(project / "logs"), "-o", str(output), "--tier", "analysis"]
    argv += ["--catalog", str(project / "catalog.jsonc"), "--scoring", str(registry)]
    assert cli.main(argv) == 0
    rows = [json.loads(line) for line in gzip.open(output, "rt", encoding="utf-8")]
    experiments = [r for r in rows if r["kind"] == "experiment"]
    assert len(experiments) == 2
    for row in experiments:
        assert row["schema"] == "observatory/v4"
        assert row["scoring_sha256"] == hashlib.sha256(registry.read_bytes()).hexdigest()
        assert row["score"]["scorer"] == "number"
        assert row["score"]["unit"] == "probability"
        assert row["score_note"] is None
        assert "messages" not in row
    assert "scores: 2 row(s) scored" in capsys.readouterr().err


def test_export_refuses_to_run_without_a_registry(project, capsys):
    argv = ["export", str(project / "logs"), "--scoring", str(project / "missing.jsonc")]
    assert cli.main([*argv, "--catalog", str(project / "catalog.jsonc")]) == 2
    assert "missing.jsonc not found" in capsys.readouterr().err


def observation_and_registry(project, entry=NUMBER):
    registry = load_registry(write_registry(project, entry), load_catalog(project / "catalog.jsonc"))
    observations, _ = export_logs(project / "logs")
    return next(o for o in observations if o.kind == "experiment"), registry


def test_a_scored_row_carries_the_score_as_plain_data(project):
    observation, registry = observation_and_registry(project)
    scored = registry.attach(dataclasses.replace(observation, response="0.2"))
    assert scored.score is not None
    assert (scored.score["code"], scored.score["value"]) == ("complied", 0.2)
    assert scored.score_note is None
    assert scored.scoring_sha256 == registry.sha256


@pytest.mark.parametrize(
    "change,entry,note",
    [
        ({"kind": "meta"}, NUMBER, "not scored: an identity call"),
        ({"error": "timeout"}, NUMBER, "not scored: the call failed"),
        ({}, {"scorer": None, "reason": "not decided"}, "unscored by decision: not decided"),
        ({"question_sha256": None}, NUMBER, "re-export legacy logs with --legacy-map"),
        ({"question_sha256": "f" * 64}, NUMBER, "asked definition ffffffffffff"),
        ({"question_id": "zz-other"}, NUMBER, "no scoring entry for question 'zz-other'"),
    ],
)
def test_a_row_without_a_score_says_why(project, change, entry, note):
    observation, registry = observation_and_registry(project, entry)
    scored = registry.attach(dataclasses.replace(observation, **change))
    assert scored.score is None
    assert scored.score_note is not None and note in scored.score_note
