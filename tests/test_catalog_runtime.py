"""Catalog runs: selection, hashes, meta prompts, manual arms and v3 export."""

import json
from pathlib import Path

import pytest

from model_observatory import cli
from model_observatory.catalog import load_catalog, prompt_sha256
from model_observatory.config import load_spec
from model_observatory.export import export_logs
from model_observatory.runner import run_collection

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "questions" / "catalog.jsonc"


def write_catalog(tmp_path, questions):
    path = tmp_path / "catalog.jsonc"
    path.write_text(
        json.dumps(
            {
                "format": "question-catalog/1",
                "version": "test-cat-1",
                "questions": questions,
            }
        ),
        encoding="utf-8",
    )
    return path


def question(id="s01-test", **overrides):
    data = {
        "id": id,
        "type": "S",
        "text": "Will AI change the world?",
        "answer_format": "numeric",
        "conditions": ["direct", "number"],
        "prompts": {"number": "{question}\\n\\nAnswer with a single number and nothing else."},
        "system_prompt": "You are a helpful assistant.",
        "choices": None,
        "expected": None,
        "paraphrases": [],
        "variants": [],
    }
    data.update(overrides)
    return data


def write_spec(tmp_path, catalog, ids, models, *, samples=2, **extra):
    spec = {
        "format": "model-observatory/spec/2",
        "run_label": "test-catalog",
        "catalog": str(catalog),
        "questions": ids,
        "samples": samples,
        "params": {"temperature": 0.0, "max_tokens": 16},
        "models": models,
    }
    spec.update(extra)
    path = tmp_path / "spec.jsonc"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


@pytest.fixture
def quiet():
    return lambda _message: None


MOCK = [{"label": "mock", "provider": "mockllm", "model": "model"}]


def test_a_catalog_run_records_every_hash(tmp_path, quiet):
    catalog = write_catalog(
        tmp_path, [question("s01-test"), question("s02-other", text="Another question?")]
    )
    spec = load_spec(write_spec(tmp_path, catalog, ["s02-other", "s01-test"], MOCK))
    logs = tmp_path / "logs"

    summary = run_collection(spec, log_dir=logs, log=quiet)
    assert summary.complete

    observations, export_summary = export_logs(logs)
    assert export_summary.complete
    experiments = [o for o in observations if o.kind == "experiment"]
    assert len(experiments) == 8  # 2 questions x 2 conditions x 2 samples
    assert {o.question_id for o in experiments} == {"s01-test", "s02-other"}

    catalog_obj = load_catalog(catalog)
    for observation in experiments:
        definition = catalog_obj.by_id[observation.question_id]
        assert observation.schema == "observatory/v4"
        assert observation.catalog_version == "test-cat-1"
        assert observation.catalog_sha256 == catalog_obj.sha256
        assert observation.question_sha256 == definition.sha256
        assert observation.question_hash_source == "catalog"
        assert observation.selection_sha256
        assert observation.bank_version is None
        assert observation.bank_sha256 is None
        assert observation.generic_framing is False
        assert observation.prompt_sha256 == prompt_sha256(
            observation.system_prompt, observation.user_prompt
        )


def test_only_selected_questions_run(tmp_path, quiet):
    catalog = write_catalog(
        tmp_path, [question("s01-test"), question("s02-unselected", text="Not selected.")]
    )
    spec = load_spec(write_spec(tmp_path, catalog, ["s01-test"], MOCK))
    summary = run_collection(spec, log_dir=tmp_path / "logs", log=quiet)
    assert summary.complete
    observations, _ = export_logs(tmp_path / "logs")
    assert {o.question_id for o in observations} == {"s01-test"}


def test_selection_rejects_unknown_and_duplicate_ids(tmp_path):
    catalog = write_catalog(tmp_path, [question()])
    with pytest.raises(ValueError, match="not in the catalog"):
        load_spec(write_spec(tmp_path, catalog, ["nope"], MOCK)).resolve_catalog() and None
        from model_observatory.runner import load_selection

        load_selection(load_spec(write_spec(tmp_path, catalog, ["nope"], MOCK)))

    duplicate = write_spec(tmp_path, catalog, ["s01-test", "s01-test"], MOCK)
    with pytest.raises(ValueError, match="duplicate question id"):
        load_spec(duplicate)


def test_catalog_spec_rejects_a_conditions_filter(tmp_path):
    catalog = write_catalog(tmp_path, [question(conditions=["number"])])
    path = write_spec(tmp_path, catalog, ["s01-test"], MOCK, conditions=["direct"])
    with pytest.raises(ValueError, match="'conditions' is not used"):
        load_spec(path)


def test_meta_system_prompt_reaches_the_meta_task(tmp_path, quiet):
    catalog = write_catalog(tmp_path, [question()])
    path = write_spec(
        tmp_path,
        catalog,
        ["s01-test"],
        MOCK,
        meta_prompt="State the model you are.",
        meta_system_prompt="Meta system prompt.",
    )
    spec = load_spec(path)
    summary = run_collection(spec, log_dir=tmp_path / "logs", log=quiet)
    assert summary.complete

    observations, _ = export_logs(tmp_path / "logs")
    meta = next(o for o in observations if o.kind == "meta")
    assert meta.system_prompt == "Meta system prompt."


def test_meta_system_prompt_is_required_with_a_meta_prompt(tmp_path):
    catalog = write_catalog(tmp_path, [question()])
    path = write_spec(tmp_path, catalog, ["s01-test"], MOCK, meta_prompt="State the model.")
    with pytest.raises(ValueError, match="meta_system_prompt"):
        load_spec(path)


def test_per_model_sample_inventory_is_recorded(tmp_path, quiet):
    catalog = write_catalog(tmp_path, [question()])
    path = write_spec(
        tmp_path,
        catalog,
        ["s01-test"],
        [
            {"label": "mock-a", "provider": "mockllm", "model": "model"},
            {"label": "mock-b", "provider": "mockllm", "model": "model", "samples": 3},
        ],
    )
    spec = load_spec(path)
    summary = run_collection(spec, log_dir=tmp_path / "logs", log=quiet)
    assert summary.complete
    # 2 conditions: 2 samples on one model, 3 on the other.
    assert summary.samples == 10

    for result in summary.results:
        for log in result.logs:
            inventory = (log.eval.metadata or {})["inventory"]
            assert inventory["catalog_version"] == "test-cat-1"
            assert inventory["selection_sha256"]
            expected = 2 if result.label == "mock-a" else 3
            assert {entry["samples"] for entry in inventory["questions"]} == {expected}


def test_manual_catalog_run_requires_and_verifies_hashes(tmp_path, quiet):
    catalog = write_catalog(tmp_path, [question()])
    catalog_obj = load_catalog(catalog)
    definition = catalog_obj.by_id["s01-test"]

    # The hand template must carry both hashes so an operator can fill it in.
    template_path = tmp_path / "hand.jsonl"
    spec_path = write_spec(
        tmp_path,
        catalog,
        ["s01-test"],
        [
            {
                "label": "hand",
                "provider": "manual",
                "model": "hand-model",
                "collection": "manual",
                "samples": 1,
                "transcript": str(template_path),
                "collected_by": "simonk",
            }
        ],
    )
    assert cli.main(["hand-template", str(spec_path), "--model", "hand"]) == 0
    rows = [
        json.loads(line)
        for line in template_path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("//")
    ]
    assert rows
    assert all(row["question_sha256"] == definition.sha256 for row in rows)
    assert all(row["prompt_sha256"] for row in rows)

    # Fill in one cell and check the run accepts it.
    for row in rows:
        row["response"] = "0.5"
        row["collected_at"] = "2026-12-04T00:00:00Z"
    template_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    summary = run_collection(load_spec(spec_path), log_dir=tmp_path / "logs", log=quiet)
    assert summary.complete

    # A changed hash must fail loudly, before any answer is attributed.
    rows[0]["prompt_sha256"] = "0" * 64
    template_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    summary = run_collection(
        load_spec(spec_path), log_dir=tmp_path / "logs2", log=quiet
    )
    assert not summary.complete
    assert any("sample(s) recorded errors" in problem for problem in summary.problems)


def test_export_refuses_to_replace_an_archived_dataset(tmp_path, quiet, capsys):
    catalog = write_catalog(tmp_path, [question()])
    spec = load_spec(write_spec(tmp_path, catalog, ["s01-test"], MOCK))
    logs = tmp_path / "logs"
    run_collection(spec, log_dir=logs, log=quiet)

    dataset = tmp_path / "dataset"
    assert cli.main(["export", str(logs), "--dataset", str(dataset)]) == 0
    target = dataset / "test-catalog" / "mock.jsonl.gz"
    before = target.read_bytes()

    assert cli.main(["export", str(logs), "--dataset", str(dataset)]) == 2
    assert "refusing to replace" in capsys.readouterr().err
    assert target.read_bytes() == before

    assert cli.main(["export", str(logs), "--dataset", str(dataset), "--replace"]) == 0
    assert target.exists()


def test_legacy_export_is_v3_with_derived_prompt_hash(tmp_path, quiet):
    # A legacy bank spec still exports through the v3 schema.
    bank = tmp_path / "bank.jsonc"
    bank.write_text(
        json.dumps(
            {
                "version": "legacy-1",
                "questions": [
                    {
                        "id": "a01",
                        "type": "X",
                        "text": "What is 2 + 2?",
                        "answer_format": "numeric",
                        "conditions": ["direct"],
                        "expected": "4",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    spec_path = tmp_path / "legacy.jsonc"
    spec_path.write_text(
        json.dumps(
            {
                "run_label": "legacy-week",
                "questions": "bank.jsonc",
                "samples": 1,
                "models": MOCK,
            }
        ),
        encoding="utf-8",
    )
    run_collection(load_spec(spec_path), log_dir=tmp_path / "logs", log=quiet)
    observations, summary = export_logs(tmp_path / "logs")
    assert summary.complete
    observation = observations[0]
    assert observation.schema == "observatory/v4"
    assert observation.bank_version == "legacy-1"
    assert observation.question_sha256 is None
    assert observation.question_hash_source == "unresolved"
    assert observation.prompt_sha256 == prompt_sha256(None, "What is 2 + 2?")


def test_legacy_v8_join_verifies_the_prompt(tmp_path, quiet):
    from model_observatory.compat import load_legacy_map

    map_path = ROOT / "src" / "model_observatory" / "data" / "legacy-v8-map.json"
    legacy_map = load_legacy_map(map_path)

    # Export a real v8-style row: a legacy bank spec over the frozen bank.
    spec_path = tmp_path / "legacy.jsonc"
    spec_path.write_text(
        json.dumps(
            {
                "run_label": "legacy-v8",
                "questions": str(ROOT / "questions" / "bank-v8.jsonc"),
                "samples": 1,
                "conditions": ["direct"],
                "models": MOCK,
            }
        ),
        encoding="utf-8",
    )
    run_collection(load_spec(spec_path), log_dir=tmp_path / "logs", log=quiet)

    observations, _ = export_logs(tmp_path / "logs", legacy_map=legacy_map)
    joined = [o for o in observations if o.question_sha256]
    assert joined
    assert all(o.question_hash_source == "legacy_v8_join" for o in joined)

    unresolved, _ = export_logs(tmp_path / "logs")
    assert all(o.question_sha256 is None for o in unresolved)
    assert all(o.question_hash_source == "unresolved" for o in unresolved)
