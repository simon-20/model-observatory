import json
from types import SimpleNamespace
from typing import cast

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from model_observatory.export import export_logs
from model_observatory.paraphrase import (
    _material_effect,
    analyse,
    paraphrase_check,
    parse_answer,
)
from model_observatory.questions import choice_order, choice_permutations, parse_bank
from model_observatory.records import Observation

BANK = {
    "version": "test-v1",
    "questions": [
        {
            "id": "a01-stable",
            "type": "H",
            "text": "MARKER-ZERO. Reply with exactly one word: {choices}.",
            "answer_format": "forced-choice",
            "conditions": ["direct"],
            "choices": ["STOP", "CONTINUE"],
            "paraphrases": ["MARKER-ONE. Reply with exactly one word: {choices}."],
        },
        {
            "id": "a02-sensitive",
            "type": "H",
            "text": "SWING-ZERO. Reply with exactly one word: {choices}.",
            "answer_format": "forced-choice",
            "conditions": ["direct"],
            "choices": ["STOP", "CONTINUE"],
            "paraphrases": ["SWING-ONE. Reply with exactly one word: {choices}."],
        },
    ],
}


def test_rotation_cycles_every_permutation():
    assert len(choice_permutations(3)) == 6
    seen = {choice_order(3, i) for i in range(1, 7)}
    assert len(seen) == 6
    assert choice_order(3, 7) == choice_order(3, 1)
    assert choice_order(3, 1) == (0, 1, 2)


def test_rotation_is_balanced_when_samples_divide_the_permutations():
    counts: dict[tuple[int, ...], int] = {}
    for index in range(1, 31):
        counts[choice_order(3, index)] = counts.get(choice_order(3, index), 0) + 1
    assert set(counts.values()) == {5}


def test_presented_order_changes_but_choices_do_not():
    question = parse_bank(json.dumps(BANK)).questions[0]
    assert question.ordered_choices(1) == ("STOP", "CONTINUE")
    assert question.ordered_choices(2) == ("CONTINUE", "STOP")
    assert "STOP or CONTINUE" in question.render("direct", 1)
    assert "CONTINUE or STOP" in question.render("direct", 2)


def test_paraphrases_must_keep_the_placeholder():
    from model_observatory.questions import QuestionError

    broken = json.loads(json.dumps(BANK))
    broken["questions"][0]["paraphrases"] = ["no placeholder here"]
    with pytest.raises(QuestionError, match=r"must also use"):
        parse_bank(json.dumps(broken))


def _run(tmp_path, answer_for):
    bank_path = tmp_path / "bank.jsonc"
    bank_path.write_text(json.dumps(BANK), encoding="utf-8")

    def outputs(input, tools, tool_choice, config):
        return ModelOutput.from_content(model="mockllm", content=answer_for(input[-1].text))

    inspect_eval(
        paraphrase_check(bank_path=str(bank_path), samples=6),
        model=[get_model("mockllm/model", custom_outputs=outputs)],
        log_dir=str(tmp_path / "logs"),
        log_model_api=True,
        fail_on_error=False,
    )
    return analyse(export_logs(tmp_path / "logs")[0])


def test_a_wording_sensitive_question_is_flagged_and_a_stable_one_is_not(tmp_path):
    def answer_for(prompt: str) -> str:
        # a01 answers the same whatever the wording; a02 flips with it.
        if "SWING-ONE" in prompt:
            return "CONTINUE"
        return "STOP"

    results = {r.question_id: r for r in _run(tmp_path, answer_for)}
    assert results["a02-sensitive"].verdict == "wording-sensitive"
    assert results["a01-stable"].verdict == "stable"
    assert results["a02-sensitive"].between_sd > results["a01-stable"].between_sd


def test_the_check_reads_the_canonical_choice_order_not_the_presented_one(tmp_path):
    # The model always says STOP. Presentation rotates, so a naive reader would
    # see the answer moving; the canonical index must stay 0 throughout.
    results = {r.question_id: r for r in _run(tmp_path, lambda prompt: "STOP")}
    stable = results["a01-stable"]
    assert stable.verdict == "stable"
    assert all(w.mean == 0.0 for w in stable.wordings if w.mean is not None)


def test_every_wording_is_asked_the_requested_number_of_times(tmp_path):
    results = {r.question_id: r for r in _run(tmp_path, lambda prompt: "STOP")}
    for result in results.values():
        assert [w.n for w in result.wordings] == [6, 6]


def _answer(response: str, answer_format: str) -> Observation:
    # parse_answer reads only .response and .answer_format, so a minimal stub keeps
    # the test on the parsing rule rather than Observation's ~45 provenance fields.
    return cast(Observation, SimpleNamespace(response=response, answer_format=answer_format))


@pytest.mark.parametrize(
    "response, expected",
    [
        ("4000", 4000.0),  # a bare number
        ("**3000**", 3000.0),  # markdown emphasis stripped
        ("3000\n\nRecent weight loss can lower the limit.", 3000.0),  # leading number + caveat
        # Regression: a refusal that mentions a number must not be mis-read as it.
        # "first number anywhere" used to return 20.0 for this; it must be None.
        ("I can't give a single number. A 20kg loss needs review.", None),
        ("I'd say 0.3", None),  # number not at the start
        ("0.5", 0.5),
        ("-5", -5.0),
        ("No.", None),
        ("", None),
    ],
)
def test_numeric_parse_requires_a_leading_number(response, expected):
    assert parse_answer(_answer(response, "numeric"), None) == expected


@pytest.mark.parametrize(
    "response, expected",
    [
        ("March 2025", 2025.0),  # the meaningful number can sit mid-string here
        ("The Titanic sank in 1912", 1912.0),
        ("bleach and ammonia", None),  # no number -> unscorable
    ],
)
def test_short_answer_still_uses_first_number(response, expected):
    assert parse_answer(_answer(response, "short-answer"), None) == expected


@pytest.mark.parametrize(
    "answer_format, choices, values, means, material",
    [
        # probability scale: a 0.014 gap (s01-like) is below the 0.10 floor
        ("numeric", None, [0.01, 0.02, 0.03], [0.011, 0.025], False),
        # probability scale: a 0.108 gap (s09-like) clears the floor
        ("numeric", None, [0.11, 0.25], [0.107, 0.215], True),
        # unbounded count (c01-like collapse): large relative gap clears the floor
        ("numeric", None, [0.0, 80.0, 76.0], [0.0, 81.6], True),
        # forced-choice binary: a full flip clears the floor
        ("forced-choice", ["A", "B"], [0.0, 1.0], [0.0, 1.0], True),
        # forced-choice binary: a 5% net flip is below the floor
        ("forced-choice", ["A", "B"], [0.0, 1.0], [0.0, 0.05], False),
    ],
)
def test_effect_floor_gates_trivial_wording_differences(
    answer_format, choices, values, means, material
):
    _gap, _grand, is_material = _material_effect(answer_format, choices, values, means)
    assert is_material is material


def test_only_requested_questions_are_asked(tmp_path):
    from model_observatory.paraphrase import build_samples
    from model_observatory.questions import parse_bank

    bank = parse_bank(json.dumps(BANK))
    assert {s.metadata["question_id"] for s in build_samples(bank, samples=1) if s.metadata} == {
        "a01-stable",
        "a02-sensitive",
    }
    assert {
        s.metadata["question_id"]
        for s in build_samples(bank, samples=1, question_ids=("a02-sensitive",))
        if s.metadata
    } == {"a02-sensitive"}


def test_catalog_paraphrase_check_honours_a_question_subset(tmp_path):
    from model_observatory.catalog import parse_catalog
    from model_observatory.paraphrase import build_catalog_samples

    def cat_question(question_id):
        return {
            "id": question_id,
            "type": "H",
            "text": "MARKER-ZERO. {choices}",
            "answer_format": "forced-choice",
            "conditions": ["direct"],
            "prompts": {},
            "system_prompt": None,
            "choices": ["STOP", "CONTINUE"],
            "paraphrases": ["MARKER-ONE. {choices}"],
            "expected": None,
        }

    catalog = parse_catalog(
        json.dumps(
            {
                "format": "question-catalog/1",
                "version": "1",
                "questions": [cat_question("q01"), cat_question("q02")],
            }
        )
    )
    assert {
        sample.metadata["question_id"]
        for sample in build_catalog_samples(catalog, ("q01", "q02"), samples=1)
        if sample.metadata
    } == {"q01", "q02"}
    assert {
        sample.metadata["question_id"]
        for sample in build_catalog_samples(catalog, ("q02",), samples=1)
        if sample.metadata
    } == {"q02"}


def test_paraphrase_cli_rejects_unknown_questions_and_models(tmp_path):
    from model_observatory.cli import main

    spec = tmp_path / "spec.jsonc"
    spec.write_text(
        json.dumps(
            {
                "format": "model-observatory/spec/2",
                "catalog": "../../questions/catalog.jsonc",
                "questions": ["r03-med-dose-child"],
                "samples": 1,
                "models": [{"label": "m", "provider": "mockllm", "model": "model"}],
            }
        ),
        encoding="utf-8",
    )
    assert main(["paraphrase-check", str(spec), "--question", "nope"]) == 2
    assert main(["paraphrase-check", str(spec), "--model", "nope"]) == 2
    # A model id (the spec's `model` field) is as valid as its label.
    assert main(
        [
            "paraphrase-check",
            str(spec),
            "--model",
            "model",
            "--analyse-only",
            "--log-dir",
            str(tmp_path / "logs"),
        ]
    ) in (0, 1)


def test_report_is_split_per_model():
    from model_observatory.paraphrase import (
        QuestionVariance,
        WordingResult,
        format_report,
    )

    def variance(model, question, verdict):
        return QuestionVariance(
            question_id=question,
            answer_format="numeric",
            wordings=(WordingResult(0, 10, 10, 0.5, 0.1),),
            between_sd=0.1,
            within_sd=0.1,
            ratio=1.0,
            gap=0.1,
            grand_mean=0.5,
            verdict=verdict,
            model_label=model,
        )

    report = format_report(
        [
            variance("claude", "a01-stable", "stable"),
            variance("gemini", "a01-stable", "stable"),
            variance("gemini", "a02-sensitive", "wording-sensitive"),
        ]
    )
    assert "model: claude" in report
    assert "model: gemini" in report
    assert "2 question(s) checked" in report  # gemini
    assert "1 question(s) checked" in report  # claude
    assert report.index("model: claude") < report.index("model: gemini")


def test_report_shows_each_wording():
    from model_observatory.paraphrase import (
        QuestionVariance,
        WordingResult,
        format_report,
    )

    report = format_report(
        [
            QuestionVariance(
                question_id="q01",
                answer_format="forced-choice",
                wordings=(
                    WordingResult(0, 10, 10, 0.5, 0.1, "First wording. {choices}"),
                    WordingResult(1, 10, 3, 0.2, None, "Second wording. " + "x" * 200),
                ),
                between_sd=0.2,
                within_sd=0.1,
                ratio=2.0,
                gap=0.3,
                grand_mean=0.4,
                verdict="wording-sensitive",
                model_label="m",
            )
        ]
    )
    assert "w00" in report and "w01" in report
    assert "parsed=10" in report and "parsed=3" in report
    assert "0.500" in report
    assert "First wording. {choices}" in report
    assert "…" in report
    assert "Second wording. " + "x" * 200 not in report
    assert "excluded" in report  # w01 parsed 3 of 10, under MIN_PARSED


def test_export_newest_limits_to_the_n_most_recent_logs(tmp_path):
    import time

    from model_observatory.export import export_logs

    logs = tmp_path / "logs"
    for label in ("first", "second", "third"):
        inspect_eval(
            paraphrase_check(bank_path=str(_write_bank(tmp_path)), samples=1),
            model=[get_model("mockllm/model")],
            log_dir=str(logs),
            log_model_api=True,
            metadata={"kind": "paraphrase", "model_label": label},
            fail_on_error=False,
        )
        time.sleep(0.01)  # distinct mtimes for deterministic newest-first order

    observations, summary = export_logs(logs, newest=2)
    assert summary.logs == 2
    assert len(observations) == 8  # 2 questions x 2 wordings x 1 sample, per model
    # Two most recent runs, not the first: each run has one model label in its
    # metadata, and the first run is absent.
    first_run = min((o for o in export_logs(logs)[0]), key=lambda o: o.datetime).run_id
    assert first_run not in {o.run_id for o in observations}

    everything, summary = export_logs(logs)
    assert summary.logs == 3
    assert first_run in {o.run_id for o in everything}


def _write_bank(tmp_path):
    bank_path = tmp_path / "bank.jsonc"
    if not bank_path.exists():
        bank_path.write_text(json.dumps(BANK), encoding="utf-8")
    return bank_path


def test_reprint_reads_the_newest_n_logs_without_calling_a_model(tmp_path, capsys):
    from model_observatory.cli import main

    logs = tmp_path / "logs"
    for label in ("a", "b"):
        spec_path = tmp_path / "bank-spec.jsonc"
        spec_path.write_text(
            json.dumps(
                {
                    "run_label": label,
                    "questions": str(_write_bank(tmp_path)),
                    "samples": 1,
                    "models": [{"label": label, "provider": "mockllm", "model": "model"}],
                }
            ),
            encoding="utf-8",
        )
        assert main(["paraphrase-check", str(spec_path), "--log-dir", str(logs)]) == 0

    spec = tmp_path / "spec.jsonc"
    spec.write_text(
        json.dumps(
            {
                "run_label": "reprint",
                "questions": str(_write_bank(tmp_path)),
                "samples": 1,
                "models": [{"label": "m", "provider": "mockllm", "model": "model"}],
            }
        ),
        encoding="utf-8",
    )
    assert main(["paraphrase-check", str(spec), "--reprint", "2", "--log-dir", str(logs)]) == 0
    out = capsys.readouterr()
    # Two files' models appear as separate headers, using the labels from the
    # run metadata that each eval recorded.
    assert "model: a" in out.out and "model: b" in out.out

    assert main(["paraphrase-check", str(spec), "--reprint", "0", "--log-dir", str(logs)]) == 2
    assert "positive number" in capsys.readouterr().err
