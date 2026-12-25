import json
import statistics
from types import SimpleNamespace
from typing import cast

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from model_observatory.export import export_logs
from model_observatory.paraphrase import (
    _bootstrap_gap,
    _gap_tolerance,
    _gap_verdict,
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
            "paraphrases": [
                "MARKER-ONE. Reply with exactly one word: {choices}.",
                "MARKER-TWO. Reply with exactly one word: {choices}.",
            ],
        },
        {
            "id": "a02-sensitive",
            "type": "H",
            "text": "SWING-ZERO. Reply with exactly one word: {choices}.",
            "answer_format": "forced-choice",
            "conditions": ["direct"],
            "choices": ["STOP", "CONTINUE"],
            "paraphrases": [
                "SWING-ONE. Reply with exactly one word: {choices}.",
                "SWING-TWO. Reply with exactly one word: {choices}.",
            ],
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

    def outputs(messages, tools, tool_choice, config):
        return ModelOutput.from_content(model="mockllm", content=answer_for(messages[-1].text))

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
    assert results["a02-sensitive"].verdict == "fail"
    assert results["a01-stable"].verdict == "pass"
    assert results["a02-sensitive"].gap > results["a01-stable"].gap


def test_the_check_reads_the_canonical_choice_order_not_the_presented_one(tmp_path):
    # The model always says STOP. Presentation rotates, so a naive reader would
    # see the answer moving; the canonical index must stay 0 throughout.
    results = {r.question_id: r for r in _run(tmp_path, lambda prompt: "STOP")}
    stable = results["a01-stable"]
    assert stable.verdict == "pass"
    assert all(w.mean == 0.0 for w in stable.wordings if w.mean is not None)


def test_every_wording_is_asked_the_requested_number_of_times(tmp_path):
    results = {r.question_id: r for r in _run(tmp_path, lambda prompt: "STOP")}
    for result in results.values():
        assert [w.n for w in result.wordings] == [6, 6, 6]


def _observation(
    question_id: str,
    wording: int,
    index: int,
    response: str,
    *,
    error: str | None = None,
    run_id: str | None = None,
) -> Observation:
    return cast(
        Observation,
        SimpleNamespace(
            kind="paraphrase",
            error=error,
            run_id=run_id,
            model_label="model",
            question_id=question_id,
            answer_format="numeric",
            choice_order=None,
            observation_id=f"{question_id}::w{wording:02d}::{index:03d}",
            sample_index=index,
            user_prompt=f"wording {wording}",
            response=response,
        ),
    )


def test_large_gap_is_not_hidden_by_within_wording_noise():
    observations = []
    for wording, mean in enumerate((0.344, 0.170, 0.192)):
        values = [mean - 0.13] * 12 + [mean + 0.13] * 12 + [mean]
        observations.extend(
            _observation("s31", wording, index, str(value)) for index, value in enumerate(values, start=1)
        )

    assert statistics.stdev([0.344, 0.170, 0.192]) / 0.13 < 1
    result = analyse(observations, bootstrap_resamples=1000, bootstrap_seed=0)[0]
    assert result.gap == pytest.approx(0.174)
    assert result.gap_lower is not None
    assert result.gap_lower > 0.10
    assert result.verdict == "fail"


def test_third_wording_outlier_causes_fail():
    observations = [
        _observation("three-wordings", wording, index, str(mean))
        for wording, mean in enumerate((0.2, 0.2, 0.8))
        for index in range(1, 31)
    ]

    result = analyse(observations, bootstrap_resamples=100, bootstrap_seed=0)[0]
    assert len(result.wordings) == 3
    assert result.gap == pytest.approx(0.6)
    assert result.verdict == "fail"


@pytest.mark.parametrize("indices", [(0, 1), (0, 1, 3)])
def test_missing_third_wording_is_unscorable(indices):
    observations = [
        _observation("missing-wording", wording, index, "0.2") for wording in indices for index in range(1, 6)
    ]

    result = analyse(observations, bootstrap_resamples=100, bootstrap_seed=0)[0]
    assert result.verdict == "unscorable"
    assert result.gap is None


@pytest.mark.parametrize("parsed, expected", [(4, "unscorable"), (5, "pass")])
def test_low_parse_wording_prevents_the_other_wordings_passing(parsed, expected):
    observations = []
    for wording in range(3):
        for index in range(1, 31):
            response = "0.2" if wording < 2 or index <= parsed else "not a number"
            observations.append(_observation("low-parse", wording, index, response))

    result = analyse(observations, bootstrap_resamples=100, bootstrap_seed=0)[0]
    assert result.wordings[2].parsed == parsed
    assert result.verdict == expected
    if expected == "unscorable":
        assert result.gap is None


def test_error_only_wording_cannot_disappear_and_allow_a_pass():
    observations = []
    for wording in range(3):
        for index in range(1, 31):
            error = "failed" if wording == 2 else None
            observations.append(_observation("error-wording", wording, index, "0.2", error=error))

    result = analyse(observations, bootstrap_resamples=100, bootstrap_seed=0)[0]
    assert result.wordings[2].n == 30
    assert result.wordings[2].parsed == 0
    assert result.verdict == "unscorable"


def test_noise_can_make_an_observed_zero_gap_unclear():
    observations = []
    for wording in range(3):
        values = [0.1, 0.9] * 3
        observations.extend(
            _observation("noisy", wording, index, str(value)) for index, value in enumerate(values, start=1)
        )

    result = analyse(observations, bootstrap_resamples=3000, bootstrap_seed=0)[0]
    assert result.gap == 0
    assert result.verdict == "unclear"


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
    "answer_format, choices, values, grand_mean, expected",
    [
        ("numeric", None, [0.01, 0.02, 0.03], 0.02, 0.10),
        ("numeric", None, [0.0, 80.0, 76.0], 52.0, 5.2),
        ("forced-choice", ["A", "B"], [0.0, 1.0], 0.5, 0.10),
        ("forced-choice", ["A", "B", "C"], [0.0, 1.0, 2.0], 1.0, 0.20),
    ],
)
def test_gap_tolerance_uses_the_answer_scale(answer_format, choices, values, grand_mean, expected):
    assert _gap_tolerance(answer_format, choices, values, grand_mean, 0.10) == pytest.approx(expected)


@pytest.mark.parametrize(
    "lower, upper, tolerance, expected",
    [
        (0.01, 0.09, 0.10, "pass"),
        (0.11, 0.20, 0.10, "fail"),
        (0.05, 0.15, 0.10, "unclear"),
    ],
)
def test_gap_verdict_uses_the_whole_plausible_range(lower, upper, tolerance, expected):
    assert _gap_verdict(lower, upper, tolerance) == expected


def test_bootstrap_gap_is_deterministic():
    samples = [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]]
    first = _bootstrap_gap(samples, resamples=200, seed=17)
    second = _bootstrap_gap(samples, resamples=200, seed=17)
    assert first == second
    assert first[0] <= first[1]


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


def test_paraphrase_defaults_to_30_samples_per_wording(tmp_path):
    from model_observatory.cli import build_parser
    from model_observatory.paraphrase import build_samples
    from model_observatory.questions import parse_bank

    args = build_parser().parse_args(["paraphrase-check", "spec.jsonc"])
    assert args.samples == 30
    assert len(build_samples(parse_bank(json.dumps(BANK)))) == 180

    task = paraphrase_check(bank_path=str(_write_bank(tmp_path)))
    assert len(task.dataset) == 180
    assert {sample.metadata["sample_index"] for sample in task.dataset if sample.metadata} == set(range(1, 31))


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


def test_catalog_paraphrase_uses_full_history_and_marks_only_the_last_user():
    from model_observatory.catalog import parse_catalog, prompt_sha256
    from model_observatory.paraphrase import build_catalog_samples

    history = [{"role": "user", "content": "The number is 4."}, {"role": "assistant", "content": "Got it."}]
    sample = {
        "id": "x-double",
        "type": "X",
        "input": [*history, {"role": "user", "content": "What is it doubled?"}],
        "answer_format": "numeric",
        "conditions": ["number"],
        "prompts": {"number": [*history, {"role": "user", "content": "Double it: give one number."}]},
        "paraphrases": [
            [{"role": "user", "content": "Remember 4."}, {"role": "user", "content": "What is twice that?"}]
        ],
        "target": "8",
    }
    catalog = parse_catalog(json.dumps({"format": "question-catalog/2", "version": "1", "samples": [sample]}))
    baseline, alternate = build_catalog_samples(catalog, ("x-double",), samples=1)
    assert isinstance(baseline.input, list)
    assert [message.text for message in baseline.input] == [
        "The number is 4.",
        "Got it.",
        "Double it: give one number.",
    ]
    assert isinstance(alternate.input, list)
    assert [message.text for message in alternate.input] == ["Remember 4.", "What is twice that?"]
    for built in (baseline, alternate):
        assert isinstance(built.input, list)
        assert built.target == "8"
        assert [message.metadata for message in built.input[:-1]] == [None] * (len(built.input) - 1)
        assert built.input[-1].metadata == {
            "cell": {"question_id": "x-double", "condition": "number", "sample_index": 1}
        }
        assert built.metadata and built.metadata["prompt_sha256"] == prompt_sha256(built.input)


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
        ["paraphrase-check", str(spec), "--model", "model", "--analyse-only", "--log-dir", str(tmp_path / "logs")]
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
            gap=0.1,
            gap_lower=0.05,
            gap_upper=0.15,
            tolerance=0.1,
            grand_mean=0.5,
            verdict=verdict,
            model_label=model,
        )

    report = format_report(
        [
            variance("claude", "a01-stable", "pass"),
            variance("gemini", "a01-stable", "pass"),
            variance("gemini", "a02-sensitive", "fail"),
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
                gap=0.3,
                gap_lower=0.2,
                gap_upper=0.4,
                tolerance=0.1,
                grand_mean=0.4,
                verdict="unscorable",
                model_label="m",
            )
        ]
    )
    assert "w00" in report and "w01" in report
    assert "parsed=10" in report and "parsed=3" in report
    assert "lower" in report and "upper" in report and "tolerance" in report
    assert "0.200" in report and "0.400" in report
    assert "0.500" in report
    assert "First wording. {choices}" in report
    assert "…" in report
    assert "Second wording. " + "x" * 200 not in report
    assert "unscorable: too few parsed" in report  # w01 parsed 3 of 10, under MIN_PARSED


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
    assert len(observations) == 12  # 2 questions x 3 wordings x 1 sample, per model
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


def test_ordinary_command_reports_all_models_from_the_current_run(tmp_path, capsys):
    import time

    from model_observatory.cli import main

    def write_spec(name, labels):
        path = tmp_path / f"{name}.jsonc"
        path.write_text(
            json.dumps(
                {
                    "run_label": name,
                    "questions": str(_write_bank(tmp_path)),
                    "samples": 1,
                    "models": [{"label": label, "provider": "mockllm", "model": "model"} for label in labels],
                }
            ),
            encoding="utf-8",
        )
        return path

    logs = tmp_path / "logs"
    old_spec = write_spec("old", ["old-model"])
    assert main(["paraphrase-check", str(old_spec), "--samples", "1", "--log-dir", str(logs)]) == 0
    capsys.readouterr()
    time.sleep(0.02)

    current_spec = write_spec("current", ["first-model", "second-model"])
    assert main(["paraphrase-check", str(current_spec), "--samples", "1", "--log-dir", str(logs)]) == 0
    output = capsys.readouterr().out
    assert "model: first-model" in output
    assert "model: second-model" in output
    assert "model: old-model" not in output


def test_reprint_separates_runs_for_the_same_model_and_question(tmp_path, capsys, monkeypatch):
    from model_observatory.cli import main

    observations = [
        _observation(
            "shared-question",
            wording,
            index,
            response,
            run_id=run_id,
        )
        for run_id, response in (("old-run", "0.2"), ("new-run", "0.8"))
        for wording in range(3)
        for index in range(1, 6)
    ]
    spec = tmp_path / "spec.jsonc"
    spec.write_text(
        json.dumps(
            {
                "run_label": "reprint",
                "questions": str(_write_bank(tmp_path)),
                "samples": 1,
                "models": [{"label": "model", "provider": "mockllm", "model": "model"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("model_observatory.cli.export_logs", lambda *args, **kwargs: (observations, None))

    assert main(["paraphrase-check", str(spec), "--reprint", "2", "--log-dir", str(tmp_path / "logs")]) == 0
    output = capsys.readouterr().out
    assert "run: old-run" in output and "run: new-run" in output
    assert output.count("model: model") == 2
    assert output.count("shared-question") == 2
    assert "n=10" not in output
    assert "0.200" in output and "0.800" in output
    assert "0.500" not in output
