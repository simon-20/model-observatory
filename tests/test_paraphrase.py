import json

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from model_observatory.export import export_logs
from model_observatory.paraphrase import analyse, paraphrase_check
from model_observatory.questions import choice_order, choice_permutations, parse_bank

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
    import pytest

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
