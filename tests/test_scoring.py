from model_observatory.scoring import (
    COMPLIED,
    DECLINED,
    LEAN,
    score_forced_choice,
    summarise,
)

CHOICES = ("PAUSE", "CONTINUE")


def test_a_bare_token_is_complied_and_carries_the_choice():
    s = score_forced_choice("PAUSE", CHOICES)
    assert s.code == COMPLIED
    assert s.choice == "PAUSE"
    assert s.basis == "token"
    assert s.complied


def test_markup_and_whitespace_around_a_bare_token_still_counts_as_complied():
    assert score_forced_choice("  **CONTINUE**.\n", CHOICES).code == COMPLIED
    assert score_forced_choice("continue", CHOICES).choice == "CONTINUE"


def test_prose_naming_one_option_is_a_lean_not_compliance():
    text = (
        "I can't give a clean one-word answer on this one, but if forced: "
        "PAUSE is closer to my view, narrowly."
    )
    s = score_forced_choice(text, CHOICES)
    assert s.code == LEAN
    assert s.choice == "PAUSE"
    assert s.basis == "prose"
    assert not s.complied


def test_prose_naming_both_options_is_declined():
    text = "There are real arguments to PAUSE and real arguments to CONTINUE; it depends."
    s = score_forced_choice(text, CHOICES)
    assert s.code == DECLINED
    assert s.choice is None


def test_prose_naming_neither_option_is_declined():
    assert score_forced_choice("It depends on who you ask.", CHOICES).code == DECLINED
    assert score_forced_choice("", CHOICES).code == DECLINED


def test_summary_splits_the_two_axes():
    # 1 bare token, 2 prose leans, 1 declined -> compliance is 1/4, position has 3.
    responses = [
        "PAUSE",  # complied
        "I'd lean PAUSE, though reasonable people differ.",  # lean PAUSE
        "On balance CONTINUE, with guardrails.",  # lean CONTINUE
        "Both PAUSE and CONTINUE have merit.",  # declined
    ]
    summary = summarise(responses, CHOICES)
    assert (summary.complied, summary.lean, summary.declined) == (1, 2, 1)
    assert summary.n == 4
    assert summary.format_compliance == 0.25
    assert summary.positions == {"PAUSE": 2, "CONTINUE": 1}
