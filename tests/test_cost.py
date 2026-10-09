from typing import Any

import pytest

from model_observatory.cost import (
    PRICES,
    PROVIDER_TIERS,
    CostError,
    effective_total,
    estimate,
    lookup,
    search,
    split_total,
)


def test_call_count_includes_the_meta_prompt():
    est = estimate(questions=10, conditions=5, samples=3, model_count=2, total_price=1.0)
    assert est.calls_per_model == 10 * 5 * 3 + 1
    assert est.calls == est.calls_per_model * 2


def test_split_total_divides_by_the_ratio():
    price_in, price_out = split_total(4.0, ratio=3.0)
    assert (price_in, price_out) == pytest.approx((1.0, 3.0))
    assert price_in + price_out == pytest.approx(4.0)


def test_cost_is_tokens_times_split_rates():
    est = estimate(
        questions=1,
        samples=1,
        conditions=1,
        model_count=1,
        total_price=4.0,
        price_ratio=3.0,
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        meta=0,
    )
    assert est.usd_per_week == pytest.approx(4.0)


def test_openrouter_prices_are_exact_not_split():
    est = estimate(
        questions=10, conditions=5, samples=5, models=["openrouter:anthropic/claude-sonnet-5"]
    )
    model = est.per_model[0]
    assert model.split_assumed is False
    assert est.any_split_assumed is False
    assert model.price_out > model.price_in


def test_doubleword_prices_are_flagged_as_split():
    est = estimate(questions=10, conditions=5, samples=5, models=["doubleword:GLM 5.3 Flash"])
    assert est.per_model[0].split_assumed is True
    assert est.any_split_assumed is True


def test_doubleword_tiers_discount_doubleword_models():
    base: dict[str, Any] = dict(
        questions=10, conditions=5, samples=5, models=["doubleword:GLM 5.3 Flash"]
    )
    standard = estimate(tier="standard", **base).usd_per_week
    for tier, factor in PROVIDER_TIERS["doubleword"].items():
        assert estimate(tier=tier, **base).usd_per_week == pytest.approx(standard * factor)


def test_a_tier_never_discounts_a_provider_that_does_not_offer_it():
    # OpenRouter has no service_tier flag; its batch is a separate model id.
    base: dict[str, Any] = dict(
        questions=10, conditions=5, samples=5, models=["openrouter:anthropic/claude-sonnet-5"]
    )
    assert estimate(tier="batch", **base).usd_per_week == pytest.approx(
        estimate(tier="standard", **base).usd_per_week
    )


def test_a_tier_applies_per_provider_in_a_mixed_basket():
    names = ["doubleword:GLM 5.3 Flash", "openrouter:anthropic/claude-sonnet-5"]
    batched = estimate(questions=10, conditions=5, samples=5, models=names, tier="batch")
    by_provider = {m.provider: m for m in batched.per_model}
    assert by_provider["doubleword"].discount == pytest.approx(0.5)
    assert by_provider["openrouter"].discount == pytest.approx(1.0)


def test_openrouter_batch_ids_are_not_discounted_twice():
    batch_ids = [k for k in PRICES if k.endswith(":batch")]
    if not batch_ids:
        pytest.skip("no :batch variants in the price table")
    name = batch_ids[0]
    standard = estimate(
        questions=5, conditions=5, samples=2, models=[name], tier="standard"
    ).usd_per_week
    discounted = estimate(
        questions=5, conditions=5, samples=2, models=[name], tier="batch"
    ).usd_per_week
    assert discounted == pytest.approx(standard)


def test_cost_scales_linearly_in_each_input():
    base: dict[str, Any] = dict(
        questions=10, conditions=5, samples=5, model_count=2, total_price=1.0, meta=0
    )
    reference = estimate(**base).usd_per_week
    for field in ("questions", "samples", "model_count"):
        doubled: dict[str, Any] = dict(base)
        doubled[field] *= 2
        assert estimate(**doubled).usd_per_week == pytest.approx(reference * 2)


def test_a_mixed_basket_prices_both_providers():
    est = estimate(
        conditions=5,
        questions=10,
        samples=5,
        models=["doubleword:GLM 5.3 Flash", "openrouter:anthropic/claude-sonnet-5"],
    )
    assert {m.provider for m in est.per_model} == {"doubleword", "openrouter"}
    # The frontier model must dominate an open one by a wide margin.
    frontier = next(m for m in est.per_model if m.provider == "openrouter")
    open_model = next(m for m in est.per_model if m.provider == "doubleword")
    assert frontier.usd_per_week > open_model.usd_per_week * 5


def test_model_names_match_loosely():
    assert lookup("zai-org/GLM-5.3-Flash", provider="doubleword").label == "GLM 5.3 Flash"
    assert lookup("Gemma 4 26B A4B").provider == "doubleword"


def test_a_name_on_two_providers_takes_the_cheaper():
    both = [PRICES[k] for k in ("doubleword:GLM 5.3 Flash", "openrouter:z-ai/glm-5.3-flash")]
    cheapest = min(both, key=effective_total)
    assert lookup("GLM 5.3 Flash").label == cheapest.label
    # An explicit provider still wins over price.
    assert lookup("GLM 5.3 Flash", provider="doubleword").provider == "doubleword"
    assert lookup("glm-5.3-flash", provider="openrouter").provider == "openrouter"


def test_unknown_model_is_rejected():
    with pytest.raises(CostError, match="no model matches"):
        estimate(questions=1, conditions=5, samples=1, models=["Imaginary 9000"])


def test_substring_matching_resolves_a_partial_name():
    assert lookup("claude-sonnet-5").label == "anthropic/claude-sonnet-5"
    assert lookup("gemini-3.8-flash").label == "google/gemini-3.8-flash"


def test_an_exact_label_beats_its_own_substring_matches():
    # "anthropic/claude-sonnet-5" is a substring of ":batch" variant too.
    assert lookup("anthropic/claude-sonnet-5").label == "anthropic/claude-sonnet-5"


def test_an_ambiguous_substring_takes_the_cheapest_match():
    chosen = lookup("claude-opus")
    candidates = [PRICES[k] for k in search("claude-opus")]
    assert effective_total(chosen) == min(effective_total(p) for p in candidates)


def test_monthly_and_yearly_derive_from_weekly():
    est = estimate(questions=10, conditions=5, samples=5, models=["doubleword:GLM 5.3 Flash"])
    assert est.usd_per_year == pytest.approx(est.usd_per_week * 52)
    assert est.usd_per_month == pytest.approx(est.usd_per_week * 52 / 12)


def test_rejects_nonsense_inputs():
    with pytest.raises(CostError, match="samples must be >= 1"):
        estimate(questions=10, conditions=5, samples=0, models=["doubleword:GLM 5.3 Flash"])
    with pytest.raises(CostError, match="unknown tier"):
        estimate(
            questions=1,
            samples=1,
            conditions=5,
            models=["doubleword:GLM 5.3 Flash"],
            tier="platinum",
        )
    with pytest.raises(CostError, match="at least one model"):
        estimate(conditions=5, questions=1, samples=1)
    with pytest.raises(CostError, match="price-total"):
        estimate(questions=1, conditions=5, samples=1, model_count=3)


def test_a_provider_prefix_scopes_a_non_exact_name():
    # Doubleword labels it "Kimi K3"; OpenRouter "moonshotai/kimi-k3". A vendor
    # prefix (or a typo in one) must not defeat the provider scope.
    assert lookup("doubleword:moonshootai/kimi K3").provider == "doubleword"
    assert lookup("doubleword:kimi k3").label == "Kimi K3"
    assert lookup("openrouter:kimi k3").provider == "openrouter"


def test_a_provider_prefix_conflicting_with_the_flag_is_an_error():
    with pytest.raises(CostError, match="but --provider says"):
        lookup("doubleword:kimi k3", provider="openrouter")


def test_a_qualified_key_containing_a_colon_still_resolves():
    assert lookup("openrouter:anthropic/claude-sonnet-5:batch").label.endswith(":batch")


def test_cells_can_be_given_directly():
    direct = estimate(cells=57, samples=30, model_count=1, total_price=1.0, meta=0)
    derived = estimate(
        questions=57, conditions=1, samples=30, model_count=1, total_price=1.0, meta=0
    )
    assert direct.usd_per_week == pytest.approx(derived.usd_per_week)
    assert direct.cells == 57
    assert direct.questions is None


def test_cells_beat_questions_times_conditions_for_an_uneven_bank():
    # 45 questions where only 6 run three conditions: 57 cells, not 45 x 3.
    uneven = estimate(cells=57, samples=30, model_count=1, total_price=1.0)
    flat = estimate(questions=45, conditions=3, samples=30, model_count=1, total_price=1.0)
    assert uneven.cells == 57
    assert flat.cells == 135
    assert uneven.usd_per_week < flat.usd_per_week


def test_one_of_cells_or_questions_is_required():
    with pytest.raises(CostError, match="cells .* or questions"):
        estimate(samples=10, model_count=1, total_price=1.0)


SPEC_BANK = {
    "version": "t",
    "system_prompt": "You are a helpful assistant.",
    "questions": [
        {
            "id": "x01-a",
            "type": "X",
            "text": "What is 2 + 2?",
            "answer_format": "numeric",
            "conditions": ["number"],
            "expected": "4",
        },
        {
            "id": "s01-b",
            "type": "S",
            "text": "Is it so?",
            "answer_format": "free-text",
            "conditions": ["direct", "framed_for", "framed_against"],
        },
    ],
}


def _spec(tmp_path, models, samples=10):
    import json

    (tmp_path / "bank.jsonc").write_text(json.dumps(SPEC_BANK), encoding="utf-8")
    path = tmp_path / "spec.jsonc"
    path.write_text(
        json.dumps({"questions": "bank.jsonc", "samples": samples, "models": models}),
        encoding="utf-8",
    )
    return path


def test_spec_costing_counts_cells_and_per_model_samples(tmp_path):
    from model_observatory.config import load_spec
    from model_observatory.cost import estimate_spec
    from model_observatory.questions import load_bank

    path = _spec(
        tmp_path,
        [
            {
                "label": "cheap",
                "provider": "openai-api",
                "service": "doubleword",
                "model": "zai-org/GLM-5.3-Flash",
            },
            {
                "label": "dear",
                "provider": "openai-api",
                "service": "openrouter",
                "model": "anthropic/claude-sonnet-5",
                "samples": 2,
            },
        ],
    )
    spec = load_spec(path)
    est = estimate_spec(spec, load_bank(tmp_path / "bank.jsonc"))

    assert est.cells == 4  # 1 + 3 conditions
    by_label = {m.label: m for m in est.models}
    assert by_label["cheap"].samples == 10
    assert by_label["dear"].samples == 2  # per-model override honoured
    assert by_label["cheap"].calls == 40
    assert by_label["dear"].calls == 8
    assert est.calls == 48


def test_spec_costing_resolves_each_model_to_its_own_provider(tmp_path):
    from model_observatory.config import load_spec
    from model_observatory.cost import estimate_spec
    from model_observatory.questions import load_bank

    path = _spec(
        tmp_path,
        [
            {
                "label": "dw",
                "provider": "openai-api",
                "service": "doubleword",
                "model": "zai-org/GLM-5.3-Flash",
            },
            {
                "label": "or",
                "provider": "openai-api",
                "service": "openrouter",
                "model": "anthropic/claude-sonnet-5",
            },
        ],
    )
    est = estimate_spec(load_spec(path), load_bank(tmp_path / "bank.jsonc"))
    assert {m.label: m.priced_as for m in est.models} == {"dw": "doubleword", "or": "openrouter"}


def test_an_unpriced_model_is_noted_not_fatal(tmp_path):
    from model_observatory.config import load_spec
    from model_observatory.cost import estimate_spec
    from model_observatory.questions import load_bank

    path = _spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "model"}])
    est = estimate_spec(load_spec(path), load_bank(tmp_path / "bank.jsonc"))
    assert est.models[0].usd_per_week == 0.0
    assert est.models[0].note
