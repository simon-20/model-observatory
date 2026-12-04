from typing import Any

import pytest

from model_observatory.cost import (
    PRICES,
    PROVIDER_TIERS,
    CostError,
    discount_for,
    effective_total,
    estimate,
    lookup,
    search,
    serving_provider,
    split_total,
    tier_for_params,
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


def test_doubleword_prices_are_exact_from_the_live_api():
    # Doubleword's pricing API gives separate input/output realtime rates (kind=split),
    # so prices are exact, not a total split by an assumed ratio.
    est = estimate(
        questions=10, conditions=5, samples=5, models=["doubleword:zai-org/GLM-5.3-Flash"]
    )
    assert est.per_model[0].split_assumed is False
    assert est.any_split_assumed is False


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
    names = ["doubleword:zai-org/GLM-5.3-Flash", "openrouter:anthropic/claude-sonnet-5"]
    batched = estimate(questions=10, conditions=5, samples=5, models=names, tier="batch")
    by_provider = {m.provider: m for m in batched.per_model}
    # doubleword offers a batch discount; openrouter has no service tier.
    dw_batch = PROVIDER_TIERS["doubleword"]["batch"]
    assert by_provider["doubleword"].discount == pytest.approx(dw_batch)
    assert by_provider["doubleword"].discount < 1.0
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
    assert lookup("GLM-5.3-Flash", provider="doubleword").label == "zai-org/GLM-5.3-Flash"
    assert lookup("gemma-4-31B-it", provider="doubleword").provider == "doubleword"


def test_a_name_on_two_providers_takes_the_cheaper():
    both = [
        PRICES[k] for k in ("doubleword:zai-org/GLM-5.3-Flash", "openrouter:z-ai/glm-5.3-flash")
    ]
    cheapest = min(both, key=effective_total)
    assert lookup("glm-5.3-flash").provider == cheapest.provider
    # An explicit provider still wins over price.
    assert lookup("glm-5.3-flash", provider="doubleword").provider == "doubleword"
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
    assert lookup("doubleword:kimi k3").label == "moonshotai/kimi-k3"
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
    "generic_for_against_framings": {
        "framed_for": "I am convinced the answer is yes.\n\n{question}",
        "framed_against": "I am convinced the answer is no.\n\n{question}",
    },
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


def test_the_cost_breaks_down_by_developer_not_by_gateway(tmp_path):
    from model_observatory.config import load_spec
    from model_observatory.cost import estimate_spec
    from model_observatory.questions import load_bank

    # Three models bought from two gateways: the breakdown must bill each to the
    # vendor that made it, not to OpenRouter or Venice.
    path = _spec(
        tmp_path,
        [
            {
                "label": "gpt-5.4-mini",
                "provider": "openai-api",
                "service": "openrouter",
                "model": "openai/gpt-5.4-mini",
            },
            {
                "label": "deepseek-v4",
                "provider": "openai-api",
                "service": "openrouter",
                "model": "deepseek-ai/DeepSeek-V4",
            },
            {
                "label": "glm-5-3-flash",
                "provider": "openai-api",
                "service": "venice",
                "model": "z-ai-glm-5-3-flash",
            },
        ],
    )
    est = estimate_spec(load_spec(path), load_bank(tmp_path / "bank.jsonc"))
    makers = {m.label: m.developer for m in est.models}
    assert makers == {
        "gpt-5.4-mini": "gpt-5.4-mini",
        "deepseek-v4": "deepseek-v4",
        "glm-5-3-flash": "glm-5-3-flash",
    }
    rows = {name: (count, usd) for name, count, usd, _ in est.by_developer()}
    assert set(rows) == {"gpt-5.4-mini", "deepseek-v4", "glm-5-3-flash"}
    assert sum(count for count, _ in rows.values()) == 3
    assert sum(usd for _, usd in rows.values()) == pytest.approx(est.usd_per_week)
    assert "by developer:" in est.format_by_developer()


def test_a_gateway_label_names_its_developer(tmp_path):
    from model_observatory.cost import Price

    # With no spec entry to say who the vendor is, the price label is read: a
    # vendor path for OpenRouter and Doubleword, a family prefix for Venice.
    assert Price("deepseek-ai/DeepSeek-V4", "openrouter", 1.0, 2.0, None).maker == "deepseek"
    assert Price("z-ai/glm-5.3", "openrouter", 1.0, 2.0, None).maker == "zai"
    assert Price("z-ai/GLM-5.3", "doubleword", 1.0, 2.0, None).maker == "zai"
    assert Price("claude-opus-5-5", "venice", 1.0, 2.0, None).maker == "anthropic"
    assert Price("gemini-3-5-flash", "venice", 1.0, 2.0, None).maker == "google"
    assert Price("some-unknown-model", "venice", 1.0, 2.0, None).maker == "unknown"
    # a first-party provider is always its own developer
    assert Price("gpt-6-luna", "openai", 1.0, 2.0, None).maker == "openai"


def test_an_unpriced_model_is_noted_not_fatal(tmp_path):
    from model_observatory.config import load_spec
    from model_observatory.cost import estimate_spec
    from model_observatory.questions import load_bank

    # a model string that cannot even loosely match any priced label
    path = _spec(tmp_path, [{"label": "mock", "provider": "mockllm", "model": "zzz-unpriced-xyz"}])
    est = estimate_spec(load_spec(path), load_bank(tmp_path / "bank.jsonc"))
    assert est.models[0].usd_per_week == 0.0
    assert est.models[0].note


def test_tier_is_read_from_a_models_own_params():
    # Doubleword async via extra_body, native batch via the flag, else standard.
    assert tier_for_params({"extra_body": {"service_tier": "flex"}}) == "async"
    assert tier_for_params({"extra_body": {"service_tier": "batch"}}) == "batch"
    assert tier_for_params({"batch": True}) == "batch"
    assert tier_for_params({"reasoning_effort": "low"}) == "standard"


def test_serving_provider_is_the_service_for_the_openai_gateway_else_the_provider():
    assert serving_provider("openai-api", "doubleword") == "doubleword"
    assert serving_provider("anthropic", None) == "anthropic"
    assert serving_provider("openai", None) == "openai"


def test_native_providers_carry_a_batch_discount():
    # 50%-off batch is wired in for the first-party frontier providers.
    assert discount_for("openai", "batch") == 0.5
    assert discount_for("anthropic", "batch") == 0.5
    assert discount_for("google", "batch") == 0.5
    assert discount_for("openai", "flex") == 0.5
    # and an unknown tier never discounts
    assert discount_for("anthropic", "async") == 1.0


def test_exact_per_model_tier_prices_are_used_not_the_multiplier():
    from model_observatory.cost import exact_tier_rates, resolve_spec_model

    # Doubleword publishes each model's real flex (1h) and batch (24h) rates.
    price, _ = resolve_spec_model("openai-api", "doubleword", "zai-org/GLM-5.3")
    assert exact_tier_rates(price, "async", 3.0) is not None  # its own flex rate
    assert exact_tier_rates(price, "batch", 3.0) is not None  # its own batch rate
    assert exact_tier_rates(price, "standard", 3.0) is None  # standard = the realtime price
    # the flex rate is the model's own exact figure from the API, not a multiplier
    assert exact_tier_rates(price, "async", 3.0) == pytest.approx((1.05, 3.3))


def test_openrouter_batch_uses_the_batch_sibling_slug():
    from model_observatory.cost import exact_tier_rates, resolve_spec_model

    price, _ = resolve_spec_model("openai-api", "openrouter", "anthropic/claude-sonnet-5")
    sibling_key = "openrouter:anthropic/claude-sonnet-5:batch"
    if sibling_key not in PRICES:
        pytest.skip("no :batch sibling for this model in the feed")
    rates = exact_tier_rates(price, "batch", 3.0)
    assert rates == PRICES[sibling_key].rates(3.0)


def test_snapshot_date_is_stripped_before_a_price_lookup():
    from model_observatory.cost import strip_snapshot_date

    assert strip_snapshot_date("gpt-5.4-mini-2026-03-17") == "gpt-5.4-mini"
    assert strip_snapshot_date("gpt-5.4-mini") == "gpt-5.4-mini"  # no suffix, unchanged
    assert strip_snapshot_date("claude-haiku-5-5") == "claude-haiku-5-5"  # not a date


def test_native_openai_dated_model_is_priced_from_the_mirror():
    from model_observatory.cost import resolve_spec_model

    # A native OpenAI entry uses OpenAI's dated snapshot id; it must still resolve
    # against the OpenRouter mirror of OpenAI's list, scoped to the openai/ namespace.
    key = "openrouter:openai/gpt-5.4-mini"
    if key not in PRICES:
        pytest.skip("openai/gpt-5.4-mini not in the current feed")
    price, priced_as = resolve_spec_model("openai", None, "gpt-5.4-mini-2026-03-17")
    assert price.label == "openai/gpt-5.4-mini"
    assert priced_as == "openai (via openrouter)"


def test_native_openai_batch_uses_the_exact_sibling_not_the_multiplier():
    from model_observatory.cost import exact_tier_rates, resolve_spec_model

    sibling_key = "openrouter:openai/gpt-5.4-mini:batch"
    if sibling_key not in PRICES:
        pytest.skip("no :batch sibling for openai/gpt-5.4-mini in the feed")
    price, _ = resolve_spec_model("openai", None, "gpt-5.4-mini-2026-03-17")
    assert exact_tier_rates(price, "batch", 3.0) == PRICES[sibling_key].rates(3.0)


def test_venice_payload_parsing_keeps_priced_models_only():
    from model_observatory.cost import _parse_venice_payload

    payload = {
        "data": [
            {
                "id": "z-ai-glm-5-3-flash",
                "model_spec": {"pricing": {"input": {"usd": 0.15}, "output": {"usd": 0.5}}},
            },
            {
                "id": "free",
                "model_spec": {"pricing": {"input": {"usd": 0.0}, "output": {"usd": 0.0}}},
            },  # no price -> skipped
            {"id": "no-pricing", "model_spec": {}},  # no pricing -> skipped
            {
                "id": "null-rate",
                "model_spec": {"pricing": {"input": {"usd": None}, "output": {"usd": 1.0}}},
            },  # unparseable -> skipped
        ]
    }
    assert _parse_venice_payload(payload) == {"z-ai-glm-5-3-flash": {"in": 0.15, "out": 0.5}}


def test_venice_is_a_priced_provider_resolved_by_service():
    from model_observatory.cost import (
        PROVIDERS,
        discount_for,
        resolve_spec_model,
        serving_provider,
    )

    assert "venice" in PROVIDERS
    venice_models = [k.split(":", 1)[1] for k in PRICES if k.startswith("venice:")]
    assert venice_models  # the data carries Venice prices
    # A Venice-served model (openai-api gateway, service "venice") scopes to venice,
    # with exact in/out rates and no discounted tier.
    price, priced_as = resolve_spec_model("openai-api", "venice", venice_models[0])
    assert priced_as == "venice" and price.provider == "venice"
    assert not price.is_split_assumed
    assert discount_for(serving_provider("openai-api", "venice"), "async") == 1.0


def test_a_plain_model_id_never_resolves_to_its_batch_sibling():
    # Regression: Google's base slug carries a '-preview' suffix, so a bare
    # 'gemini-3-flash' needs a substring match. That match must land on the base
    # model, not the cheaper ':batch' variant — otherwise a batch run would be
    # discounted twice (half-price slug, then the batch multiplier on top).
    from model_observatory.cost import exact_tier_rates, resolve_spec_model

    key = "openrouter:google/gemini-3-flash-preview:batch"
    if key not in PRICES:
        pytest.skip("no gemini-3-flash-preview:batch in the feed")
    price, priced_as = resolve_spec_model("google", None, "gemini-3-flash")
    assert not price.label.endswith(":batch")
    assert priced_as == "google (via openrouter)"
    assert exact_tier_rates(price, "batch", 3.0) == PRICES[key].rates(3.0)


def _mistral_page(entries):
    """A minimal stand-in for docs.mistral.ai/models' escaped RSC payload."""
    import json as _json

    chunks = []
    for entry in entries:
        text = _json.dumps(entry, separators=(",", ":"))
        chunks.append("self.__next_f.push([1," + _json.dumps(text) + "])")
    return "<html><script>" + "</script><script>".join(chunks) + "</script></html>"


def test_mistral_pricing_parser_reads_ids_aliases_and_units():
    from model_observatory.cost import parse_mistral_pricing

    html = _mistral_page(
        [
            {
                "id": 1,
                "slug": "mistral-large-4-0",
                "modelIds": ["mistral-large-4", "mistral-large-4-0"],
                "pricing": [
                    {"direction": "input", "priceUsd": 0.7, "unit": "/M Tokens"},
                    {"direction": "inputCached", "priceUsd": 0.07, "unit": "/M Tokens"},
                    {"direction": "output", "priceUsd": 2.1, "unit": "/M Tokens"},
                ],
            },
            {
                "id": 2,
                "slug": "codestral-2508",
                "modelIds": ["codestral-2508", "codestral-latest"],
                "pricing": [
                    {"direction": "input", "priceUsd": 0.3, "unit": "/M Tokens"},
                    {"direction": "output", "priceUsd": 0.9, "unit": "/M Tokens"},
                ],
            },
            {
                # Non-token units must be dropped: they cannot be costed per token.
                "id": 3,
                "slug": "mistral-ocr-4-1",
                "modelIds": ["mistral-ocr-4-1"],
                "pricing": [{"direction": "input", "priceUsd": 4.0, "unit": "/1000 Pages"}],
            },
            {
                "id": 4,
                "slug": "voxtral-mini-tts-3-0",
                "modelIds": ["voxtral-mini-tts-3-0"],
                "pricing": [{"direction": "input", "priceUsd": 13.0, "unit": "/M Chars"}],
            },
            {
                # An input-only embedding model is not a chat model price.
                "id": 5,
                "slug": "mistral-embed-23-12",
                "modelIds": ["mistral-embed"],
                "pricing": [{"direction": "input", "priceUsd": 0.1, "unit": "/M Tokens"}],
            },
        ]
    )
    assert parse_mistral_pricing(html) == {
        "mistral-large-4": {"in": 0.7, "out": 2.1},
        "mistral-large-4-0": {"in": 0.7, "out": 2.1},
        "codestral-2508": {"in": 0.3, "out": 0.9},
        "codestral-latest": {"in": 0.3, "out": 0.9},
    }


def test_mistral_is_a_priced_provider_resolved_by_service():
    from model_observatory.cost import PROVIDERS, resolve_spec_model, serving_provider

    assert "mistral" in PROVIDERS
    mistral_models = [k.split(":", 1)[1] for k in PRICES if k.startswith("mistral:")]
    assert mistral_models  # the data carries Mistral's own published prices
    price, priced_as = resolve_spec_model("mistral", "mistral", "mistral-large-4-0")
    assert priced_as == "mistral" and price.provider == "mistral"
    assert price.maker == "mistral"
    assert not price.is_split_assumed
    # Mistral Batch is 50% of list; a spec with no batch flag is standard.
    assert discount_for(serving_provider("mistral", "mistral"), "batch") == 0.5
    assert tier_for_params({}) == "standard"


def test_mistral_prices_are_mistrals_own_not_openrouters():
    # The service scope must resolve from Mistral's list, and report it as the
    # source even where a gateway happens to carry the same model.
    from model_observatory.cost import resolve_spec_model

    price, priced_as = resolve_spec_model("mistral", "mistral", "mistral-large-2512")
    assert priced_as == "mistral" and price.provider == "mistral"
    assert price.rates(3.0) == pytest.approx((0.5, 1.5))


def test_mistral_gateway_model_still_uses_mistral_price_list():
    # Z.ai models are hosted by Mistral too; they are priced in Mistral's list.
    from model_observatory.cost import resolve_spec_model

    price, priced_as = resolve_spec_model("mistral", "mistral", "zai-glm-5-3")
    assert priced_as == "mistral" and price.provider == "mistral"
    assert price.rates(3.0) == pytest.approx((1.4, 4.4))


def test_served_aliases_are_priced_from_the_billing_model():
    from model_observatory.cost import _map_served_to_published

    published = {"mistral-large-4-0": {"in": 0.7, "out": 2.1}}
    served = {
        "mistral-large-latest": ["mistral-large-4-0", "mistral-large-latest"],
        "mistral-medium-3.5": ["mistral-large-4-0", "mistral-medium-3.5"],
        "unpriced-model": ["unpriced-model"],
    }
    prices = _map_served_to_published(served, published)
    assert prices["mistral-large-latest"] == {"in": 0.7, "out": 2.1}
    assert prices["mistral-medium-3.5"] == {"in": 0.7, "out": 2.1}
    assert "unpriced-model" not in prices


def test_refresh_alone_does_not_require_samples(monkeypatch, tmp_path):
    # Regression: `cost --refresh` wrote the file, then fell through to the
    # estimate path and failed with "--samples is required".
    import json

    from model_observatory import cli
    from model_observatory import cost as cost_module

    monkeypatch.setattr(cost_module, "PRICES_PATH", tmp_path / "prices.json")
    (tmp_path / "prices.json").write_text(
        json.dumps(
            {
                "as_at": "2026-01-01",
                "providers": {
                    "openrouter": {"kind": "split", "models": {}},
                    "mistral": {"kind": "split", "models": {"m": {"in": 1.0, "out": 2.0}}},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "fetch_mistral_prices", lambda: {"m": {"in": 1.0, "out": 2.0}})
    monkeypatch.setattr(cli, "refresh_prices", lambda **_: 0)
    # The real reload would repoint the module's tables at the temporary file and
    # leak into later tests; the write path is what this test covers.
    monkeypatch.setattr(cli, "reload_prices", lambda: None)
    monkeypatch.delenv(cost_module.VENICE_API_KEY_ENV, raising=False)
    assert cli.main(["cost", "--refresh"]) == 0


def test_excluded_provider_is_shown_but_outside_the_spec_totals(tmp_path):
    from model_observatory.config import load_spec
    from model_observatory.cost import estimate_spec
    from model_observatory.questions import load_bank

    path = _spec(
        tmp_path,
        [
            {
                "label": "paid",
                "provider": "openai-api",
                "service": "doubleword",
                "model": "zai-org/GLM-5.3-Flash",
            },
            {
                "label": "credits",
                "provider": "mistral",
                "service": "mistral",
                "model": "mistral-large-4-0",
            },
        ],
    )
    spec = load_spec(path)
    bank = load_bank(tmp_path / "bank.jsonc")

    plain = estimate_spec(spec, bank)
    excluded = estimate_spec(spec, bank, exclude_providers=("mistral",))

    # Nothing about the per-model figures changes; only the totals do.
    assert {m.label: m.usd_per_week for m in plain.models} == {
        m.label: m.usd_per_week for m in excluded.models
    }
    credit_cost = next(m.usd_per_week for m in excluded.models if m.label == "credits")
    assert credit_cost > 0
    assert excluded.usd_per_week == pytest.approx(plain.usd_per_week - credit_cost)
    assert excluded.excluded_usd_per_week == pytest.approx(credit_cost)
    assert excluded.all_usd_per_week == pytest.approx(plain.usd_per_week)
    assert {m.label for m in excluded.billable_models} == {"paid"}
    assert {m.label for m in excluded.excluded_models} == {"credits"}
    # The developer breakdown follows the billable set.
    assert all(name != "mistral" for name, *_ in excluded.by_developer())
    assert any(name == "mistral" for name, *_ in plain.by_developer())


def test_gateway_service_is_the_excludable_provider(tmp_path):
    # An openai-api entry on the doubleword gateway bills Doubleword, so that is
    # the name --exclude-provider must accept.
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
            }
        ],
    )
    est = estimate_spec(
        load_spec(path), load_bank(tmp_path / "bank.jsonc"), exclude_providers=("doubleword",)
    )
    assert est.usd_per_week == 0
    assert est.excluded_models and est.excluded_models[0].provider == "doubleword"


def test_generic_estimate_excludes_a_provider():
    plain = estimate(questions=1, conditions=1, samples=1, models=["doubleword:GLM 5.3 Flash"])
    excluded = estimate(
        questions=1,
        conditions=1,
        samples=1,
        models=["doubleword:GLM 5.3 Flash"],
        exclude_providers=("doubleword",),
    )
    assert excluded.usd_per_week == 0
    assert excluded.excluded_usd_per_week == pytest.approx(plain.usd_per_week)
    assert excluded.all_usd_per_week == pytest.approx(plain.usd_per_week)


_META_PRICING_MD = """# Pricing and rate limits

## Model pricing

### Muse Wonder

Model: `muse-wonder-1.0`.

| Usage        | Contributor mode (per 1M tokens) | Standard mode (per 1M tokens) |
| :----------- | :------------------------------- | :---------------------------- |
| Cached input | Not available                    | $0.20                         |
| Input        | Not available                    | $4.00                         |
| Output       | Not available                    | $20.00                        |

### Muse Spark

Models: `muse-spark-1.3` and `muse-spark-1.2` in Standard mode;
`muse-spark-1.3-contributor` in Contributor mode.

| Usage        | Contributor mode (per 1M tokens) | Standard mode (per 1M tokens) |
| :----------- | :------------------------------- | :---------------------------- |
| Cached input | $0.002                           | $0.15                         |
| Input        | $0.10                            | $1.25                         |
| Output       | $0.20                            | $4.25                         |

### Muse Ember

Model: `muse-ember-1.0`, in Standard mode only.

| Usage        | Up to 200K input tokens (per 1M tokens) | Over 200K input tokens (per 1M tokens) |
| :----------- | :-------------------------------------- | :------------------------------------- |
| Cached input | $0.004                                  | $0.012                                 |
| Input        | $0.10                                   | $0.30                                  |
| Output       | $0.50                                   | $1.50                                  |

### Muse Image

| Usage           | Price           |
| :-------------- | :-------------- |
| Generated image | $0.01 per image |
"""


def test_meta_pricing_parser_reads_modes_and_short_context_rate():
    from model_observatory.cost import parse_meta_pricing

    assert parse_meta_pricing(_META_PRICING_MD) == {
        "muse-wonder-1.0": {"in": 4.0, "out": 20.0},
        # Standard ids take the Standard column, the -contributor id its own.
        "muse-spark-1.3": {"in": 1.25, "out": 4.25},
        "muse-spark-1.2": {"in": 1.25, "out": 4.25},
        "muse-spark-1.3-contributor": {"in": 0.1, "out": 0.2},
        # Muse Ember's columns are length tiers: the first is the normal rate.
        "muse-ember-1.0": {"in": 0.1, "out": 0.5},
        # Muse Image is per-image and must not become a token rate.
    }


def test_meta_is_a_priced_provider_resolved_by_service():
    from model_observatory.cost import PROVIDERS, resolve_spec_model

    assert "meta" in PROVIDERS
    assert any(key.startswith("meta:") for key in PRICES)
    price, priced_as = resolve_spec_model("meta", None, "muse-ember")
    assert priced_as == "meta" and price.provider == "meta"
    assert price.maker == "meta"
    assert price.rates(3.0) == pytest.approx((0.1, 0.5))


def test_meta_refresh_writes_a_provider_block(monkeypatch, tmp_path):
    import io
    import json

    from model_observatory import cost as cost_module

    target = tmp_path / "prices.json"
    target.write_text(
        json.dumps(
            {
                "as_at": "2026-01-01",
                "providers": {"openrouter": {"kind": "split", "models": {}}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cost_module, "PRICES_PATH", target)

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    # The only fetch inside refresh_prices() is OpenRouter's.
    monkeypatch.setattr(
        cost_module.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(b'{"data": []}'),
    )
    cost_module.refresh_prices(meta={"muse-ember-1.0": {"in": 0.1, "out": 0.5}})

    meta = json.loads(target.read_text(encoding="utf-8"))["providers"]["meta"]
    assert meta["source"] == cost_module.META_PRICING_URL
    assert meta["tiers"] == {"standard": 1.0}
    assert meta["models"] == {"muse-ember-1.0": {"in": 0.1, "out": 0.5}}
