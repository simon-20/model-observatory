"""Approximate cost of a weekly collection run.

Prices live in `data/prices.json`: Doubleword, Venice, Mistral and Meta for open
models, OpenRouter for frontier ones. Doubleword publishes one figure per model
(input rate + output rate), so those are split at an assumed ratio; OpenRouter,
Venice, Mistral and Meta publish both rates, so those are exact.

First-party providers (OpenAI, Anthropic, Google) have no pricing API, so a
native `openai/...` entry is priced from the OpenRouter mirror of that vendor's
published list — which also carries exact `:batch` sibling rates. OpenAI's own
model ids are dated snapshots (`gpt-5.4-mini-2026-03-17`) while the price list is
keyed by the undated alias, so the snapshot date is stripped before matching.

Mistral also has no pricing endpoint for a standard key. Its own prices are
extracted from the catalogue embedded in its public models page, and — when a
Mistral key is set — every id and alias the API serves is resolved to its billing
model's published rate. A `mistral` entry is therefore priced from Mistral's list,
never from a gateway's, and takes Mistral's 50%-off Batch tier.

Meta publishes no pricing endpoint either; its per-token rates are parsed from
its public markdown pricing page. Standard and Contributor columns are kept
distinct, and Muse Ember's long-context column is ignored in favour of its
short-context rate. Meta offers no batch tier.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_observatory.config import OPENAI_COMPATIBLE_PROVIDER

PRICES_PATH = Path(__file__).parent / "data" / "prices.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
VENICE_MODELS_URL = "https://api.venice.ai/api/v1/models?type=text"
#: Mistral publishes no pricing endpoint for a standard API key. Its public
#: models page embeds the full catalogue (ids, aliases and per-direction USD
#: prices) as structured data; this is the programmatic source we can use.
MISTRAL_PRICING_URL = "https://docs.mistral.ai/models"
#: The served-model list, used to map every id and alias Mistral actually answers
#: to the published price of its billing model. Present only when a key is set.
MISTRAL_MODELS_URL = "https://api.mistral.ai/v1/models"
#: Meta publishes no pricing endpoint on the Model API. It does publish a plain
#: markdown pricing page, which is stable enough to parse and needs no key.
META_PRICING_URL = "https://dev.meta.ai/docs/pricing-rate-limits.md"
#: Venice needs an authenticated key; it is read from here and sent only in the
#: request header, never logged, returned or written to the price file.
VENICE_API_KEY_ENV = "VENICE_MODEL_OBSERVATORY_API_KEY"
MISTRAL_API_KEY_ENV = "MISTRAL_MODEL_OBSERVATORY_API_KEY"

#: Fallback when a provider declares no tiers of its own.
DISCOUNTS = {"standard": 1.0}

#: Average conditions per question. Most questions define fewer than the five
#: that exist; the current bank averages 3.1.
DEFAULT_CONDITIONS = 3
DEFAULT_INPUT_TOKENS = 250
DEFAULT_OUTPUT_TOKENS = 700
#: Assumed output:input price ratio, used only to split a published total.
DEFAULT_PRICE_RATIO = 3.0
DEFAULT_USD_PER_GBP = 1.27

WEEKS_PER_MONTH = 52 / 12


class CostError(ValueError):
    """Raised when a cost estimate cannot be produced."""


def normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


#: A trailing dated-snapshot suffix, e.g. the `-2026-03-17` on `gpt-5.4-mini-2026-03-17`.
_SNAPSHOT_DATE = re.compile(r"-20\d{2}-\d{2}-\d{2}$")


def strip_snapshot_date(name: str) -> str:
    """Drop a trailing `-YYYY-MM-DD` snapshot suffix (OpenAI's dated model ids).

    OpenAI's API lists dated snapshots (`gpt-5.4-mini-2026-03-17`) for provenance,
    but price lists key on the undated alias (`gpt-5.4-mini`), so the date is
    removed before a price lookup. The dated id is still what the spec records.
    """
    return _SNAPSHOT_DATE.sub("", name)


#: Vendor slug prefixes in the price mirror (OpenRouter) -> the developer that
#: actually makes the model. Only consulted for names no developer is known for
#: otherwise (a model reached through a gateway such as Venice or OpenRouter).
_VENDOR_PREFIXES: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "google",
    "deepseek-ai": "deepseek",
    "deepseek": "deepseek",
    "z-ai": "zai",
    "zai-org": "zai",
    "moonshotai": "moonshot",
    "qwen": "qwen",
    "xiaomi": "xiaomi",
    "minimax": "minimax",
    "meta-llama": "meta",
    "meta": "meta",
    "meta-models": "meta",
    "mistralai": "mistral",
    "nvidia": "nvidia",
    "tencent": "tencent",
    "thinkingmachines": "thinkingmachines",
    "x-ai": "xai",
    "microsoft": "microsoft",
    "amazon": "amazon",
    "cohere": "cohere",
    "gemini": "google",
    "claude": "anthropic",
    "gpt": "openai",
    "glm": "zai",
    "kimi": "moonshot",
    "mimo": "xiaomi",
    "llama": "meta",
}

#: Gateway vendors a label may be counted under without naming its developer.
_GATEWAYS = frozenset({"openrouter", "venice", "doubleword"})


def _developer(provider: str, label: str, developer: str | None = None) -> str:
    """The developer a model is attributed to, for a per-developer breakdown.

    A first-party provider is its own developer; a gateway (OpenRouter, Venice,
    Doubleword) hosts other vendors' models, so those fall back to the vendor slug
    in the model label (`deepseek-ai/...`, `z-ai/...`), or `unknown` upstream of a
    gateway. `developer` overrides everything, for a spec entry's known vendor.
    """
    if developer:
        return developer
    if provider not in _GATEWAYS:
        return provider
    prefix = label.split("/", 1)[0].lower()
    if prefix != label.lower():
        return _VENDOR_PREFIXES.get(prefix, "unknown")
    # Venice labels carry no vendor path, only the model name (`gemini-3-5-flash`,
    # `z-ai-glm-5-3`); read the family from the start of the name.
    for vendor, maker in _VENDOR_PREFIXES.items():
        if prefix.startswith(vendor):
            return maker
    return "unknown"


@dataclass(frozen=True, slots=True)
class Price:
    label: str
    provider: str
    price_in: float | None
    price_out: float | None
    total: float | None
    #: The model's developer (anthropic, openai, ...), which differs from
    #: `provider` whenever the price list is a gateway that hosts other vendors.
    developer: str | None = None

    @property
    def maker(self) -> str:
        """The developer to report this price under."""
        return _developer(self.provider, self.label, self.developer)

    def rates(self, ratio: float) -> tuple[float, float]:
        if self.price_in is not None and self.price_out is not None:
            return self.price_in, self.price_out
        assert self.total is not None
        return split_total(self.total, ratio)

    @property
    def is_split_assumed(self) -> bool:
        return self.price_in is None


def _load() -> tuple[
    dict[str, Any],
    dict[str, Price],
    dict[str, list[str]],
    dict[str, dict[str, tuple[float, float]]],
]:
    raw = json.loads(PRICES_PATH.read_text(encoding="utf-8"))
    table: dict[str, Price] = {}
    index: dict[str, list[str]] = {}
    # exact per-model tier rates, where a provider publishes them (Doubleword):
    # {"provider:label": {"async": (in, out), "batch": (in, out)}}
    tier_prices: dict[str, dict[str, tuple[float, float]]] = {}
    for provider, block in raw["providers"].items():
        for label, value in block["models"].items():
            if block["kind"] == "total":
                price = Price(label, provider, None, None, float(value))
            else:
                price = Price(label, provider, float(value["in"]), float(value["out"]), None)
            key = f"{provider}:{label}"
            table[key] = price
            if isinstance(value, dict):
                for tier_name, tier_val in (value.get("tiers") or {}).items():
                    tier_prices.setdefault(key, {})[tier_name] = (
                        float(tier_val["in"]),
                        float(tier_val["out"]),
                    )
            # Tier-variant siblings (…:batch) stay in the table for exact_tier_rates
            # to find by key, but are kept out of the name index and search() so a
            # plain model id never resolves to its own discounted variant (which, at
            # a discount tier, would then be halved again). A base slug has no colon.
            if ":" not in label:
                for alias in {normalise(label), normalise(label.rsplit("/", 1)[-1])}:
                    index.setdefault(alias, []).append(key)
    return raw, table, index, tier_prices


_RAW, PRICES, _INDEX, TIER_PRICES = _load()
PRICES_AS_AT: str = _RAW["as_at"]
PROVIDERS: tuple[str, ...] = tuple(_RAW["providers"])

#: Per-provider discount tiers. Doubleword exposes these as a `service_tier` body
#: parameter; OpenRouter has no equivalent, so a tier must never discount it.
PROVIDER_TIERS: dict[str, dict[str, float]] = {
    name: {k: float(v) for k, v in (block.get("tiers") or DISCOUNTS).items()}
    for name, block in _RAW["providers"].items()}


# Native first-party providers expose batch pricing as a standard 50%-off tier (and
# OpenAI an interactive "flex" tier at the same discount). These are stable billing
# conventions, not fluctuating price data, so they live here rather than in
# prices.json. The tier is selected per model by what the spec sets — the `batch`
# flag for OpenAI/Anthropic/Google, service_tier in extra_body for Doubleword — so
# the discount is applied per model (see tier_for_params / serving_provider).
_NATIVE_PROVIDER_TIERS: dict[str, dict[str, float]] = {
    "openai": {"standard": 1.0, "flex": 0.5, "batch": 0.5},
    "anthropic": {"standard": 1.0, "batch": 0.5},
    "google": {"standard": 1.0, "batch": 0.5},
    # Mistral's Batch API is half list price; regional endpoints (+10%) are not
    # modelled here because the spec does not select them.
    "mistral": {"standard": 1.0, "batch": 0.5},
    # Meta's Model API lists no batch or async mode: one standard rate.
    "meta": {"standard": 1.0},
}
for _provider, _native_tiers in _NATIVE_PROVIDER_TIERS.items():
    PROVIDER_TIERS.setdefault(_provider, {}).update(_native_tiers)

#: The price list that mirrors the first-party vendors' published catalogues. They
#: expose no pricing API, so a native openai/anthropic/google model is priced from
#: here (slug `<provider>/<model>`), including its exact `:batch` sibling rate.
_PRICE_MIRROR = "openrouter"

TIERS: tuple[str, ...] = tuple(
    sorted({tier for tiers in PROVIDER_TIERS.values() for tier in tiers})
)


def reload_prices() -> None:
    """Re-read `prices.json` into the module tables after a refresh.

    The tables are built at import time, so a process that rewrites the file must
    reload them or the next lookup would use the old prices.
    """
    global _RAW, PRICES, _INDEX, TIER_PRICES, PRICES_AS_AT, PROVIDERS, PROVIDER_TIERS, TIERS
    _RAW, PRICES, _INDEX, TIER_PRICES = _load()
    PRICES_AS_AT = _RAW["as_at"]
    PROVIDERS = tuple(_RAW["providers"])
    PROVIDER_TIERS = {
        name: {k: float(v) for k, v in (block.get("tiers") or DISCOUNTS).items()}
        for name, block in _RAW["providers"].items()
    }
    for provider, native in _NATIVE_PROVIDER_TIERS.items():
        PROVIDER_TIERS.setdefault(provider, {}).update(native)
    TIERS = tuple(sorted({tier for tiers in PROVIDER_TIERS.values() for tier in tiers}))

#: extra_body `service_tier` values -> our tier names. "flex" is Doubleword's async tier.
_SERVICE_TIER_TO_TIER: dict[str, str] = {"flex": "async", "batch": "batch"}


def discount_for(provider: str, tier: str) -> float:
    """The multiplier for `tier` at `provider`; 1.0 where the tier is not offered."""
    return PROVIDER_TIERS.get(provider, DISCOUNTS).get(tier, 1.0)


def tier_for_params(params: Mapping[str, Any]) -> str:
    """The pricing tier a model's own params select: async/batch, else standard.

    Mirrors what the harness actually sends — Doubleword async/batch via
    extra_body {"service_tier": ...}, native OpenAI/Anthropic/Google batch via the
    `batch` flag — so a spec is costed at the tier it will really run at.
    """
    extra = params.get("extra_body")
    if isinstance(extra, Mapping):
        service_tier = extra.get("service_tier")
        if isinstance(service_tier, str) and service_tier in _SERVICE_TIER_TO_TIER:
            return _SERVICE_TIER_TO_TIER[service_tier]
    if params.get("batch"):
        return "batch"
    return "standard"


def serving_provider(provider: str, service: str | None) -> str:
    """Whose tier discounts apply: the service for the generic openai-api gateway
    (e.g. doubleword), otherwise the provider itself (openai, anthropic, ...)."""
    if provider == OPENAI_COMPATIBLE_PROVIDER and service:
        return service
    return provider


def exact_tier_rates(price: Price, tier: str, ratio: float) -> tuple[float, float] | None:
    """The model's own input/output rates at `tier` when the data carries them.

    Doubleword publishes per-model tier prices; for an OpenRouter-priced model a
    ':batch' sibling slug carries the exact batch rate. Returns None when there is no
    exact figure, so the caller falls back to the provider's tier multiplier. This is
    what makes the estimate use each model's real flex/batch price rather than an
    average, given the wide per-model spread.
    """
    if tier == "standard":
        return None
    exact = TIER_PRICES.get(f"{price.provider}:{price.label}", {}).get(tier)
    if exact is not None:
        return exact
    if price.provider == "openrouter" and tier == "batch":
        sibling = PRICES.get(f"openrouter:{price.label}:batch")
        if sibling is not None:
            return sibling.rates(ratio)
    return None


def split_total(total: float, ratio: float = DEFAULT_PRICE_RATIO) -> tuple[float, float]:
    """Split a published `input + output` total into the two rates."""
    if total < 0:
        raise CostError("price total must be >= 0")
    if ratio <= 0:
        raise CostError("price ratio must be > 0")
    price_in = total / (1 + ratio)
    return price_in, price_in * ratio


def effective_total(price: Price) -> float:
    """Input rate plus output rate, for comparing entries priced either way."""
    if price.total is not None:
        return price.total
    assert price.price_in is not None and price.price_out is not None
    return price.price_in + price.price_out


def search(name: str, provider: str | None = None) -> list[str]:
    """Every price key whose label contains `name`, ignoring case and punctuation."""
    needle = normalise(name)
    return sorted(
        key
        for key, price in PRICES.items()
        if needle in normalise(price.label)
        and ":" not in price.label  # skip tier-variant siblings (…:batch); see _load
        and (provider is None or price.provider == provider)
    )


def lookup(name: str, provider: str | None = None) -> Price:
    """Resolve a model name: exact key, then exact label, then substring.

    A leading `provider:` scopes the search, so `doubleword:kimi k3` resolves even
    though Doubleword's own label carries no vendor prefix.
    """
    if name in PRICES and (provider is None or PRICES[name].provider == provider):
        return PRICES[name]

    head, sep, rest = name.partition(":")
    if sep and head in PROVIDERS and rest.strip():
        if provider is not None and provider != head:
            raise CostError(f"{name!r} names provider {head!r} but --provider says {provider!r}")
        provider, name = head, rest.strip()

    def restrict(keys: list[str]) -> list[str]:
        keys = list(dict.fromkeys(keys))
        return [k for k in keys if provider is None or PRICES[k].provider == provider]

    def aliases(n: str) -> list[str]:
        return _INDEX.get(normalise(n), []) + _INDEX.get(normalise(n.rsplit("/", 1)[-1]), [])

    # Try the name as given, then without any dated-snapshot suffix (OpenAI ids).
    stripped = strip_snapshot_date(name)
    exact = restrict(aliases(name) + (aliases(stripped) if stripped != name else []))
    candidates = exact or restrict(search(name, provider))

    if not candidates:
        raise CostError(f"no model matches {name!r}; use --list-models to see what is priced")
    # A name that ends a label is that model's own name, not a prefix of a longer
    # variant: `glm-5-3` must not resolve to `zai-glm-5-3-flash`.
    suffix = [
        key
        for key in candidates
        if normalise(PRICES[key].label).endswith(normalise(name))
    ]
    if suffix:
        candidates = suffix
    # The estimate is rough, so any remaining ambiguity takes the cheapest match
    # rather than stopping to ask. The resolved label is printed, so it is visible.
    return PRICES[min(candidates, key=lambda k: (effective_total(PRICES[k]), k))]


@dataclass(frozen=True, slots=True)
class ModelCost:
    label: str
    provider: str
    price_in: float
    price_out: float
    usd_per_week: float
    split_assumed: bool
    discount: float = 1.0


@dataclass(frozen=True, slots=True)
class CostEstimate:
    cells: int
    questions: int | None
    conditions: int
    samples: int
    calls_per_model: int
    calls: int
    input_tokens: int
    output_tokens: int
    usd_per_week: float
    tier: str
    per_model: tuple[ModelCost, ...]
    excluded: frozenset[str] = frozenset()

    @property
    def models(self) -> int:
        return len(self.per_model)

    @property
    def billable_models(self) -> tuple[ModelCost, ...]:
        return tuple(m for m in self.per_model if m.provider not in self.excluded)

    @property
    def excluded_models(self) -> tuple[ModelCost, ...]:
        return tuple(m for m in self.per_model if m.provider in self.excluded)

    @property
    def excluded_usd_per_week(self) -> float:
        return sum(m.usd_per_week for m in self.excluded_models)

    @property
    def all_usd_per_week(self) -> float:
        return self.usd_per_week + self.excluded_usd_per_week

    @property
    def usd_per_month(self) -> float:
        return self.usd_per_week * WEEKS_PER_MONTH

    @property
    def usd_per_year(self) -> float:
        return self.usd_per_week * 52

    @property
    def usd_per_call(self) -> float:
        return self.usd_per_week / self.calls if self.calls else 0.0

    @property
    def any_split_assumed(self) -> bool:
        return any(m.split_assumed for m in self.per_model)

    def gbp_per_month(self, usd_per_gbp: float = DEFAULT_USD_PER_GBP) -> float:
        return self.usd_per_month / usd_per_gbp


def calls_per_model(*, cells: int, samples: int, meta: int = 1) -> int:
    return cells * samples + meta


def estimate(
    *,
    samples: int,
    questions: int | None = None,
    cells: int | None = None,
    models: list[str] | None = None,
    model_count: int | None = None,
    total_price: float | None = None,
    provider: str | None = None,
    conditions: int = DEFAULT_CONDITIONS,
    input_tokens: int = DEFAULT_INPUT_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    price_ratio: float = DEFAULT_PRICE_RATIO,
    tier: str = "standard",
    meta: int = 1,
    exclude_providers: tuple[str, ...] = (),
) -> CostEstimate:
    """Cost of one weekly run.

    Either name the models, or give `model_count` with a `total_price` applied to
    each. The tier discount is skipped for models already priced as `:batch`.

    `exclude_providers` names price-list providers (a model resolved to that
    provider) whose cost is shown but kept out of the totals.
    """
    excluded = frozenset(exclude_providers)
    if cells is None:
        if questions is None:
            raise CostError("give either cells (from a bank) or questions")
        if questions < 1 or conditions < 1:
            raise CostError("questions and conditions must be >= 1")
        cells = questions * conditions
    if cells < 1:
        raise CostError("cells must be >= 1")
    if samples < 1:
        raise CostError("samples must be >= 1")
    if tier not in TIERS:
        raise CostError(f"unknown tier {tier!r} (known: {', '.join(TIERS)})")

    entries: list[Price] = []
    if models:
        entries = [lookup(name, provider) for name in models]
    elif model_count is not None:
        if model_count < 1:
            raise CostError("model_count must be >= 1")
        if total_price is None:
            raise CostError("give --price-total when using --models")
        entries = [
            Price(f"model {i + 1}", "assumed", None, None, total_price) for i in range(model_count)
        ]
    else:
        raise CostError("name at least one model, or give --models with --price-total")

    per = calls_per_model(cells=cells, samples=samples, meta=meta)
    in_tokens = per * input_tokens
    out_tokens = per * output_tokens

    per_model: list[ModelCost] = []
    for entry in entries:
        price_in, price_out = entry.rates(price_ratio)
        discount = discount_for(entry.provider, tier)
        usd = ((in_tokens / 1e6) * price_in + (out_tokens / 1e6) * price_out) * discount
        per_model.append(
            ModelCost(
                label=entry.label,
                provider=entry.provider,
                price_in=price_in,
                price_out=price_out,
                usd_per_week=usd,
                split_assumed=entry.is_split_assumed,
                discount=discount,
            )
        )

    billable = [m for m in per_model if m.provider not in excluded]
    return CostEstimate(
        cells=cells,
        questions=questions,
        conditions=conditions,
        samples=samples,
        calls_per_model=per,
        calls=per * len(per_model),
        input_tokens=in_tokens * len(per_model),
        output_tokens=out_tokens * len(per_model),
        usd_per_week=sum(m.usd_per_week for m in billable),
        tier=tier,
        per_model=tuple(per_model),
        excluded=excluded,
    )


def format_estimate(est: CostEstimate, *, usd_per_gbp: float = DEFAULT_USD_PER_GBP) -> str:
    calls = est.cells * est.samples
    shape = (
        f"{est.questions} question(s) x {est.conditions} condition(s)"
        if est.questions is not None
        else f"{est.cells} cell(s) from the selection"
    )
    lines = [
        f"{shape} x {est.samples} sample(s) = {calls:,} call(s) per model",
        f"plus {est.calls_per_model - calls} meta prompt(s) = {est.calls_per_model:,} per model",
        f"x {est.models} model(s) = {est.calls:,} call(s) per week",
        f"tokens/week: {est.input_tokens:,} in, {est.output_tokens:,} out",
        "",
    ]
    width = max(len(m.label) for m in est.per_model)
    for m in sorted(est.per_model, key=lambda x: -x.usd_per_week):
        flag = "*" if m.split_assumed else " "
        applied = "" if m.discount == 1.0 else f"  -{(1 - m.discount) * 100:.0f}%"
        marker = "  [excluded]" if m.provider in est.excluded else ""
        lines.append(
            f"  {m.label:<{width}} {flag} {m.provider:<11}"
            f" ${m.price_in:>7.2f}/${m.price_out:>7.2f}   ${m.usd_per_week:>9,.2f}/week"
            f"{applied}{marker}"
        )
    lines += [
        "",
        f"tier           {est.tier}" + ("" if est.tier == "standard" else _tier_note(est)),
        f"per call       ${est.usd_per_call:.4f}",
        f"per week       ${est.usd_per_week:,.2f}",
        f"per month      ${est.usd_per_month:,.2f}  (about £{est.gbp_per_month(usd_per_gbp):,.0f})",
        f"per year       ${est.usd_per_year:,.2f}",
        "",
        f"Prices as at {PRICES_AS_AT}. Refresh with --refresh.",
    ]
    if est.excluded_models:
        paid = ", ".join(sorted(est.excluded))
        lines += [
            "",
            f"excluded from the totals above ({paid}):",
            f"  per week       ${est.excluded_usd_per_week:,.2f}",
            f"  all providers  ${est.all_usd_per_week:,.2f}/week",
        ]
    if est.any_split_assumed:
        lines.append(
            "* published as one input+output total, split at "
            f"{DEFAULT_PRICE_RATIO:.0f}:1 output:input. Confirm before budgeting."
        )
    return "\n".join(lines)


def _tier_note(est: CostEstimate) -> str:
    applied = {m.provider for m in est.per_model if m.discount != 1.0}
    ignored = {m.provider for m in est.per_model if m.discount == 1.0}
    parts = []
    if applied:
        parts.append("applied to " + ", ".join(sorted(applied)))
    if ignored:
        parts.append("not offered by " + ", ".join(sorted(ignored)))
    return "  (" + "; ".join(parts) + ")" if parts else ""


def format_price_table(provider: str | None = None, contains: str | None = None) -> str:
    wanted = [
        p
        for p in PRICES.values()
        if (provider is None or p.provider == provider)
        and (contains is None or normalise(contains) in normalise(p.label))
    ]
    if not wanted:
        return "no models matched"
    rows = [f"Prices as at {PRICES_AS_AT}, USD per million tokens", ""]
    width = max(len(p.label) for p in wanted)
    for p in sorted(wanted, key=lambda x: (x.provider, x.label)):
        if p.total is not None:
            rows.append(f"  {p.provider:<11} {p.label:<{width}}  ${p.total:>8.2f}  (total *)")
        else:
            rows.append(
                f"  {p.provider:<11} {p.label:<{width}}  "
                f"${p.price_in:>8.2f} in  ${p.price_out:>8.2f} out"
            )
    rows += ["", "* a published input+output total, split at the assumed ratio when costed"]
    return "\n".join(rows)


def _parse_venice_payload(payload: Any) -> dict[str, dict[str, float]]:
    """Venice model list -> {id: {"in": usd_per_1M, "out": usd_per_1M}}.

    Prices sit at `model_spec.pricing.{input,output}.usd`, already in USD per
    million tokens. Models with no positive price are skipped, as for OpenRouter.
    """
    models: dict[str, dict[str, float]] = {}
    for model in payload.get("data", []):
        try:
            pricing = model["model_spec"]["pricing"]
            price_in = float(pricing["input"]["usd"])
            price_out = float(pricing["output"]["usd"])
        except (TypeError, ValueError, KeyError):
            continue
        if price_in <= 0 and price_out <= 0:
            continue
        models[model["id"]] = {"in": round(price_in, 4), "out": round(price_out, 4)}
    return models


def fetch_venice_prices() -> dict[str, dict[str, float]]:
    """Pull Venice's per-model input/output prices (USD per million tokens).

    The key is read from `VENICE_API_KEY_ENV` and sent only in the Authorization
    header — never logged, returned or written to the price file.
    """
    key = os.environ.get(VENICE_API_KEY_ENV)
    if not key:
        raise CostError(f"{VENICE_API_KEY_ENV} is not set, so Venice prices cannot be fetched")
    request = urllib.request.Request(
        VENICE_MODELS_URL,
        headers={"Authorization": f"Bearer {key}", "User-Agent": "model-observatory"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        payload = json.load(response)
    return _parse_venice_payload(payload)


def fetch_mistral_prices() -> dict[str, dict[str, float]]:
    """Pull Mistral's published per-model prices (USD per million tokens).

    Mistral exposes no pricing endpoint to a standard key, so this parses the
    structured catalogue embedded in its public models page. Only text models
    priced per million tokens are returned: OCR (per page) and audio models (per
    minute or per character) use different billing units and cannot be compared
    or estimated as token rates.

    With `MISTRAL_MODEL_OBSERVATORY_API_KEY` set, every id and alias the API
    actually serves is resolved to its billing model's price, so a spec entry
    under an alias is priced rather than falling through to another provider.
    """
    request = urllib.request.Request(
        MISTRAL_PRICING_URL, headers={"User-Agent": "model-observatory"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        html = response.read().decode("utf-8", errors="replace")
    published = parse_mistral_pricing(html)
    key = os.environ.get(MISTRAL_API_KEY_ENV)
    if not key:
        return published
    served = _fetch_mistral_served_models(key)
    return _map_served_to_published(served, published)


def parse_mistral_pricing(html: str) -> dict[str, dict[str, float]]:
    """Extract `{model_id: {in, out}}` from Mistral's pricing page payload.

    The page is a React Server Components stream: the catalogue appears as
    escaped JSON objects. Only models whose input and output are both priced
    per million tokens are kept, and every id and alias of such a model is keyed
    to the same rates so a spec entry resolves whatever name it uses.
    """
    models: dict[str, dict[str, float]] = {}
    starts = [m.start() for m in re.finditer(r'(?<!\\)\{\\"id\\":\d+,\\"slug\\":\\"', html)]
    for start in starts:
        window = html[start : start + 80000]
        window = window.replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n")
        try:
            entry, _ = json.JSONDecoder().raw_decode(window)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        pricing = entry.get("pricing") or []
        if not isinstance(pricing, list):
            continue
        rates: dict[str, float] = {}
        units: set[str] = set()
        for item in pricing:
            if not isinstance(item, dict):
                continue
            direction = item.get("direction")
            unit = item.get("unit")
            price = item.get("priceUsd")
            if not isinstance(price, (int, float)):
                continue
            if direction in ("input", "output"):
                units.add(str(unit))
                rates.setdefault(str(direction), float(price))
        if units != {"/M Tokens"} or set(rates) != {"input", "output"}:
            continue
        if rates["input"] <= 0 and rates["output"] <= 0:
            continue
        names = list(entry.get("modelIds") or []) + list(entry.get("aliases") or [])
        if not names:
            names = [entry.get("slug")]
        for name in names:
            if isinstance(name, str) and name:
                models[name] = {"in": round(rates["input"], 4), "out": round(rates["output"], 4)}
    return models


def _fetch_mistral_served_models(key: str) -> dict[str, list[str]]:
    """`{served_id: [billing_model_name, id, aliases...]}` from the models API."""
    request = urllib.request.Request(
        MISTRAL_MODELS_URL,
        headers={"Authorization": f"Bearer {key}", "User-Agent": "model-observatory"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        payload = json.load(response)
    out: dict[str, list[str]] = {}
    for model in payload.get("data") or []:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            continue
        names = [model.get("billing_model_name"), model["id"]]
        names.extend(model.get("aliases") or [])
        out[model["id"]] = [name for name in names if isinstance(name, str) and name]
    return out


def _map_served_to_published(
    served: dict[str, list[str]], published: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Price every served id from the published price of its billing model.

    The docs catalogue lists one canonical id per model; the API also answers to
    aliases. Resolving by `billing_model_name` and then by any alias covers both
    without guessing from substrings.
    """
    out: dict[str, dict[str, float]] = dict(published)
    for served_id, names in served.items():
        for name in names:
            if name in published:
                out[served_id] = published[name]
                break
    return out


def fetch_meta_prices() -> dict[str, dict[str, float]]:
    """Pull Meta's published Model API prices (USD per million tokens).

    Meta exposes a markdown pricing page rather than an endpoint. Only per-token
    text models are returned; image, speech and segmentation prices are billed
    per item and cannot be expressed as token rates.
    """
    request = urllib.request.Request(
        META_PRICING_URL, headers={"User-Agent": "model-observatory"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        text = response.read().decode("utf-8", errors="replace")
    return parse_meta_pricing(text)


#: The docs table's tier columns, in the order Meta prints them.
_META_TIERS = ("Contributor mode", "Standard mode")


def parse_meta_pricing(markdown: str) -> dict[str, dict[str, float]]:
    """Extract `{model_id: {in, out}}` from Meta's pricing markdown.

    Each model section names its ids in a `Model(s):` line and follows with a
    usage table whose columns are the pricing modes. Only a single-tier table is
    taken whole. Muse Ember has two columns by *length* (up to and over 200K
    input tokens) rather than by mode, so its first column is the rate a normal
    prompt pays; the long-context column is not a mode a spec can select.
    """
    models: dict[str, dict[str, float]] = {}
    for section in re.split(r"\n### ", markdown)[1:]:
        heading, _, body = section.partition("\n")
        ids = _meta_model_ids(body)
        if not ids:
            continue
        table = _first_markdown_table(body)
        if table is None:
            continue
        header, rows = table
        for model_id in ids:
            in_out = _meta_token_rates(
                header, rows, contributor=model_id.endswith("-contributor")
            )
            if in_out is not None:
                models[model_id] = in_out
    return models


def _meta_model_ids(body: str) -> list[str]:
    """Backticked ids from the `Model:` / `Models:` declaration of a section.

    The declaration can wrap over several lines before the table starts, so
    read on until a blank line, a heading or the table itself.
    """
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if not line.lower().startswith(("model:", "models:")):
            continue
        collected = [line]
        for follow in lines[i + 1 :]:
            if not follow.strip() or follow.lstrip().startswith(("|", "#")):
                break
            collected.append(follow)
        ids = re.findall(r"`([^`]+)`", "\n".join(collected))
        if ids:
            return ids
    return []


def _first_markdown_table(body: str) -> tuple[list[str], list[str]] | None:
    rows = [line.strip() for line in body.splitlines() if line.strip().startswith("|")]
    if len(rows) < 3:
        return None
    header = [cell.strip() for cell in rows[0].strip("|").split("|")]
    body_rows = rows[2:]  # rows[1] is the --- separator
    return header, body_rows


def _meta_token_rates(
    header: list[str], rows: list[str], *, contributor: bool = False
) -> dict[str, float] | None:
    """The input and output rates from the mode column that applies.

    A table with a mode column uses the one for this model: Contributor for a
    `-contributor` id, otherwise Standard. A table whose columns are length tiers
    (Muse Ember) uses the first data column, the short-context rate. Returns None
    when the table is not a per-million-token table.
    """
    wanted = "contributor mode" if contributor else "standard mode"
    column = next(
        (i for i, cell in enumerate(header) if wanted in cell.lower()), None
    )
    if column is None and not contributor:
        column = 1 if len(header) > 1 else None
    if column is None:
        return None
    if "per 1m tokens" not in " ".join(header).lower():
        return None
    rates: dict[str, float] = {}
    for row in rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        if len(cells) <= column:
            continue
        usage = cells[0].lower()
        value = cells[column]
        match = re.fullmatch(r"\$([0-9]+(?:\.[0-9]+)?)", value)
        if match is None:
            continue
        if usage.startswith("input"):
            rates["in"] = float(match[1])
        elif usage.startswith("output"):
            rates["out"] = float(match[1])
    if set(rates) != {"in", "out"}:
        return None
    return rates


def refresh_prices(
    doubleword: dict[str, float] | None = None,
    venice: dict[str, dict[str, float]] | None = None,
    mistral: dict[str, dict[str, float]] | None = None,
    meta: dict[str, dict[str, float]] | None = None,
) -> int:
    """Re-pull OpenRouter prices into the data file, and write Doubleword, Venice,
    Mistral and Meta prices passed in. Returns the OpenRouter model count."""
    raw = json.loads(PRICES_PATH.read_text(encoding="utf-8"))
    request = urllib.request.Request(OPENROUTER_URL, headers={"User-Agent": "model-observatory"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        payload = json.load(response)

    models: dict[str, dict[str, float]] = {}
    for model in payload["data"]:
        pricing = model.get("pricing") or {}
        try:
            price_in = float(pricing.get("prompt", 0))
            price_out = float(pricing.get("completion", 0))
        except (TypeError, ValueError):
            continue
        if price_in <= 0 and price_out <= 0:
            continue
        models[model["id"]] = {"in": round(price_in * 1e6, 4), "out": round(price_out * 1e6, 4)}

    today = datetime.date.today().isoformat()
    raw["as_at"] = today
    raw["providers"]["openrouter"]["models"] = dict(sorted(models.items()))
    raw["providers"]["openrouter"]["as_at"] = today
    if doubleword:
        raw["providers"]["doubleword"]["models"] = {
            k: round(float(v), 4) for k, v in sorted(doubleword.items())
        }
        raw["providers"]["doubleword"]["as_at"] = today
    if venice:
        raw["providers"]["venice"] = {
            "kind": "split",
            "as_at": today,
            "tiers": {"standard": 1.0},  # Venice has no discounted batch/async tier
            "models": {
                k: {"in": round(float(v["in"]), 4), "out": round(float(v["out"]), 4)}
                for k, v in sorted(venice.items())
            },
        }
    if mistral:
        raw["providers"]["mistral"] = {
            "kind": "split",
            "as_at": today,
            "source": MISTRAL_PRICING_URL,
            "tiers": {"standard": 1.0, "batch": 0.5},
            "models": {
                k: {"in": round(float(v["in"]), 4), "out": round(float(v["out"]), 4)}
                for k, v in sorted(mistral.items())
            },
        }
    if meta:
        raw["providers"]["meta"] = {
            "kind": "split",
            "as_at": today,
            "source": META_PRICING_URL,
            "tiers": {"standard": 1.0},
            "models": {
                k: {"in": round(float(v["in"]), 4), "out": round(float(v["out"]), 4)}
                for k, v in sorted(meta.items())
            },
        }
    PRICES_PATH.write_text(json.dumps(raw, indent=1) + "\n", encoding="utf-8")
    return len(models)


@dataclass(frozen=True, slots=True)
class SpecModelCost:
    label: str
    model_string: str
    samples: int
    calls: int
    usd_per_week: float
    priced_as: str | None
    note: str | None = None
    tier: str = "standard"  # the tier this model was costed at
    tier_exact: bool = True  # True if an exact tier price was found, False if approximated
    #: The developer to report the cost under, which is not the vendor that sold
    #: it when a gateway (OpenRouter, Venice) hosts another vendor's model.
    developer: str | None = None
    #: Whose account pays for it, as named by the spec entry's provider (or its
    #: `service` for the generic gateway). Used by `exclude_providers`.
    provider: str | None = None

    def is_excluded(self, providers: frozenset[str] | None) -> bool:
        return bool(providers) and (self.provider or "") in providers


@dataclass(frozen=True, slots=True)
class SpecEstimate:
    cells: int
    models: tuple[SpecModelCost, ...]
    tier: str
    #: Providers whose costs are reported separately and excluded from the totals
    #: (for example a provider covered by prepaid credits).
    excluded: frozenset[str] = frozenset()

    @property
    def billable_models(self) -> tuple[SpecModelCost, ...]:
        """Models whose cost counts toward the totals."""
        return tuple(m for m in self.models if not m.is_excluded(self.excluded))

    @property
    def excluded_models(self) -> tuple[SpecModelCost, ...]:
        return tuple(m for m in self.models if m.is_excluded(self.excluded))

    @property
    def calls(self) -> int:
        return sum(m.calls for m in self.billable_models)

    @property
    def usd_per_week(self) -> float:
        return sum(m.usd_per_week for m in self.billable_models)

    @property
    def excluded_usd_per_week(self) -> float:
        return sum(m.usd_per_week for m in self.excluded_models)

    @property
    def excluded_usd_per_month(self) -> float:
        return self.excluded_usd_per_week * WEEKS_PER_MONTH

    @property
    def all_usd_per_week(self) -> float:
        return self.usd_per_week + self.excluded_usd_per_week

    @property
    def usd_per_month(self) -> float:
        return self.usd_per_week * WEEKS_PER_MONTH

    @property
    def usd_per_year(self) -> float:
        return self.usd_per_week * 52

    def gbp_per_month(self, usd_per_gbp: float = DEFAULT_USD_PER_GBP) -> float:
        return self.usd_per_month / usd_per_gbp

    def by_developer(self) -> list[tuple[str, int, float, float]]:
        """(maker, models, usd_per_week, usd_per_month), dearest first.

        The gateway a model is bought from (OpenRouter, Venice, Doubleword) is
        not its developer, so an OpenRouter-hosted DeepSeek model is billed to
        DeepSeek and a Venice-hosted Gemini model to Google.
        """
        totals: dict[str, tuple[int, float]] = {}
        for m in self.billable_models:
            name = m.developer or "unknown"
            count, usd = totals.get(name, (0, 0.0))
            totals[name] = (count + 1, usd + m.usd_per_week)
        rows = [(name, count, usd, usd * WEEKS_PER_MONTH) for name, (count, usd) in totals.items()]
        return sorted(rows, key=lambda r: (-r[2] - r[1] * 1e-6, r[0]))

    def format_by_developer(self) -> list[str]:
        """The per-developer breakdown as printable lines: a total, then a share."""
        rows = self.by_developer()
        if not rows:
            return []
        name_w = max(len("developer"), max(len(name) for name, *_ in rows))
        model_w = max(len("1 model"), 9)
        month_w = max(len(f"${r[3]:,.2f}") for r in rows)
        header = f"  {'developer':<{name_w}}  {'models':>{model_w}}  {'/week':>9}"
        out = ["", "by developer:", f"{header}  {'/month':>{month_w}}  share"]
        for name, count, usd, usd_month in rows:
            share = usd_month / self.usd_per_month if self.usd_per_month else 0.0
            plural = "s" if count != 1 else ""
            out.append(
                f"  {name:<{name_w}}  {f'{count} model{plural}':>{model_w}}"
                f"  ${usd:>8,.2f}  ${usd_month:>{month_w - 1},.2f}  {share * 100:>4.0f}%"
            )
        return out


def _priced_by(provider: str, service: str | None) -> str:
    """Whose price list a model of this spec entry is looked up in.

    The gateway's service (doubleword, openrouter, venice) when it has a price
    list, otherwise the provider itself (openai, anthropic, google).
    """
    for scope in (service, provider):
        if scope in PROVIDERS:
            return scope
    return provider


def _attributed(price: Price, *, developer: str | None) -> Price:
    """`price` with its developer filled in, keeping where the number came from."""
    return Price(
        price.label,
        price.provider,
        price.price_in,
        price.price_out,
        price.total,
        developer=developer,
    )


def resolve_spec_model(
    provider: str, service: str | None, model: str, label: str | None = None
) -> tuple[Price, str]:
    """Map a spec entry onto a priced model, preferring an exact provider scope.

    The returned `Price` records the vendor whose price list supplied it — a
    gateway service such as openrouter or venice — so `Price.provider` says where
    the number came from. `label` is the spec entry's own label; it lets a vendor
    only reachable through such a gateway (DeepSeek, Z.ai, Moonshot, ...) still be
    reported under its developer when the cost is broken down by developer.
    """
    priced_by = _priced_by(provider, service)
    # A spec entry on a gateway names its own vendor; a native provider is its own
    # maker. Set before any lookup so the first-scope return path has it.
    maker = label if priced_by != provider and provider not in _NATIVE_PROVIDER_TIERS else None

    for scope in (service, provider):
        if scope in PROVIDERS:
            price = lookup(model, provider=scope)
            return _attributed(price, developer=maker), f"{scope}"
    # First-party providers (openai/anthropic/google) have no price list of their
    # own; price them from the mirror of the vendor catalogue, which also carries
    # exact :batch rates. The vendor slug scopes the match to that namespace so a
    # bare model id can't collide with another provider's lookalike.
    if provider in _NATIVE_PROVIDER_TIERS and _PRICE_MIRROR in PROVIDERS:
        try:
            price = lookup(f"{provider}/{model}", provider=_PRICE_MIRROR)
            return _attributed(price, developer=provider), f"{provider} (via {_PRICE_MIRROR})"
        except CostError:
            pass
    price = lookup(model)  # unscoped; may be priced by a provider you are not using
    return price, f"{price.provider} (unscoped)"


def estimate_spec(
    spec: Any,
    bank: Any,
    *,
    input_tokens: int = DEFAULT_INPUT_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    price_ratio: float = DEFAULT_PRICE_RATIO,
    tier: str = "standard",
    exclude_providers: tuple[str, ...] = (),
) -> SpecEstimate:
    """Cost a run specification: its selected cells, models and per-model sample counts.

    `bank` may be a legacy `QuestionBank`, a `QuestionCatalog`, or a runner
    `Selection`; only its `cells(conditions)` count is used.

    `exclude_providers` names providers whose models are costed and shown but left
    out of the weekly/monthly/yearly totals and the developer breakdown. A model is
    matched on the provider that pays for it: the spec entry's own `provider`, or
    its `service` for the generic `openai-api` gateway.
    """
    excluded = frozenset(exclude_providers)
    cells = len(bank.cells(spec.conditions))
    out: list[SpecModelCost] = []
    for model in spec.models:
        samples = spec.samples_for(model)
        calls = cells * samples + (1 if spec.meta_prompt_for(model) else 0)
        if model.is_manual:
            out.append(
                SpecModelCost(
                    model.label,
                    model.model_string,
                    samples,
                    calls,
                    0.0,
                    None,
                    "hand-collected, no API cost",
                    developer=model.label,
                    provider=model.provider,
                )
            )
            continue
        try:
            price, priced_as = resolve_spec_model(
                model.provider, model.service, model.model, model.label
            )
        except CostError as exc:
            out.append(
                SpecModelCost(
                    model.label,
                    model.model_string,
                    samples,
                    calls,
                    0.0,
                    None,
                    str(exc),
                    developer=model.label,
                    provider=serving_provider(model.provider, model.service),
                )
            )
            continue
        # A gateway service (openrouter, venice, doubleword) sold this model, so its
        # own label names the developer; a native provider is the developer.
        gateway = _priced_by(model.provider, model.service) != model.provider
        rate_in, rate_out = price.rates(price_ratio)
        # The tier a model actually runs at comes from its own params; the run-wide
        # `tier` is only the default for models that set none.
        model_tier = tier_for_params(spec.params_for(model))
        if model_tier == "standard":
            model_tier = tier
        # Prefer the model's own exact tier price; fall back to the serving provider's
        # tier multiplier (not the price-table provider a frontier model is priced from).
        exact = exact_tier_rates(price, model_tier, price_ratio)
        if exact is not None:
            rate_in, rate_out = exact
            discount = 1.0
        else:
            discount = discount_for(serving_provider(model.provider, model.service), model_tier)
        usd = (
            (calls * input_tokens / 1e6) * rate_in + (calls * output_tokens / 1e6) * rate_out
        ) * discount
        out.append(
            SpecModelCost(
                model.label,
                model.model_string,
                samples,
                calls,
                usd,
                priced_as,
                tier=model_tier,
                tier_exact=exact is not None or model_tier == "standard",
                # A spec entry names the vendor it is bought from; that wins over
                # the vendor slug of whichever price list (openrouter, venice) sold
                # it, which is only a stand-in when the entry names none.
                developer=model.label if gateway else price.maker,
                provider=serving_provider(model.provider, model.service),
            )
        )
    return SpecEstimate(cells=cells, models=tuple(out), tier=tier, excluded=excluded)


def format_spec_estimate(est: SpecEstimate, *, usd_per_gbp: float = DEFAULT_USD_PER_GBP) -> str:
    width = max(len(m.label) for m in est.models)
    lines = [f"{est.cells} cell(s) from the selection", ""]
    for m in est.models:
        tier_note = m.tier if m.tier_exact else f"{m.tier} (~avg)"
        detail = m.note or f"priced as {m.priced_as}, tier {tier_note}"
        marker = "  [excluded]" if m.is_excluded(est.excluded) else ""
        lines.append(
            f"  {m.label:<{width}}  {m.samples:>3} sample(s)  {m.calls:>7,} call(s)"
            f"  ${m.usd_per_week:>8,.2f}/week   {detail}{marker}"
        )
    lines += [
        "",
        f"default tier   {est.tier}  (per-model tiers shown above)",
        f"per week       ${est.usd_per_week:,.2f}  ({est.calls:,} call(s))",
        f"per month      ${est.usd_per_month:,.2f}  (about £{est.gbp_per_month(usd_per_gbp):,.0f})",
        f"per year       ${est.usd_per_year:,.2f}",
        f"Prices as at {PRICES_AS_AT}.",
    ]
    if est.excluded_models:
        paid = ", ".join(sorted({m.provider or "unknown" for m in est.excluded_models}))
        lines += [
            "",
            f"excluded from the totals above ({paid}):",
            f"  per week       ${est.excluded_usd_per_week:,.2f}"
            f"  ({sum(m.calls for m in est.excluded_models):,} call(s))",
            f"  per month      ${est.excluded_usd_per_month:,.2f}",
            f"  all providers  ${est.all_usd_per_week:,.2f}/week",
        ]
    lines += est.format_by_developer()
    return "\n".join(lines)


def sensitivity(
    *,
    cell_counts: list[int],
    sample_counts: list[int],
    **kwargs: Any,
) -> list[tuple[int, list[tuple[int, float]]]]:
    """Monthly USD across a grid of cell and sample counts."""
    return [
        (
            cells,
            [
                (samples, estimate(cells=cells, samples=samples, **kwargs).usd_per_month)
                for samples in sample_counts
            ],
        )
        for cells in cell_counts
    ]


def format_sensitivity(
    rows: list[tuple[int, list[tuple[int, float]]]], sample_counts: list[int]
) -> str:
    header = "cells | " + " | ".join(f"n={n:<7}" for n in sample_counts)
    out = [header, "-" * len(header)]
    for cells, row in rows:
        out.append(f"{cells:>5} | " + " | ".join(f"${usd:>8,.0f}" for _, usd in row))
    return "\n".join(out)
