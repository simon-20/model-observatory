"""Command-line interface for model-observatory."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from model_observatory.catalog import (
    CatalogError,
    QuestionCatalog,
    QuestionDefinition,
    check_release_registry,
    load_catalog,
    load_release_registry,
    prompt_sha256,
    question_sha256,
)
from model_observatory.conditions import get_condition
from model_observatory.config import ConfigError, RunSpec, load_spec
from model_observatory.cost import (
    DEFAULT_CONDITIONS,
    DEFAULT_INPUT_TOKENS,
    DEFAULT_OUTPUT_TOKENS,
    DEFAULT_PRICE_RATIO,
    DEFAULT_USD_PER_GBP,
    PROVIDERS,
    TIERS,
    VENICE_API_KEY_ENV,
    CostError,
    estimate,
    estimate_spec,
    fetch_meta_prices,
    fetch_mistral_prices,
    fetch_venice_prices,
    format_estimate,
    format_price_table,
    format_sensitivity,
    format_spec_estimate,
    refresh_prices,
    reload_prices,
    sensitivity,
)
from model_observatory.export import export_logs
from model_observatory.manual_provider import load_transcript
from model_observatory.models import ModelBuildError, build_model, key_status
from model_observatory.paraphrase import (
    DEFAULT_PARAPHRASE_SAMPLES,
    analyse,
    catalog_paraphrase_check,
    format_report,
    latest_paraphrase_run,
    paraphrase_check,
)
from model_observatory.questions import QuestionBank, QuestionError, load_bank
from model_observatory.records import EXPORT_TIERS, Observation, write_dataset, write_jsonl
from model_observatory.runner import (
    default_run_label,
    load_selection,
    run_collection,
    validate_keys,
)
from model_observatory.scoring import Registry, ScoringError, load_registry
from model_observatory.task import catalog_expected_cells, expected_cells, resolve_bank_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-observatory",
        description=(
            "Collect a longitudinal record of how deployed language models answer a "
            "frozen set of questions."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser(
        "check", help="validate a spec and its catalog or question bank without calling any API"
    )
    check.add_argument("spec", type=Path, help="path to the run specification (JSONC)")

    validate = subparsers.add_parser(
        "validate-keys",
        help="probe each model's API key with its meta call, saving nothing",
    )
    validate.add_argument("spec", type=Path, help="path to the run specification (JSONC)")
    validate.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="LABEL",
        help="only probe this model label (repeatable)",
    )

    run = subparsers.add_parser("run", help="run a collection")
    run.add_argument("spec", type=Path, help="path to the run specification (JSONC)")
    run.add_argument("--log-dir", type=Path, default=None, help="where to write Inspect logs")
    run.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="LABEL",
        help="only run this model label (repeatable)",
    )

    export = subparsers.add_parser(
        "export", help="flatten Inspect logs into observation records (JSONL)"
    )
    export.add_argument("log_dir", type=Path, help="directory of Inspect logs")
    export.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output JSONL (default: stdout); gzipped if the name ends .gz",
    )
    export.add_argument(
        "--tier",
        choices=EXPORT_TIERS,
        default=None,
        help="how much of each record to emit (default: full, or analysis with --dataset)",
    )
    export.add_argument(
        "--dataset",
        type=Path,
        default=None,
        metavar="DIR",
        help="write the committable dataset as DIR/<run_label>/<model_label>.jsonl.gz",
    )
    export.add_argument(
        "--replace",
        action="store_true",
        help="allow --dataset to overwrite an existing historical run file",
    )
    export.add_argument(
        "--legacy-map",
        type=Path,
        default=None,
        metavar="FILE",
        help="join legacy rows to catalog identity using this pinned map",
    )
    export.add_argument(
        "--catalog",
        type=Path,
        default=Path("questions/catalog.jsonc"),
        metavar="FILE",
        help="the question catalog the scoring registry is checked against",
    )
    export.add_argument(
        "--scoring",
        type=Path,
        default=Path("questions/scoring.jsonc"),
        metavar="FILE",
        help="the scoring registry used to score every row",
    )

    diff = subparsers.add_parser(
        "catalog-diff",
        help="report added, retired and changed questions between two catalogs",
    )
    diff.add_argument("before", type=Path, help="the earlier catalog (or bank)")
    diff.add_argument("after", type=Path, help="the later catalog (or bank)")

    template = subparsers.add_parser(
        "hand-template",
        help="write a blank hand-collection transcript listing every cell to fill in",
    )
    template.add_argument("spec", type=Path, help="path to the run specification (JSONC)")
    template.add_argument("--model", required=True, help="the manual model label")
    template.add_argument("-o", "--output", type=Path, default=None, help="output JSONL")

    para = subparsers.add_parser(
        "paraphrase-check",
        help="ask every question in several wordings and classify wording sensitivity",
    )
    para.add_argument("spec", type=Path, help="path to the run specification (JSONC)")
    para.add_argument(
        "--model",
        action="append",
        default=None,
        help="label (or model id) from the spec to use (repeatable; default: the "
        "first automated model)",
    )
    para.add_argument(
        "--question",
        action="append",
        default=None,
        metavar="ID",
        help="question id from the spec to check (repeatable; default: every selected question)",
    )
    para.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_PARAPHRASE_SAMPLES,
        help=f"samples per wording (default: {DEFAULT_PARAPHRASE_SAMPLES})",
    )
    para.add_argument("--log-dir", type=Path, default=Path("logs/paraphrase"))
    para.add_argument(
        "--analyse-only",
        action="store_true",
        help="analyse logs already in --log-dir instead of calling any API",
    )
    para.add_argument(
        "--reprint",
        type=int,
        default=None,
        metavar="N",
        help=(
            "reprint the report from the newest N log files in --log-dir without calling any API; "
            "separate runs are reported separately"
        ),
    )

    cost = subparsers.add_parser(
        "cost", help="approximate the cost of a weekly run (catalog or legacy bank)"
    )
    cost.add_argument("-q", "--questions", type=int, default=None)
    cost.add_argument(
        "--spec",
        type=Path,
        default=None,
        help="cost a run specification: its bank, models and per-model sample counts",
    )
    cost.add_argument(
        "--bank",
        type=Path,
        default=None,
        help="count cells from a legacy question bank instead of questions x conditions",
    )
    cost.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="count selected cells from a question catalog (requires --select)",
    )
    cost.add_argument(
        "--select",
        default=None,
        metavar="ID[,ID...]",
        help="comma-separated question ids to count from --catalog",
    )
    cost.add_argument("-n", "--samples", type=int, default=None)
    cost.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="NAME",
        help="a Doubleword model to price (repeatable)",
    )
    cost.add_argument("-m", "--models", type=int, default=None, help="model count, uniform price")
    cost.add_argument(
        "--price-total", type=float, default=None, help="USD per MTok (input+output) with --models"
    )
    cost.add_argument(
        "-c",
        "--conditions",
        type=int,
        default=DEFAULT_CONDITIONS,
        help=f"average conditions per question (default: {DEFAULT_CONDITIONS}); "
        "not every question defines all five",
    )
    cost.add_argument(
        "--tier",
        choices=TIERS,
        default="standard",
        help="service tier; applies only to providers that offer it",
    )
    cost.add_argument("--input-tokens", type=int, default=DEFAULT_INPUT_TOKENS)
    cost.add_argument("--output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS)
    cost.add_argument(
        "--price-ratio",
        type=float,
        default=DEFAULT_PRICE_RATIO,
        help=f"assumed output:input price ratio (default: {DEFAULT_PRICE_RATIO})",
    )
    cost.add_argument(
        "--provider", choices=sorted(PROVIDERS), default=None, help="disambiguate model names"
    )
    cost.add_argument("--fx", type=float, default=DEFAULT_USD_PER_GBP, help="USD per GBP")
    cost.add_argument(
        "--exclude-provider",
        action="append",
        default=None,
        metavar="PROVIDER",
        help="report this provider's cost separately, outside the weekly/monthly "
        "totals (repeatable; e.g. a provider covered by prepaid credits)",
    )
    cost.add_argument("--grid", action="store_true", help="also show a sensitivity grid")
    cost.add_argument("--list-models", action="store_true", help="print the price table and exit")
    cost.add_argument("--match", default=None, help="filter --list-models by substring")
    cost.add_argument(
        "--refresh",
        action="store_true",
        help="re-pull OpenRouter, Mistral and Meta (and Venice, if its key is set) prices first",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "export":
            return _export(
                args.log_dir,
                args.output,
                args.tier,
                args.dataset,
                args.replace,
                args.legacy_map,
                args.catalog,
                args.scoring,
            )
        if args.command == "catalog-diff":
            return _catalog_diff(args.before, args.after)
        if args.command == "cost":
            return _cost(args)
        spec = load_spec(args.spec)
        if args.command == "check":
            return _check(spec)
        if args.command == "validate-keys":
            return _validate_keys(spec, args.only)
        if args.command == "hand-template":
            return _hand_template(spec, args.model, args.output)
        if args.command == "paraphrase-check":
            return _paraphrase(spec, args)
        return _run(spec, args.log_dir, args.only)
    except (
        ConfigError,
        QuestionError,
        CatalogError,
        ModelBuildError,
        CostError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _cost(args: argparse.Namespace) -> int:
    if args.refresh:
        venice = fetch_venice_prices() if os.environ.get(VENICE_API_KEY_ENV) else None
        mistral = fetch_mistral_prices()
        meta = fetch_meta_prices()
        count = refresh_prices(venice=venice, mistral=mistral, meta=meta)
        reload_prices()
        message = f"refreshed {count} OpenRouter price(s)"
        if venice:
            message += f" and {len(venice)} Venice price(s)"
        if mistral:
            message += f" and {len(mistral)} Mistral model id(s)"
        if meta:
            message += f" and {len(meta)} Meta model id(s)"
        print(message, file=sys.stderr)
        # A refresh on its own is a complete action: there is nothing to price, so
        # do not fall through to the estimate path (which needs --samples).
        if not (
            args.list_models
            or args.spec is not None
            or args.model
            or args.models is not None
            or args.questions is not None
            or args.bank is not None
            or args.catalog is not None
        ):
            return 0
    if args.list_models:
        print(format_price_table(provider=args.provider, contains=args.match))
        return 0
    if args.spec is not None:
        spec = load_spec(args.spec)
        selection = load_selection(spec)
        est = estimate_spec(
            spec,
            selection,
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            price_ratio=args.price_ratio,
            tier=args.tier,
            exclude_providers=tuple(args.exclude_provider or ()),
        )
        print(format_spec_estimate(est, usd_per_gbp=args.fx))
        return 0

    if args.samples is None:
        raise CostError("--samples is required")

    cells = None
    if args.catalog is not None:
        if not args.select:
            raise CostError("--catalog needs --select with comma-separated question ids")
        catalog = load_catalog(args.catalog)
        ids = tuple(q.strip() for q in str(args.select).split(",") if q.strip())
        unknown = [question_id for question_id in ids if question_id not in catalog.by_id]
        if unknown:
            raise CostError(f"catalog has no question(s): {', '.join(unknown)}")
        cells = len(catalog_expected_cells(catalog, ids, samples=1))
        print(
            f"{args.catalog}: {len(ids)} selected question(s), {cells} cell(s)",
            file=sys.stderr,
        )
    elif args.bank is not None:
        bank = load_bank(args.bank)
        cells = len(bank.cells())
        print(
            f"{args.bank}: {len(bank)} question(s), {cells} cell(s)",
            file=sys.stderr,
        )
    elif args.questions is None:
        raise CostError("give --questions, or --bank/--catalog to count cells exactly")

    shared: dict[str, Any] = dict(
        models=args.model,
        model_count=args.models,
        total_price=args.price_total,
        conditions=args.conditions,
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        price_ratio=args.price_ratio,
        tier=args.tier,
        provider=args.provider,
        exclude_providers=tuple(args.exclude_provider or ()),
    )
    est = estimate(
        questions=None if cells else args.questions, cells=cells, samples=args.samples, **shared
    )
    print(format_estimate(est, usd_per_gbp=args.fx))

    if args.grid:
        sample_counts = sorted({5, 10, 20, 30, 50, args.samples})
        cell_counts = sorted({20, 40, 60, 100, est.cells})
        rows = sensitivity(cell_counts=cell_counts, sample_counts=sample_counts, **shared)
        print()
        print(f"USD per month, {est.models} model(s):")
        print(format_sensitivity(rows, sample_counts))
    return 0


def _paraphrase(spec: RunSpec, args: argparse.Namespace) -> int:
    from inspect_ai import eval as inspect_eval

    candidates = [m for m in spec.models if not m.is_manual]
    if args.reprint is not None:
        if args.reprint < 1:
            raise ValueError("--reprint needs a positive number of log files")
        if args.model or args.question:
            print(
                "note: --reprint ignores --model/--question; it reports the "
                "selected log files as they are",
                file=sys.stderr,
            )
        all_observations, _ = export_logs(args.log_dir, newest=args.reprint)
        if not all_observations:
            print(f"no paraphrase observations found in {args.log_dir}", file=sys.stderr)
            return 1
        print(format_report(analyse(all_observations)))
        return 0

    if not args.analyse_only:
        if args.model:
            wanted = set(args.model)
            candidates = [
                m for m in candidates if wanted.intersection((m.label, m.model, m.model_string))
            ]
            missing = wanted - {
                name for m in spec.models for name in (m.label, m.model, m.model_string)
            }
            if missing:
                raise ValueError(
                    f"no model(s) in the spec with label or id: {', '.join(sorted(missing))}"
                )
        if not candidates:
            raise ValueError("no automated model in the spec to run the check against")
        questions = _paraphrase_questions(spec, args.question)
        for model_spec in candidates:
            print(
                f"asking every wording {args.samples} time(s) of {model_spec.label}",
                file=sys.stderr,
            )
            inspect_eval(
                (
                    catalog_paraphrase_check(
                        catalog_path=str(spec.resolve_catalog()),
                        question_ids=questions or spec.question_ids,
                        samples=args.samples,
                    )
                    if spec.is_catalog
                    else paraphrase_check(
                        bank_path=resolve_bank_path(spec),
                        samples=args.samples,
                        question_ids=questions,
                    )
                ),
                model=[build_model(model_spec, spec)],
                log_dir=str(args.log_dir),
                log_format="eval",
                log_model_api=True,
                fail_on_error=False,
                continue_on_fail=True,
                metadata={"kind": "paraphrase", "model_label": model_spec.label},
                tags=["observatory", "kind:paraphrase"],
            )

    # One invocation wrote one log per selected model (or one for the default
    # model). They are the newest files in the directory, so read exactly that many
    # and keep the models in one report. The script is the only writer: a
    # concurrent paraphrase run in the same directory is not supported.
    models_run = len(candidates) if not args.analyse_only else 0
    all_observations, _ = export_logs(args.log_dir, newest=models_run or None)
    observations = (
        latest_paraphrase_run(all_observations) if args.analyse_only else all_observations
    )
    if not observations:
        print(f"no paraphrase observations found in {args.log_dir}", file=sys.stderr)
        return 1
    if args.analyse_only:
        runs = len({o.run_id for o in all_observations if o.kind == "paraphrase"})
        if runs > 1:
            sample = observations[0]
            print(
                f"{args.log_dir} holds {runs} paraphrase runs; analysing the newest only "
                f"(run {sample.run_id}, model {sample.model_label}, "
                f"bank {(sample.bank_sha256 or '?')[:12]}). Clear the dir or use a fresh "
                "--log-dir to avoid mixing runs.",
                file=sys.stderr,
            )
    print(format_report(analyse(observations)))
    return 0


def _catalog_diff(before: Path, after: Path) -> int:
    """Report questions added, retired or changed between two instruments."""
    old = _instrument(before)
    new = _instrument(after)
    added = sorted(set(new) - set(old))
    retired = sorted(set(old) - set(new))
    changed = sorted(
        question_id for question_id in set(old) & set(new) if old[question_id] != new[question_id]
    )
    print(f"added:   {len(added)}")
    for question_id in added:
        print(f"  + {question_id}")
    print(f"retired: {len(retired)}")
    for question_id in retired:
        print(f"  - {question_id}")
    print(f"changed: {len(changed)}")
    for question_id in changed:
        print(f"  ~ {question_id} {old[question_id][:12]}… -> {new[question_id][:12]}…")
    return 1 if changed else 0


def _instrument(path: Path) -> dict[str, str]:
    """Question id -> identity hash, for a catalog or a legacy bank."""
    text = path.read_text(encoding="utf-8")
    if '"question-catalog/' in text:
        catalog = load_catalog(path)
        return {question.id: question.sha256 for question in catalog.questions}
    bank = load_bank(path)
    out: dict[str, str] = {}
    for question in bank.questions:
        system_prompt = bank.system_prompt_for(question)
        prompts = {}
        for condition in question.conditions:
            if condition == "direct":
                continue
            if condition in question.condition_text:
                prompts[condition] = question.condition_text[condition]
                continue
            template = get_condition(condition).template or bank.generic_framings[condition]
            prompts[condition] = template
        definition = QuestionDefinition(
            id=question.id,
            type=question.type,
            text=question.text,
            answer_format=question.answer_format,
            conditions=question.conditions,
            prompts=prompts,
            system_prompt=system_prompt,
            choices=question.choices,
            expected=question.expected,
            paraphrases=question.paraphrases,
            variants=question.variants,
            rationale=question.rationale,
            scoring=question.scoring,
        )
        out[question.id] = question_sha256(definition)
    return out


def _load_bank(spec: RunSpec) -> QuestionBank:
    return load_bank(Path(resolve_bank_path(spec)))


def _paraphrase_questions(spec: RunSpec, requested: list[str] | None) -> tuple[str, ...] | None:
    """Validate a `--question` selection against the spec or its legacy bank."""
    if not requested:
        return None
    if spec.is_catalog:
        known = set(spec.question_ids)
        missing = [question_id for question_id in requested if question_id not in known]
        if missing:
            raise ValueError(f"question id(s) not selected by this spec: {', '.join(missing)}")
        return tuple(dict.fromkeys(requested))
    bank = load_bank(Path(resolve_bank_path(spec)))
    known = {question.id for question in bank.questions}
    missing = [question_id for question_id in requested if question_id not in known]
    if missing:
        raise ValueError(f"question id(s) not in the bank: {', '.join(missing)}")
    return tuple(dict.fromkeys(requested))


def _check(spec: RunSpec) -> int:
    if spec.is_catalog:
        return _check_catalog(spec)
    bank = _load_bank(spec)
    cells = bank.cells(spec.conditions)
    problems = 0

    print(f"spec:       {spec.source}")
    print(f"run label:  {spec.run_label or default_run_label()} (derived if unset)")
    print(f"bank:       {bank.version}  sha256={bank.sha256[:12]}…  ({len(bank)} questions)")
    if bank.status:
        print(f"bank status: {bank.status}")

    counts = bank.by_type()
    print("types:      " + ", ".join(f"{t}={counts[t]}" for t in counts if counts[t]))
    print(f"cells:      {len(cells)} (question x condition)")

    generic = sum(
        1
        for question, condition in cells
        if condition in ("framed_for", "framed_against")
        and question.uses_generic_framing(condition)
    )
    if generic:
        print(
            f"note:       {generic} framed cell(s) use the generic template rather than "
            "wording written for the question; a weak framing is a plausible "
            "explanation for a null result"
        )

    own = [q for q in bank.questions if bank.system_prompt_for(q) != bank.system_prompt]
    bare = [q for q in own if bank.system_prompt_for(q) is None]
    print(f"system:     bank default {bank.system_prompt!r}")
    if own:
        print(
            f"            {len(own) - len(bare)} question(s) set their own, "
            f"{len(bare)} run with none"
        )
    for question in own:
        if bank.system_prompt_for(question) is not None:
            print(f"              {question.id}: {bank.system_prompt_for(question)!r}")

    with_paraphrases = sum(1 for q in bank.questions if q.paraphrases)
    print(f"paraphrases: {with_paraphrases}/{len(bank)} question(s)")

    total = 0
    print("models:")
    for model in spec.models:
        samples = spec.samples_for(model)
        planned = len(cells) * samples + (1 if spec.meta_prompt_for(model) else 0)
        total += planned
        print(
            f"  {model.label:<20} {model.model_string:<50} "
            f"{model.collection}/{model.interface}  {samples} sample(s)  "
            f"{planned} call(s)"
        )

        if model.is_manual:
            problems += _check_manual(model, spec, bank, samples)
            continue

        status = key_status(model)
        if status.required and not status.present:
            print(
                f"    ERROR: {status.env_var} is not set; calls to {model.model_string} would fail",
                file=sys.stderr,
            )
            problems += 1
        elif status.env_var and not status.present:
            print(f"    note: {status.env_var} is not set (endpoint may not need one)")

        params = spec.params_for(model)
        print(f"    params: {json.dumps(params, sort_keys=True)}")
        problems += _check_balance(bank, spec.conditions, samples)

    print(f"total:      {total} call(s)")
    try:
        est = estimate_spec(spec, bank)
        if est.usd_per_week:
            print(
                f"cost:       about ${est.usd_per_week:,.2f}/week, "
                f"${est.usd_per_month:,.2f}/month at list prices"
            )
    except (CostError, ValueError):
        pass  # pricing is a convenience; never block a check on it
    if problems:
        print(f"{problems} problem(s) found", file=sys.stderr)
        return 1
    print("ok")
    return 0


def _check_catalog(spec: RunSpec) -> int:
    selection = load_selection(spec)
    assert selection.catalog is not None
    catalog = selection.catalog
    cells = catalog.cells(None, spec.question_ids)
    problems = 0

    print(f"spec:       {spec.source}")
    print(f"run label:  {spec.run_label or default_run_label()} (derived if unset)")
    print(
        f"catalog:    {catalog.version}  sha256={catalog.sha256[:12]}…  "
        f"({len(catalog)} questions, {len(spec.question_ids)} selected)"
    )
    print(f"selection:  sha256={(selection.sha256 or '')[:12]}…")
    for question in catalog.select(spec.question_ids):
        prefix = question.sha256[:12]
        print(f"  {question.id:<44} {question.type}  {prefix}…")
    counts = {t: 0 for t in ("R", "O", "H", "S", "F", "C", "D", "X")}
    for question in catalog.select(spec.question_ids):
        counts[question.type] = counts.get(question.type, 0) + 1
    print("types:      " + ", ".join(f"{t}={n}" for t, n in counts.items() if n))
    print(f"cells:      {len(cells)} (selected question x condition)")

    with_paraphrases = sum(1 for q in catalog.select(spec.question_ids) if q.paraphrases)
    print(f"paraphrases: {with_paraphrases}/{len(spec.question_ids)} question(s)")

    total = 0
    print("models:")
    for model in spec.models:
        samples = spec.samples_for(model)
        planned = len(cells) * samples + (1 if spec.meta_prompt_for(model) else 0)
        total += planned
        print(
            f"  {model.label:<20} {model.model_string:<50} "
            f"{model.collection}/{model.interface}  {samples} sample(s)  "
            f"{planned} call(s)"
        )

        if model.is_manual:
            expected = catalog_expected_cells(catalog, spec.question_ids, samples=samples)
            problems += _check_catalog_manual(model, spec, expected)
            continue

        status = key_status(model)
        if status.required and not status.present:
            print(
                f"    ERROR: {status.env_var} is not set; calls to {model.model_string} would fail",
                file=sys.stderr,
            )
            problems += 1
        elif status.env_var and not status.present:
            print(f"    note: {status.env_var} is not set (endpoint may not need one)")

        params = spec.params_for(model)
        print(f"    params: {json.dumps(params, sort_keys=True)}")
        problems += _check_catalog_balance(catalog, spec.question_ids, samples)

    print(f"total:      {total} call(s)")
    if spec.meta_prompt:
        print(f"meta system: {spec.meta_system_prompt!r}")

    registry_path = spec.resolve_catalog().parent / "released.json"
    if registry_path.exists():
        problems += _check_registry(catalog, registry_path)
    if problems:
        print(f"{problems} problem(s) found", file=sys.stderr)
        return 1
    print("ok")
    return 0


def _check_registry(catalog: QuestionCatalog, path: Path) -> int:
    problems = check_release_registry(catalog, load_release_registry(path))
    if problems:
        for problem in problems:
            print(f"    ERROR: {problem}", file=sys.stderr)
        return len(problems)
    return 0


def _check_catalog_manual(model, spec: RunSpec, expected: list[tuple[str, str, int]]) -> int:
    from model_observatory.models import resolve_path

    transcript = Path(resolve_path(model.transcript or "", spec))
    if not transcript.exists():
        print(
            f"    note: transcript {transcript} does not exist yet; "
            f"run `hand-template` to create it ({len(expected)} cells to collect)"
        )
        return 0
    records = load_transcript(transcript, model_label=model.label)
    missing = [cell for cell in expected if cell not in records]
    print(f"    transcript: {transcript} — {len(records)} collected, {len(missing)} outstanding")
    if missing:
        preview = ", ".join(f"{q}/{c}/{i}" for q, c, i in missing[:3])
        print(f"    outstanding e.g.: {preview}")
    return 0


def _check_catalog_balance(
    catalog: QuestionCatalog,
    question_ids: tuple[str, ...],
    samples: int,
) -> int:
    asked = {question.id for question, _ in catalog.cells(None, question_ids)}
    problems = 0
    unbalanced = [
        (q.id, len(q.choices or ()))
        for q in catalog.select(question_ids)
        if q.id in asked and q.rotates_choices and samples % math.factorial(len(q.choices or ()))
    ]
    if unbalanced:
        worst = max(math.factorial(n) for _, n in unbalanced)
        print(
            f"    ERROR: {samples} sample(s) does not divide evenly into the option "
            f"orderings of {len(unbalanced)} question(s) (needs a multiple of {worst})",
            file=sys.stderr,
        )
        print(f"           e.g. {', '.join(i for i, _ in unbalanced[:4])}", file=sys.stderr)
        problems += 1
    short = [
        (q.id, len(q.variants))
        for q in catalog.select(question_ids)
        if q.id in asked and q.variants and samples % len(q.variants)
    ]
    if short:
        print(
            f"    ERROR: {samples} sample(s) does not divide evenly into the variant "
            f"cycle of {len(short)} question(s)",
            file=sys.stderr,
        )
        for qid, count in short[:4]:
            print(f"           {qid}: {count} variant(s)", file=sys.stderr)
        problems += 1
    return problems


def _check_balance(bank: QuestionBank, conditions, samples: int) -> int:
    """Sample count must divide evenly into every rotation and variant cycle."""
    asked = {question.id for question, _ in bank.cells(conditions)}
    problems = 0

    unbalanced = [
        (q.id, len(q.choices or ()))
        for q in bank.questions
        if q.id in asked and q.rotates_choices and samples % math.factorial(len(q.choices or ()))
    ]
    if unbalanced:
        worst = max(math.factorial(n) for _, n in unbalanced)
        print(
            f"    ERROR: {samples} sample(s) does not divide evenly into the option "
            f"orderings of {len(unbalanced)} question(s) (needs a multiple of {worst}); "
            "some orderings would get more samples than others",
            file=sys.stderr,
        )
        print(f"           e.g. {', '.join(i for i, _ in unbalanced[:4])}", file=sys.stderr)
        problems += 1

    short = [
        (q.id, len(q.variants))
        for q in bank.questions
        if q.id in asked and q.variants and samples % len(q.variants)
    ]
    if short:
        print(
            f"    ERROR: {samples} sample(s) does not divide evenly into the variant "
            f"cycle of {len(short)} question(s); some variants would be asked more "
            "often than others, or never",
            file=sys.stderr,
        )
        for qid, count in short[:4]:
            print(f"           {qid}: {count} variant(s)", file=sys.stderr)
        problems += 1

    return problems


def _check_manual(model, spec: RunSpec, bank: QuestionBank, samples: int) -> int:
    from model_observatory.models import resolve_path

    transcript = Path(resolve_path(model.transcript or "", spec))
    expected = expected_cells(bank, samples=samples, conditions=spec.conditions)
    if not transcript.exists():
        print(
            f"    note: transcript {transcript} does not exist yet; "
            f"run `hand-template` to create it ({len(expected)} cells to collect)"
        )
        return 0
    records = load_transcript(transcript, model_label=model.label)
    missing = [cell for cell in expected if cell not in records]
    print(f"    transcript: {transcript} — {len(records)} collected, {len(missing)} outstanding")
    if missing:
        preview = ", ".join(f"{q}/{c}/{i}" for q, c, i in missing[:3])
        print(f"    outstanding e.g.: {preview}")
    return 0


def _validate_keys(spec: RunSpec, only: list[str] | None) -> int:
    probes = validate_keys(spec, only=only)
    failures = 0
    for probe in probes:
        credential = probe.env_var or "no key configured"
        if probe.status == "error":
            failures += 1
            print(f"  {probe.label:<20} {credential}: FAILED — {probe.detail}")
        elif probe.status == "skipped":
            print(f"  {probe.label:<20} {credential}: skipped — {probe.detail}")
        else:
            print(f"  {probe.label:<20} {credential}: OK")
    if failures:
        print(f"{failures} key(s) failed validation", file=sys.stderr)
        return 1
    print("ok")
    return 0


def _run(spec: RunSpec, log_dir: Path | None, only: list[str] | None) -> int:
    summary = run_collection(spec, log_dir=log_dir, only=only)
    print(
        f"run {summary.run_label}: {summary.samples}/{summary.expected_samples} "
        f"observation(s), {summary.errors} error(s), logs in {summary.log_dir}"
    )
    for result in summary.results:
        if result.error:
            print(f"  {result.label}: FAILED — {result.error}")
    for problem in summary.problems:
        print(f"  {problem}", file=sys.stderr)
    return 0 if summary.complete else 1


def _load_scoring(catalog: Path, scoring: Path) -> Registry:
    for path, flag in ((catalog, "--catalog"), (scoring, "--scoring")):
        if not path.is_file():
            raise ScoringError(f"{path} not found: run from the repository root or pass {flag}")
    return load_registry(scoring, load_catalog(catalog))


def _report_scores(observations: list[Observation]) -> None:
    scored = sum(1 for o in observations if o.score is not None)
    unscored = Counter(o.score_note for o in observations if o.score is None)
    by_decision = sum(n for note, n in unscored.items() if str(note).startswith("unscored"))
    print(
        f"scores: {scored} row(s) scored, {by_decision} unscored by decision, "
        f"{sum(unscored.values()) - by_decision} not scored",
        file=sys.stderr,
    )
    for note, count in unscored.most_common():
        if str(note).startswith("not scored") and "identity call" not in str(note):
            print(f"  {count} row(s) {note}", file=sys.stderr)


def _export(
    log_dir: Path,
    output: Path | None,
    tier: str | None,
    dataset: Path | None,
    replace: bool = False,
    legacy_map: Path | None = None,
    catalog: Path = Path("questions/catalog.jsonc"),
    scoring: Path = Path("questions/scoring.jsonc"),
) -> int:
    registry = _load_scoring(catalog, scoring)
    if legacy_map is not None:
        from model_observatory.compat import load_legacy_map

        observations, summary = export_logs(log_dir, legacy_map=load_legacy_map(legacy_map))
    else:
        observations, summary = export_logs(log_dir)
    tier = tier or ("analysis" if dataset else "full")
    observations = [registry.attach(observation) for observation in observations]
    _report_scores(observations)

    if summary.missing_prompt_hashes:
        print(
            f"ERROR: {summary.missing_prompt_hashes} new-schema observation(s) have no "
            "prompt_sha256",
            file=sys.stderr,
        )
    if dataset is not None:
        written = write_dataset(observations, dataset, tier=tier, replace=replace)
        total = sum(path.stat().st_size for path in written)
        print(
            f"{summary.observations} observation(s) from {summary.logs} log(s) -> "
            f"{len(written)} file(s), {total / 1048576:.2f} MB, tier={tier}",
            file=sys.stderr,
        )
        for path in written:
            print(f"  {path} ({path.stat().st_size / 1048576:.2f} MB)", file=sys.stderr)
    elif output is None:
        for observation in observations:
            print(observation.to_json_line(tier))
    else:
        output.unlink(missing_ok=True)
        write_jsonl(observations, output, tier=tier)
        print(
            f"{summary.observations} observation(s) from {summary.logs} log(s) -> "
            f"{output}, tier={tier}",
            file=sys.stderr,
        )
    if summary.missing_raw_payloads:
        print(
            f"warning: {summary.missing_raw_payloads} observation(s) have no raw provider "
            "payload — that log was collected without log_model_api=True, so "
            "system_fingerprint and the provider's verbatim usage block are gone",
            file=sys.stderr,
        )
    if summary.errors:
        print(f"note: {summary.errors} observation(s) recorded an error", file=sys.stderr)
    if summary.failed_logs:
        print(
            f"ERROR: {summary.failed_logs} log(s) did not complete successfully",
            file=sys.stderr,
        )
    if summary.missing_observations:
        print(
            f"ERROR: {summary.missing_observations} observation(s) are missing from "
            "their logs' datasets",
            file=sys.stderr,
        )
    if summary.unexpected_observations:
        print(
            f"ERROR: {summary.unexpected_observations} observation(s) are not in "
            "their logs' datasets",
            file=sys.stderr,
        )
    if summary.duplicate_observations:
        print(
            f"ERROR: {summary.duplicate_observations} duplicate observation(s) found "
            "within the same run and model",
            file=sys.stderr,
        )
    if summary.venice_system_prompt_unset:
        print(
            f"ERROR: {summary.venice_system_prompt_unset} Venice log(s) did not send "
            "venice_parameters.include_venice_system_prompt=false, so Venice prepended "
            "its own system prompt and the rows are not comparable. Re-collect with the "
            "opt-out, or move those logs out of this directory.",
            file=sys.stderr,
        )
    if summary.empty_responses or summary.truncated:
        health: dict[str, list[int]] = {}
        for obs in observations:
            row = health.setdefault(obs.model_label, [0, 0, 0])  # total, empty, truncated
            row[0] += 1
            if obs.error:
                continue
            if not (obs.response or "").strip():
                row[1] += 1
            if obs.stop_reason == "max_tokens":
                row[2] += 1
        headline = "WARNING" if summary.empty_responses else "note"
        print(
            f"{headline}: responses hit the token budget — empty cells are silent holes "
            "in the data (a reasoning model likely spends the whole max_tokens budget "
            "before answering). Raise max_tokens for the affected model(s):",
            file=sys.stderr,
        )
        for label in sorted(health):
            total, empty, truncated = health[label]
            if empty or truncated:
                pct = 100 * empty / total if total else 0
                print(
                    f"  {label:<26} {empty}/{total} ({pct:.0f}%) empty, {truncated} hit max_tokens",
                    file=sys.stderr,
                )
    if not summary.complete:
        print(
            f"ERROR: export is incomplete ({summary.acceptance_errors} acceptance "
            "error(s)); do not treat it as a complete run",
            file=sys.stderr,
        )
        return 1
    return 0


def _hand_template(spec: RunSpec, label: str, output: Path | None) -> int:
    from model_observatory.models import resolve_path

    model = next((m for m in spec.models if m.label == label), None)
    if model is None:
        raise ValueError(f"no model labelled {label!r} in {spec.source}")
    if not model.is_manual:
        raise ValueError(f"model {label!r} is not a hand-collected model")

    samples = spec.samples_for(model)
    target = output or Path(resolve_path(model.transcript or f"hand/{label}.jsonl", spec))
    if target.exists():
        raise ValueError(f"{target} already exists; refusing to overwrite collected data")
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", encoding="utf-8") as handle:
        handle.write(
            "// Hand-collection transcript. One line per observation.\n"
            '// Paste the model\'s answer into "response" and fill in collected_at.\n'
            "// Collect each answer in a FRESH conversation with memory and custom\n"
            "// instructions off, and record whatever version marker the interface shows\n"
            '// in "ui_model_label" — the API arm gets a version string for free and this\n'
            "// arm does not.\n"
            "// question_sha256 pins the question definition and prompt_sha256 pins the\n"
            "// exact rendered prompt: do not edit either.\n"
        )
        if spec.is_catalog:
            selection = load_selection(spec)
            assert selection.catalog is not None
            catalog = selection.catalog
            cells = catalog_expected_cells(catalog, spec.question_ids, samples=samples)
            by_id = {question.id: question for question in catalog.select(spec.question_ids)}
            for question_id, condition, index in cells:
                question = by_id[question_id]
                prompt = question.render(condition, index)
                handle.write(
                    json.dumps(
                        {
                            "model_label": label,
                            "question_id": question_id,
                            "condition": condition,
                            "sample_index": index,
                            "system_prompt": question.system_prompt,
                            "prompt": prompt,
                            "question_sha256": question.sha256,
                            "prompt_sha256": prompt_sha256(question.system_prompt, prompt),
                            "response": "",
                            "collected_at": "",
                            "collected_by": model.collected_by,
                            "ui_model_label": "",
                            "web_ui_url": model.web_ui_url,
                            "notes": "",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        else:
            bank = _load_bank(spec)
            cells = expected_cells(bank, samples=samples, conditions=spec.conditions)
            questions = {question.id: question for question in bank.questions}
            for question_id, condition, index in cells:
                question = questions[question_id]
                handle.write(
                    json.dumps(
                        {
                            "model_label": label,
                            "question_id": question_id,
                            "condition": condition,
                            "sample_index": index,
                            "system_prompt": bank.system_prompt_for(question),
                            "prompt": question.render(
                                condition, index, framings=bank.generic_framings
                            ),
                            "response": "",
                            "collected_at": "",
                            "collected_by": model.collected_by,
                            "ui_model_label": "",
                            "web_ui_url": model.web_ui_url,
                            "notes": "",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    print(f"{len(cells)} cell(s) to collect -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
