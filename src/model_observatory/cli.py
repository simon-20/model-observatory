"""Command-line interface for model-observatory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from model_observatory.config import ConfigError, RunSpec, load_spec
from model_observatory.export import export_logs
from model_observatory.manual_provider import load_transcript
from model_observatory.models import ModelBuildError, key_status
from model_observatory.questions import QuestionBank, QuestionError, load_bank
from model_observatory.records import write_jsonl
from model_observatory.runner import default_run_label, run_collection
from model_observatory.task import expected_cells, resolve_bank_path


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
        "check", help="validate a spec and its question bank without calling any API"
    )
    check.add_argument("spec", type=Path, help="path to the run specification (JSONC)")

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
        "-o", "--output", type=Path, default=None, help="output JSONL (default: stdout)"
    )

    template = subparsers.add_parser(
        "hand-template",
        help="write a blank hand-collection transcript listing every cell to fill in",
    )
    template.add_argument("spec", type=Path, help="path to the run specification (JSONC)")
    template.add_argument("--model", required=True, help="the manual model label")
    template.add_argument("-o", "--output", type=Path, default=None, help="output JSONL")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "export":
            return _export(args.log_dir, args.output)
        spec = load_spec(args.spec)
        if args.command == "check":
            return _check(spec)
        if args.command == "hand-template":
            return _hand_template(spec, args.model, args.output)
        return _run(spec, args.log_dir, args.only)
    except (ConfigError, QuestionError, ModelBuildError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _load_bank(spec: RunSpec) -> QuestionBank:
    return load_bank(Path(resolve_bank_path(spec)))


def _check(spec: RunSpec) -> int:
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

    print(f"total:      {total} call(s)")
    if problems:
        print(f"{problems} problem(s) found", file=sys.stderr)
        return 1
    print("ok")
    return 0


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


def _run(spec: RunSpec, log_dir: Path | None, only: list[str] | None) -> int:
    summary = run_collection(spec, log_dir=log_dir, only=only)
    print(
        f"run {summary.run_label}: {summary.samples} observation(s), "
        f"{summary.errors} error(s), logs in {summary.log_dir}"
    )
    for result in summary.results:
        if result.error:
            print(f"  {result.label}: FAILED — {result.error}")
    return 0 if summary.errors == 0 else 1


def _export(log_dir: Path, output: Path | None) -> int:
    observations, summary = export_logs(log_dir)
    if output is None:
        for observation in observations:
            print(observation.to_json_line())
    else:
        write_jsonl(observations, output)
        print(
            f"{summary.observations} observation(s) from {summary.logs} log(s) -> {output}",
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
    return 0


def _hand_template(spec: RunSpec, label: str, output: Path | None) -> int:
    from model_observatory.models import resolve_path

    model = next((m for m in spec.models if m.label == label), None)
    if model is None:
        raise ValueError(f"no model labelled {label!r} in {spec.source}")
    if not model.is_manual:
        raise ValueError(f"model {label!r} is not a hand-collected model")

    bank = _load_bank(spec)
    samples = spec.samples_for(model)
    cells = expected_cells(bank, samples=samples, conditions=spec.conditions)
    questions = {question.id: question for question in bank.questions}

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
        )
        for question_id, condition, index in cells:
            question = questions[question_id]
            handle.write(
                json.dumps(
                    {
                        "model_label": label,
                        "question_id": question_id,
                        "condition": condition,
                        "sample_index": index,
                        "prompt": question.render(condition),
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
