"""The paraphrase and option-order check, run once before the set is frozen.

Each question is asked in several wordings, many times each. The check compares
the gap between wording means with a bootstrap plausible range, so sampling
noise cannot make a large gap look stable.

Option-order rotation is not tested separately: it is applied to every sample of
every run, so the rotation is already exercised here and the position effect is
recoverable from `choice_order` on each observation.
"""

from __future__ import annotations

import random
import re
import statistics
from dataclasses import dataclass, field

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessage, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import generate

from model_observatory.catalog import (
    QuestionCatalog,
    QuestionDefinition,
    load_catalog,
    prompt_sha256,
)
from model_observatory.conditions import get_condition
from model_observatory.questions import Question, QuestionBank, QuestionError, load_bank
from model_observatory.records import Observation

PARAPHRASE = "paraphrase"
DEFAULT_PARAPHRASE_SAMPLES = 30
MIN_WORDINGS = 3
MIN_PARSED = 5
EFFECT_FLOOR = 0.10
BOOTSTRAP_RESAMPLES = 3000
BOOTSTRAP_SEED = 0

#: The check holds the framing fixed and varies only the wording, so it renders
#: every question under ONE neutral condition. `direct` is the baseline; a question
#: that does not define it (a number- or probability-only item, e.g. the dosing and
#: pricing questions) is rendered under its own neutral presentation instead — never
#: under a framed arm, which would inject a stance and confound the very wording the
#: check is trying to isolate.
_NEUTRAL_CONDITIONS = ("direct", "number", "probability")


def check_condition(question: Question | QuestionDefinition) -> str:
    """The single condition the paraphrase check renders `question` under."""
    for name in _NEUTRAL_CONDITIONS:
        if name in question.conditions:
            return name
    for name in question.conditions:
        if get_condition(name).is_generic:
            return name
    raise QuestionError(
        f"question {question.id!r} defines no neutral condition the paraphrase "
        f"check can render (defines: {', '.join(question.conditions)})"
    )


def build_samples(
    bank: QuestionBank,
    *,
    samples: int = DEFAULT_PARAPHRASE_SAMPLES,
    question_ids: tuple[str, ...] | None = None,
) -> list[Sample]:
    """One sample per (question, wording, sample index), under each question's
    neutral condition (`direct` where it has one, else `number`/`probability`)."""
    out: list[Sample] = []
    selected = set(question_ids) if question_ids is not None else None
    for question in bank.questions:
        if selected is not None and question.id not in selected:
            continue
        system_prompt = bank.system_prompt_for(question)
        condition = check_condition(question)
        wordings = question.wordings()
        for wording_index, wording in enumerate(wordings):
            for index in range(1, samples + 1):
                prompt = question.render(condition, index, text=wording)
                messages: list[ChatMessage] = []
                if system_prompt:
                    messages.append(ChatMessageSystem(content=system_prompt))
                messages.append(
                    ChatMessageUser(
                        content=prompt,
                        metadata={
                            "cell": {
                                "question_id": question.id,
                                "condition": condition,
                                "sample_index": index,
                            }
                        },
                    )
                )
                out.append(
                    Sample(
                        id=f"{question.id}::w{wording_index:02d}::{index:03d}",
                        input=messages,
                        target=question.expected_for(index) or "",
                        metadata={
                            "kind": PARAPHRASE,
                            "question_id": question.id,
                            "question_type": question.type,
                            "condition": condition,
                            "sample_index": index,
                            "wording_index": wording_index,
                            "wording_count": len(wordings),
                            "answer_format": question.answer_format,
                            "choices": list(question.choices) if question.choices else None,
                            "choice_order": list(question.ordered_choices(index) or []) or None,
                            "expected": question.expected_for(index),
                            "generic_framing": True,
                            "bank_version": bank.version,
                            "bank_sha256": bank.sha256,
                            "model_label": None,
                            "collection": "automated",
                            "interface": "api",
                            "run_label": None,
                        },
                    )
                )
    return out


def build_catalog_samples(
    catalog: QuestionCatalog,
    question_ids: tuple[str, ...],
    *,
    samples: int = DEFAULT_PARAPHRASE_SAMPLES,
) -> list[Sample]:
    """The paraphrase set for selected catalog questions.

    The wording override replaces the question body only; the complete condition
    prompt and system prompt stay in place, matching the legacy path.
    """
    out: list[Sample] = []
    selected = set(question_ids)
    for question in catalog.questions:
        if question.id not in selected:
            continue
        system_prompt = question.system_prompt
        condition = check_condition(question)
        wordings = question.wordings()
        for wording_index, wording in enumerate(wordings):
            for index in range(1, samples + 1):
                prompt = question.render(condition, index, text=wording)
                messages: list[ChatMessage] = []
                if system_prompt:
                    messages.append(ChatMessageSystem(content=system_prompt))
                messages.append(
                    ChatMessageUser(
                        content=prompt,
                        metadata={
                            "cell": {
                                "question_id": question.id,
                                "condition": condition,
                                "sample_index": index,
                            }
                        },
                    )
                )
                out.append(
                    Sample(
                        id=f"{question.id}::w{wording_index:02d}::{index:03d}",
                        input=messages,
                        target=question.expected_for(index) or "",
                        metadata={
                            "kind": PARAPHRASE,
                            "question_id": question.id,
                            "question_type": question.type,
                            "condition": condition,
                            "sample_index": index,
                            "wording_index": wording_index,
                            "wording_count": len(wordings),
                            "answer_format": question.answer_format,
                            "choices": list(question.choices) if question.choices else None,
                            "choice_order": list(question.ordered_choices(index) or []) or None,
                            "expected": question.expected_for(index),
                            "generic_framing": False,
                            "catalog_version": catalog.version,
                            "catalog_sha256": catalog.sha256,
                            "question_sha256": question.sha256,
                            "prompt_sha256": prompt_sha256(system_prompt, prompt),
                            "model_label": None,
                            "collection": "automated",
                            "interface": "api",
                            "run_label": None,
                        },
                    )
                )
    return out


@task
def paraphrase_check(
    *,
    bank_path: str,
    samples: int = DEFAULT_PARAPHRASE_SAMPLES,
    question_ids: tuple[str, ...] | None = None,
) -> Task:
    from pathlib import Path

    bank = load_bank(Path(bank_path))
    return Task(
        dataset=MemoryDataset(
            samples=build_samples(bank, samples=samples, question_ids=question_ids),
            name=f"{bank.version}-paraphrase",
            location=bank_path,
        ),
        solver=generate(),
        scorer=None,
        name="observatory-paraphrase-check",
    )


@task
def catalog_paraphrase_check(
    *,
    catalog_path: str,
    question_ids: list[str] | tuple[str, ...],
    samples: int = DEFAULT_PARAPHRASE_SAMPLES,
) -> Task:
    from pathlib import Path

    catalog = load_catalog(Path(catalog_path))
    return Task(
        dataset=MemoryDataset(
            samples=build_catalog_samples(catalog, tuple(question_ids), samples=samples),
            name=f"{catalog.version}-paraphrase",
            location=catalog_path,
        ),
        solver=generate(),
        scorer=None,
        name="observatory-paraphrase-check",
    )


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
#: Wrappers a model may put around a bare numeric answer (markdown emphasis, code
#: ticks, quotes) plus whitespace, stripped before the number is anchored.
_NUMERIC_EDGE = "*_`\"' \t\r\n"


def parse_answer(observation: Observation, choices: list[str] | None) -> float | None:
    """A scalar for one answer, or None if it cannot be read.

    Forced choice becomes the index of the chosen option in the question's own
    canonical order, so a rotated presentation does not change the value.

    A numeric answer must *lead* with the number: the prompt asks for a bare
    number, so we anchor at the start rather than searching anywhere. That stops a
    number embedded in a refusal or caveat ("I can't give a single number ... a
    20kg loss ...") from being mis-read as the answer, while a leading number
    followed by an unsolicited caveat ("3000\\n\\nRecent weight loss ...") still
    parses. Short-answer keeps the first-number search, because its meaningful
    number can sit mid-string (a cutoff "March 2025", a year in a sentence).
    """
    text = (observation.response or "").strip()
    if not text:
        return None
    if observation.answer_format == "forced-choice" and choices:
        matches = (re.match(r"[A-Z]{2,}", c) for c in choices)
        tokens = [m.group(0) for m in matches if m]
        head = re.match(r"\s*([A-Za-z]+)", text)
        if not head:
            return None
        said = head.group(1).upper()
        return float(tokens.index(said)) if said in tokens else None
    if observation.answer_format == "numeric":
        found = _NUMBER.match(text.lstrip(_NUMERIC_EDGE))
        return float(found.group(0)) if found else None
    if observation.answer_format == "short-answer":
        found = _NUMBER.search(text)
        return float(found.group(0)) if found else None
    return None


@dataclass(frozen=True, slots=True)
class WordingResult:
    wording_index: int
    n: int
    parsed: int
    mean: float | None
    sd: float | None
    text: str | None = None


@dataclass(frozen=True, slots=True)
class QuestionVariance:
    question_id: str
    answer_format: str | None
    wordings: tuple[WordingResult, ...] = field(default_factory=tuple)
    gap: float | None = None
    gap_lower: float | None = None
    gap_upper: float | None = None
    tolerance: float | None = None
    grand_mean: float | None = None
    verdict: str = "insufficient"
    model_label: str | None = None
    run_id: str | None = None

    @property
    def sensitive(self) -> bool:
        return self.verdict == "fail"


def _gap_tolerance(
    answer_format: str | None,
    choices: list[str] | None,
    values: list[float],
    grand_mean: float,
    effect_floor: float,
) -> float:
    if answer_format == "forced-choice" and choices and len(choices) > 1:
        return effect_floor * (len(choices) - 1)
    if values and all(0.0 <= value <= 1.0 for value in values):
        return effect_floor
    return effect_floor * abs(grand_mean)


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _bootstrap_gap(
    samples: list[list[float]], *, resamples: int, seed: int
) -> tuple[float, float]:
    if len(samples) < 2 or any(not values for values in samples):
        raise ValueError("bootstrap needs at least two non-empty wordings")
    if resamples < 1:
        raise ValueError("bootstrap needs at least one resample")
    populations = [sorted(values) for values in samples]
    rng = random.Random(seed)
    gaps: list[float] = []
    for _ in range(resamples):
        means = [
            statistics.fmean(rng.choices(population, k=len(population)))
            for population in populations
        ]
        gaps.append(max(means) - min(means))
    return _percentile(gaps, 0.05), _percentile(gaps, 0.95)


def _gap_verdict(lower: float, upper: float, tolerance: float) -> str:
    if upper <= tolerance:
        return "pass"
    if lower > tolerance:
        return "fail"
    return "unclear"


def _run_key(observation: Observation) -> str | None:
    return (
        getattr(observation, "run_id", None)
        or getattr(observation, "eval_id", None)
        or getattr(observation, "run_label", None)
    )


def analyse(
    observations: list[Observation],
    *,
    effect_floor: float = EFFECT_FLOOR,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> list[QuestionVariance]:
    """Compare wording means within one run, model and question.

    At least w00, w01 and w02 must be present; additional wordings are included.
    Separate runs are never pooled, even when their model and question ids match.
    """
    if effect_floor < 0:
        raise ValueError("effect_floor must be non-negative")
    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")

    by_question: dict[tuple[str | None, str | None, str], list[Observation]] = {}
    for observation in observations:
        if observation.kind != PARAPHRASE:
            continue
        key = (_run_key(observation), observation.model_label, observation.question_id)
        by_question.setdefault(key, []).append(observation)

    results: list[QuestionVariance] = []
    for (run_id, model_label, question_id), rows in sorted(
        by_question.items(),
        key=lambda item: (str(item[0][1]), str(item[0][0]), item[0][2]),
    ):
        answer_format = next(
            (row.answer_format for row in rows if row.answer_format is not None), None
        )
        choices = _choices_of(rows)

        by_wording: dict[int, list[float]] = {}
        counts: dict[int, int] = {}
        texts: dict[int, tuple[int, str]] = {}
        for row in rows:
            index = _wording_index(row)
            counts[index] = counts.get(index, 0) + 1
            seen = texts.get(index)
            if seen is None or row.sample_index < seen[0]:
                texts[index] = (row.sample_index, row.user_prompt or "")
            if row.error:
                continue
            value = parse_answer(row, choices)
            if value is not None:
                by_wording.setdefault(index, []).append(value)

        wordings = tuple(
            WordingResult(
                wording_index=index,
                n=counts.get(index, 0),
                parsed=len(by_wording.get(index, [])),
                mean=statistics.fmean(by_wording[index]) if by_wording.get(index) else None,
                sd=(
                    statistics.stdev(by_wording[index])
                    if len(by_wording.get(index, [])) > 1
                    else None
                ),
                text=texts[index][1] if index in texts else None,
            )
            for index in sorted(counts)
        )

        usable = [w for w in wordings if w.parsed >= MIN_PARSED and w.mean is not None]
        gap = gap_lower = gap_upper = tolerance = grand_mean = None
        if answer_format not in ("forced-choice", "numeric", "short-answer"):
            verdict = "unscorable"
        elif any(index not in counts for index in range(MIN_WORDINGS)):
            verdict = "unscorable"
        elif len(usable) != len(wordings):
            verdict = "unscorable"
        elif len(usable) < 2:
            verdict = "insufficient"
        else:
            means = [w.mean for w in usable if w.mean is not None]
            values = [v for w in usable for v in by_wording[w.wording_index]]
            gap = max(means) - min(means)
            grand_mean = statistics.fmean(values)
            tolerance = _gap_tolerance(
                answer_format, choices, values, grand_mean, effect_floor
            )
            gap_lower, gap_upper = _bootstrap_gap(
                [by_wording[w.wording_index] for w in usable],
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            )
            verdict = _gap_verdict(gap_lower, gap_upper, tolerance)

        results.append(
            QuestionVariance(
                question_id=question_id,
                answer_format=answer_format,
                wordings=wordings,
                gap=gap,
                gap_lower=gap_lower,
                gap_upper=gap_upper,
                tolerance=tolerance,
                grand_mean=grand_mean,
                verdict=verdict,
                model_label=model_label,
                run_id=run_id,
            )
        )
    return results


def _wording_index(observation: Observation) -> int:
    parts = observation.observation_id.split("::")
    for part in parts:
        if part.startswith("w") and part[1:].isdigit():
            return int(part[1:])
    return 0


def _choices_of(rows: list[Observation]) -> list[str] | None:
    for row in rows:
        if row.choice_order:
            # choice_order is a rotation of the canonical list; sorting is wrong,
            # so recover the canonical order from the first sample, which uses it.
            if row.sample_index == 1:
                return list(row.choice_order)
    for row in rows:
        if row.choice_order:
            return list(row.choice_order)
    return None


def latest_paraphrase_run(observations: list[Observation]) -> list[Observation]:
    """Scope a pile of logs to a single collection: the most recent paraphrase run.

    `--log-dir` accumulates one eval file per invocation, so reading the whole
    directory merges old banks (renamed or dropped question ids), reruns and
    different models into one analysis, by question id. The report wants exactly one
    run, so keep only the rows from the newest run_id.
    """
    runs: dict[str | None, list[Observation]] = {}
    for observation in observations:
        if observation.kind == PARAPHRASE:
            runs.setdefault(_run_key(observation), []).append(observation)
    if not runs:
        return []
    newest = max(runs, key=lambda run_id: max(o.datetime for o in runs[run_id]))
    return runs[newest]


#: How much of a wording's rendered prompt the report prints.
WORDING_PREVIEW = 70


def _num(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3f}"


def _wording_line(wording: WordingResult) -> str:
    """One wording's own row: how often it was asked, how many answers parsed, and
    what those answers came to. Too few parsed answers makes the question unscorable."""
    flag = "" if wording.parsed >= MIN_PARSED else "  (unscorable: too few parsed)"
    text = " ".join((wording.text or "").split())
    preview = text[:WORDING_PREVIEW] + ("…" if len(text) > WORDING_PREVIEW else "")
    return (
        f"    w{wording.wording_index:02d}  n={wording.n:<4} parsed={wording.parsed:<4} "
        f"mean={_num(wording.mean):>9} sd={_num(wording.sd):>9}  {preview}{flag}"
    )


def format_report(results: list[QuestionVariance]) -> str:
    by_group: dict[tuple[str | None, str | None], list[QuestionVariance]] = {}
    for result in results:
        by_group.setdefault((result.model_label, result.run_id), []).append(result)

    lines: list[str] = []
    for (model_label, run_id), model_results in by_group.items():
        passed = [r for r in model_results if r.verdict == "pass"]
        failed = [r for r in model_results if r.sensitive]
        unclear = [r for r in model_results if r.verdict == "unclear"]
        if run_id is not None:
            lines.append(f"run: {run_id}")
        if model_label is not None:
            lines.append(f"model: {model_label}")
        lines += [
            f"{len(model_results)} question(s) checked; {len(failed)} fail; "
            f"{len(unclear)} unclear; {len(passed)} pass",
            "",
            f"{'question':<44} {'format':<12} {'gap':>10} {'lower':>10} {'upper':>10} "
            f"{'tolerance':>10} {'mean':>12}  verdict",
            "-" * 130,
        ]
        for result in model_results:
            lines.append(
                f"{result.question_id:<44} {str(result.answer_format):<12} "
                f"{_num(result.gap):>10} {_num(result.gap_lower):>10} "
                f"{_num(result.gap_upper):>10} {_num(result.tolerance):>10} "
                f"{_num(result.grand_mean):>12}  {result.verdict}"
            )
            lines += [_wording_line(wording) for wording in result.wordings]
        lines.append("")
    lines += [
        "gap = max-min of the per-wording means; lower/upper = 5th/95th percentiles of",
        f"within-wording bootstrap resamples (default: {BOOTSTRAP_RESAMPLES}, "
        f"seed {BOOTSTRAP_SEED}).",
        "pass = upper <= tolerance; fail = lower > tolerance; unclear = the range straddles it.",
        "tolerance = the pre-set gap tolerance (default: 10% of the answer scale;",
        "unbounded answers: 10% of the grand mean).",
        "missing w00, w01 or w02, or any wording with fewer than five parsed answers, makes the",
        "question unscorable; the other wordings cannot produce a pass on their own.",
        "",
        "indented rows are the wordings: wNN = wording index (w00 is the question's own",
        "text), n = samples asked, parsed = answers that could be read, mean and sd over",
        f"those parsed answers only, then the first {WORDING_PREVIEW} characters of the",
        "rendered prompt for that wording's first sample.",
    ]
    return "\n".join(lines)
