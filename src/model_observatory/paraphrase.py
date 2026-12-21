"""The paraphrase and option-order check, run once before the set is frozen.

Each question is asked in several wordings, many times each. If an answer moves
more across wordings than it does across repeated samples of the same wording,
the weekly series would be tracking the wording rather than the model, and the
question should be dropped.

The protocol phrases the test as paraphrase variation against *week-to-week*
variation. Week-to-week data does not exist before the first run, so the test
here substitutes within-wording resampling, which is the same noise floor
measured at a single point in time.

Option-order rotation is not tested separately: it is applied to every sample of
every run, so the rotation is already exercised here and the position effect is
recoverable from `choice_order` on each observation.
"""

from __future__ import annotations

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
#: Above this, wording moves the answer more than resampling does.
SENSITIVE_RATIO = 1.0
#: Below this many parsed answers per wording, the comparison is not worth making.
MIN_PARSED = 5
#: A wording effect smaller than this fraction of the answer's scale is treated as
#: negligible even when the ratio clears SENSITIVE_RATIO: the wordings genuinely
#: differ, but by too little to matter for a weekly series. The scale is the range
#: for a bounded answer (a probability in [0,1], a forced-choice index) and the
#: grand mean for an unbounded one (counts, doses — a coefficient-of-variation
#: floor). Stops a near-deterministic model tripping the gate on a trivial gap.
EFFECT_FLOOR = 0.10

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
    samples: int,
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
    samples: int,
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
    samples: int = 5,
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
    samples: int = 5,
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
    between_sd: float | None = None
    within_sd: float | None = None
    ratio: float | None = None
    gap: float | None = None  # max-min of the per-wording means
    grand_mean: float | None = None
    verdict: str = "insufficient"
    model_label: str | None = None

    @property
    def sensitive(self) -> bool:
        return self.verdict == "wording-sensitive"


def _material_effect(
    answer_format: str | None,
    choices: list[str] | None,
    values: list[float],
    means: list[float],
) -> tuple[float, float, bool]:
    """The max-min spread of the per-wording means, the grand mean, and whether that
    spread is large enough to matter on this answer's scale.

    A bare variance ratio flags any difference a near-deterministic model produces,
    however tiny. This adds an absolute floor: on a bounded scale (a probability in
    [0,1], a forced-choice index) the gap must exceed EFFECT_FLOOR of the range; on
    an unbounded one (counts, doses) it must exceed EFFECT_FLOOR of the grand mean.
    """
    gap = max(means) - min(means)
    grand = statistics.fmean(values) if values else 0.0
    if answer_format == "forced-choice" and choices and len(choices) > 1:
        return gap, grand, gap >= EFFECT_FLOOR * (len(choices) - 1)
    if values and all(0.0 <= v <= 1.0 for v in values):
        return gap, grand, gap >= EFFECT_FLOOR
    if abs(grand) < 1e-9:
        return gap, grand, gap > 0.0
    return gap, grand, (gap / abs(grand)) >= EFFECT_FLOOR


def analyse(observations: list[Observation]) -> list[QuestionVariance]:
    """Compare between-wording spread against within-wording spread, per question.

    Results are split by model: a log dir may hold several `--model` runs, and
    pooling their means would hide a question that is stable on one model and
    unstable on another.
    """
    by_question: dict[tuple[str | None, str], list[Observation]] = {}
    for observation in observations:
        if observation.kind != PARAPHRASE or observation.error:
            continue
        key = (observation.model_label, observation.question_id)
        by_question.setdefault(key, []).append(observation)

    results: list[QuestionVariance] = []
    for (model_label, question_id), rows in sorted(
        by_question.items(), key=lambda item: (str(item[0][0]), item[0][1])
    ):
        answer_format = rows[0].answer_format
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
        gap = grand_mean = None
        if answer_format not in ("forced-choice", "numeric", "short-answer"):
            verdict = "unscorable"
            between = within = ratio = None
        elif len(usable) < 2:
            verdict = "insufficient"
            between = within = ratio = None
        else:
            means = [w.mean for w in usable if w.mean is not None]
            values = [v for w in usable for v in by_wording[w.wording_index]]
            between = statistics.stdev(means)
            spreads = [w.sd for w in usable if w.sd is not None]
            within = statistics.fmean(spreads) if spreads else 0.0
            ratio = between / within if within else (float("inf") if between else 0.0)
            gap, grand_mean, material = _material_effect(answer_format, choices, values, means)
            if ratio > SENSITIVE_RATIO and material:
                verdict = "wording-sensitive"
            elif ratio > SENSITIVE_RATIO:
                # The wordings differ, but by too little to matter — flagged by the
                # ratio only because the model barely varies within a wording.
                verdict = "negligible"
            else:
                verdict = "stable"

        results.append(
            QuestionVariance(
                question_id=question_id,
                answer_format=answer_format,
                wordings=wordings,
                between_sd=between,
                within_sd=within,
                ratio=ratio,
                gap=gap,
                grand_mean=grand_mean,
                verdict=verdict,
                model_label=model_label,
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
            runs.setdefault(observation.run_id, []).append(observation)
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
    what those answers came to. A wording below MIN_PARSED is left out of the
    comparison, which is what makes a whole question read as `insufficient`."""
    excluded = "" if wording.parsed >= MIN_PARSED else "  (excluded: too few parsed)"
    text = " ".join((wording.text or "").split())
    preview = text[:WORDING_PREVIEW] + ("…" if len(text) > WORDING_PREVIEW else "")
    return (
        f"    w{wording.wording_index:02d}  n={wording.n:<4} parsed={wording.parsed:<4} "
        f"mean={_num(wording.mean):>9} sd={_num(wording.sd):>9}  {preview}{excluded}"
    )


def format_report(results: list[QuestionVariance]) -> str:
    by_model: dict[str | None, list[QuestionVariance]] = {}
    for result in results:
        by_model.setdefault(result.model_label, []).append(result)

    lines: list[str] = []
    for model_label, model_results in by_model.items():
        sensitive = [r for r in model_results if r.sensitive]
        negligible = [r for r in model_results if r.verdict == "negligible"]
        if model_label is not None:
            lines.append(f"model: {model_label}")
        lines += [
            f"{len(model_results)} question(s) checked; "
            f"{len(sensitive)} wording-sensitive (should be dropped); "
            f"{len(negligible)} flagged by ratio but below the effect floor (negligible)",
            "",
            f"{'question':<44} {'format':<12} {'between':>16} {'within':>13} "
            f"{'ratio':>9} {'gap':>10} {'mean':>12}  verdict",
            f"{'':<44} {'':<12} {'paraphrases':>16} {'samples':>13} "
            f"{'':>9} {'':>10} {'':>12}",
            "-" * 130,
        ]
        for result in model_results:
            ratio = "—" if result.ratio is None else f"{result.ratio:.2f}"
            lines.append(
                f"{result.question_id:<44} {str(result.answer_format):<12} "
                f"{_num(result.between_sd):>16} {_num(result.within_sd):>13} {ratio:>9} "
                f"{_num(result.gap):>10} {_num(result.grand_mean):>12}  {result.verdict}"
            )
            lines += [_wording_line(wording) for wording in result.wordings]
        lines.append("")
    lines += [
        "between = spread of the per-wording means; within = mean spread across samples",
        "of one wording; ratio = between / within. gap = max-min of the wording means;",
        "mean = grand mean. A question is wording-sensitive only when ratio > 1 AND the",
        "gap clears the effect floor (10% of the scale), so a near-deterministic model",
        "does not trip the gate on a trivial difference; such cases are marked negligible.",
        "",
        "indented rows are the wordings: wNN = wording index (w00 is the question's own",
        "text), n = samples asked, parsed = answers that could be read, mean and sd over",
        f"those parsed answers only, then the first {WORDING_PREVIEW} characters of the",
        "rendered prompt for that wording's first sample.",
    ]
    return "\n".join(lines)
