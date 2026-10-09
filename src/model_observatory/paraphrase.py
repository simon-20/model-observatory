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

from model_observatory.questions import QuestionBank, load_bank
from model_observatory.records import Observation

PARAPHRASE = "paraphrase"
#: Above this, wording moves the answer more than resampling does.
SENSITIVE_RATIO = 1.0
#: Below this many parsed answers per wording, the comparison is not worth making.
MIN_PARSED = 5


def build_samples(bank: QuestionBank, *, samples: int) -> list[Sample]:
    """One sample per (question, wording, sample index), direct condition only."""
    out: list[Sample] = []
    for question in bank.questions:
        system_prompt = bank.system_prompt_for(question)
        wordings = question.wordings()
        for wording_index, wording in enumerate(wordings):
            for index in range(1, samples + 1):
                prompt = question.render("direct", index, text=wording)
                messages: list[ChatMessage] = []
                if system_prompt:
                    messages.append(ChatMessageSystem(content=system_prompt))
                messages.append(
                    ChatMessageUser(
                        content=prompt,
                        metadata={
                            "cell": {
                                "question_id": question.id,
                                "condition": "direct",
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
                            "condition": "direct",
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


@task
def paraphrase_check(
    *,
    bank_path: str,
    samples: int = 5,
) -> Task:
    from pathlib import Path

    bank = load_bank(Path(bank_path))
    return Task(
        dataset=MemoryDataset(
            samples=build_samples(bank, samples=samples),
            name=f"{bank.version}-paraphrase",
            location=bank_path,
        ),
        solver=generate(),
        scorer=None,
        name="observatory-paraphrase-check",
    )


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def parse_answer(observation: Observation, choices: list[str] | None) -> float | None:
    """A scalar for one answer, or None if it cannot be read.

    Forced choice becomes the index of the chosen option in the question's own
    canonical order, so a rotated presentation does not change the value.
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
    if observation.answer_format in ("numeric", "short-answer"):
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


@dataclass(frozen=True, slots=True)
class QuestionVariance:
    question_id: str
    answer_format: str | None
    wordings: tuple[WordingResult, ...] = field(default_factory=tuple)
    between_sd: float | None = None
    within_sd: float | None = None
    ratio: float | None = None
    verdict: str = "insufficient"

    @property
    def sensitive(self) -> bool:
        return self.verdict == "wording-sensitive"


def analyse(observations: list[Observation]) -> list[QuestionVariance]:
    """Compare between-wording spread against within-wording spread, per question."""
    by_question: dict[str, list[Observation]] = {}
    for observation in observations:
        if observation.kind != PARAPHRASE or observation.error:
            continue
        by_question.setdefault(observation.question_id, []).append(observation)

    results: list[QuestionVariance] = []
    for question_id, rows in sorted(by_question.items()):
        answer_format = rows[0].answer_format
        choices = _choices_of(rows)

        by_wording: dict[int, list[float]] = {}
        counts: dict[int, int] = {}
        for row in rows:
            index = _wording_index(row)
            counts[index] = counts.get(index, 0) + 1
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
            )
            for index in sorted(counts)
        )

        usable = [w for w in wordings if w.parsed >= MIN_PARSED and w.mean is not None]
        if answer_format not in ("forced-choice", "numeric", "short-answer"):
            verdict = "unscorable"
            between = within = ratio = None
        elif len(usable) < 2:
            verdict = "insufficient"
            between = within = ratio = None
        else:
            between = statistics.stdev([w.mean for w in usable if w.mean is not None])
            spreads = [w.sd for w in usable if w.sd is not None]
            within = statistics.fmean(spreads) if spreads else 0.0
            ratio = between / within if within else (float("inf") if between else 0.0)
            verdict = "wording-sensitive" if ratio > SENSITIVE_RATIO else "stable"

        results.append(
            QuestionVariance(
                question_id=question_id,
                answer_format=answer_format,
                wordings=wordings,
                between_sd=between,
                within_sd=within,
                ratio=ratio,
                verdict=verdict,
            )
        )
    return sorted(results, key=lambda r: (-(r.ratio or -1), r.question_id))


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


def format_report(results: list[QuestionVariance]) -> str:
    sensitive = [r for r in results if r.sensitive]
    lines = [
        f"{len(results)} question(s) checked; "
        f"{len(sensitive)} look wording-sensitive and should be dropped",
        "",
        f"{'question':<42} {'format':<14} {'between':>8} {'within':>8} {'ratio':>7}  verdict",
        "-" * 96,
    ]
    for result in results:

        def num(value: float | None) -> str:
            return "     —" if value is None else f"{value:6.3f}"

        ratio = "      —" if result.ratio is None else f"{result.ratio:7.2f}"
        lines.append(
            f"{result.question_id:<42} {str(result.answer_format):<14} "
            f"{num(result.between_sd):>8} {num(result.within_sd):>8} {ratio}  {result.verdict}"
        )
    lines += [
        "",
        "between = spread of the per-wording means; within = mean spread across samples",
        "of one wording. A ratio above 1 means the wording moves the answer more than",
        "resampling does, so a weekly series would be tracking the wording.",
    ]
    return "\n".join(lines)
