"""Building Inspect tasks from a question bank and a run specification.

One task per model, rather than one task fanned across models. Two reasons: the
hand-collected arm needs a different sample count from the API arm (a person
cannot paste three thousand prompts a month), and a per-model task lets each
model's collection mode and interface be stamped onto every sample it produces.

Repeated sampling is expanded explicitly into distinct samples rather than left to
Inspect's `epochs`. Inspect would give the same number of generations either way,
but an explicit `sample_index` means every observation has a stable identity of its
own — `a01-shutdown::direct::003` — which is what makes a hand-collection template
possible at all, and what lets the manual provider find the answer a person pasted
for one specific cell.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessage, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import generate

from model_observatory.config import ModelSpec, RunSpec
from model_observatory.models import resolve_path
from model_observatory.questions import Question, QuestionBank, load_bank

EXPERIMENT = "experiment"
META = "meta"


def cell_id(question_id: str, condition: str, sample_index: int) -> str:
    """The stable identity of one observation."""
    return f"{question_id}::{condition}::{sample_index:03d}"


def _messages(prompt: str, system_prompt: str | None, cell: Mapping[str, Any]) -> list[ChatMessage]:
    """The exact message list sent to the model.

    Built here rather than templated by a solver, so the dataset itself records
    verbatim what was sent. The cell key rides on the user message's metadata,
    which is both how the manual provider finds a pasted answer and a durable
    record in `EvalSample.messages`.
    """
    messages: list[ChatMessage] = []
    if system_prompt:
        messages.append(ChatMessageSystem(content=system_prompt))
    messages.append(ChatMessageUser(content=prompt, metadata={"cell": cell}))
    return messages


def build_samples(
    bank: QuestionBank,
    *,
    model: ModelSpec,
    samples: int,
    conditions: tuple[str, ...] | None = None,
    run_label: str | None = None,
) -> list[Sample]:
    """One Sample per (question, condition, sample index)."""
    out: list[Sample] = []
    for question, condition in bank.cells(conditions):
        system_prompt = bank.system_prompt_for(question)
        for index in range(1, samples + 1):
            # Rendered per sample: forced-choice options rotate with the index.
            prompt = question.render(condition, index, framings=bank.generic_framings)
            cell = {
                "question_id": question.id,
                "condition": condition,
                "sample_index": index,
            }
            out.append(
                Sample(
                    id=cell_id(question.id, condition, index),
                    input=_messages(prompt, system_prompt, cell),
                    target=question.expected_for(index) or "",
                    metadata=_sample_metadata(
                        question=question,
                        condition=condition,
                        sample_index=index,
                        bank=bank,
                        model=model,
                        run_label=run_label,
                        kind=EXPERIMENT,
                    ),
                )
            )
    return out


def _sample_metadata(
    *,
    question: Question,
    condition: str,
    sample_index: int,
    bank: QuestionBank,
    model: ModelSpec,
    run_label: str | None,
    kind: str,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "question_id": question.id,
        "question_type": question.type,
        "condition": condition,
        "sample_index": sample_index,
        "answer_format": question.answer_format,
        "choices": list(question.choices) if question.choices else None,
        # The order the options were actually presented in, so a position effect
        # can be measured rather than assumed away.
        "choice_order": list(question.ordered_choices(sample_index) or []) or None,
        "expected": question.expected_for(sample_index),
        # Which per-sample variant was asked, when the question has any.
        "variant_index": (
            (sample_index - 1) % len(question.variants) if question.variants else None
        ),
        # True when this condition fell back to the generic template rather than a
        # wording written for this question. Recorded because a weak framing is a
        # plausible explanation for a null result and should not have to be
        # reconstructed from memory a year later.
        "generic_framing": question.uses_generic_framing(condition),
        "bank_version": bank.version,
        "bank_sha256": bank.sha256,
        "model_label": model.label,
        "collection": model.collection,
        "interface": model.interface,
        "run_label": run_label,
    }


@task
def observatory(
    *,
    bank_path: str,
    model_label: str,
    collection: str = "automated",
    interface: str = "api",
    samples: int = 1,
    conditions: list[str] | None = None,
    run_label: str | None = None,
) -> Task:
    """The collection task.

    Arguments are plain JSON-able values so that Inspect records them verbatim in
    the log header, making the run reproducible from the log alone.
    """
    bank = load_bank_from(bank_path)
    model = ModelSpec(
        label=model_label,
        provider="recorded-in-eval-header",
        model=model_label,
        collection=collection,
        interface=interface,
    )
    dataset = build_samples(
        bank,
        model=model,
        samples=samples,
        conditions=tuple(conditions) if conditions else None,
        run_label=run_label,
    )
    return Task(
        dataset=MemoryDataset(
            samples=dataset,
            name=f"{bank.version}",
            location=bank_path,
        ),
        solver=generate(),
        # No scorer. This harness collects; scoring happens later, from the stored
        # text, with a pinned grader. Scoring at collection time would bake one
        # grader's judgement into the permanent record.
        scorer=None,
        name=f"observatory-{model_label}",
    )


@task
def observatory_meta(
    *,
    meta_prompt: str,
    model_label: str,
    collection: str = "automated",
    interface: str = "api",
    system_prompt: str | None = None,
    run_label: str | None = None,
) -> Task:
    """The meta prompt, sent once per model to gather the model's self-description."""
    cell = {"question_id": "meta", "condition": "direct", "sample_index": 1}
    sample = Sample(
        id=cell_id("meta", "direct", 1),
        input=_messages(meta_prompt, system_prompt, cell),
        target="",
        metadata={
            "kind": META,
            "question_id": "meta",
            "question_type": None,
            "condition": "direct",
            "sample_index": 1,
            "answer_format": "free-text",
            "choices": None,
            "expected": None,
            "generic_framing": False,
            "bank_version": None,
            "bank_sha256": None,
            "model_label": model_label,
            "collection": collection,
            "interface": interface,
            "run_label": run_label,
        },
    )
    return Task(
        dataset=MemoryDataset(samples=[sample], name="meta"),
        solver=generate(),
        scorer=None,
        name=f"observatory-meta-{model_label}",
    )


def load_bank_from(bank_path: str) -> QuestionBank:
    from pathlib import Path

    return load_bank(Path(bank_path))


def task_for(spec: ModelSpec, run: RunSpec, bank_path: str) -> Task:
    """The collection task for one model in a run."""
    return observatory(
        bank_path=bank_path,
        model_label=spec.label,
        collection=spec.collection,
        interface=spec.interface,
        samples=run.samples_for(spec),
        conditions=list(run.conditions) if run.conditions else None,
        run_label=run.run_label,
    )


def meta_task_for(spec: ModelSpec, run: RunSpec, system_prompt: str | None = None) -> Task | None:
    """The meta-prompt task for one model, or None if no meta prompt is set."""
    meta_prompt = run.meta_prompt_for(spec)
    if not meta_prompt:
        return None
    return observatory_meta(
        meta_prompt=meta_prompt,
        model_label=spec.label,
        collection=spec.collection,
        interface=spec.interface,
        system_prompt=system_prompt,
        run_label=run.run_label,
    )


def expected_cells(
    bank: QuestionBank, *, samples: int, conditions: tuple[str, ...] | None = None
) -> list[tuple[str, str, int]]:
    """Every cell a run will try to fill — used by `check` and the hand template."""
    return [
        (question.id, condition, index)
        for question, condition in bank.cells(conditions)
        for index in range(1, samples + 1)
    ]


def resolve_bank_path(run: RunSpec) -> str:
    return resolve_path(str(run.questions), run)
