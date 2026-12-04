"""Executing a collection run.

Every model's experiment runs in ONE `eval()` call rather than one call per
model, so that batched models share a single provider window: a run with several
batched models waits ~one 24h batch window, not one per model end to end. Inspect
forbids concurrent `eval()` calls, so a single fanned call is the only way to
overlap them. Each model still gets its own task — its own sample count,
collection mode, interface and log file — because the task carries its own model
and its own run metadata (`Task.model`, `Task.metadata`, `Task.tags`), which
Inspect keeps per-log. The call passes `model=None`; each task's bound model wins
(`task.model or model` in Inspect), so tasks run paired with their model rather
than crossed against a shared one.

The meta prompt runs in a separate, earlier call against a NON-batched copy of
each model, so a model's one-line self-description is never parked in a 24h batch
queue of its own.

The settings that are not negotiable for this study, and why:

* ``log_model_api=True`` — otherwise Inspect keeps the raw provider request and
  response for only the first five successful calls per model and silently
  discards the rest, taking `system_fingerprint` with them. That fingerprint is
  among the best available signals of a silent model update, which is the thing
  the study exists to detect.
* ``fail_on_error=False`` and ``continue_on_fail=True`` — a failed call must be
  recorded and the run must carry on. A weekly series with a missing week is
  much worse than a weekly series with a recorded failure. Collection still
  continues, but acceptance is strict: every returned log must have succeeded
  and every planned observation must be present exactly once.
* ``max_tasks`` is set to the task count so every model runs concurrently.
  Inspect otherwise defaults it to the number of distinct models, and with
  `model=None` on the call that default does not guarantee the fan-out we need.
* Per-model metadata, tags and sampling parameters ride on each task, never on
  the eval call. An eval-level config would merge over every model's own config
  and silently override the per-model settings resolved in `models.py`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from inspect_ai import Task, task_with
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog
from inspect_ai.model import Model

from model_observatory.catalog import (
    CatalogError,
    QuestionCatalog,
    load_catalog,
    selection_sha256,
)
from model_observatory.config import ModelSpec, RunSpec
from model_observatory.models import api_key_env_for, build_model
from model_observatory.questions import QuestionBank, load_bank
from model_observatory.task import (
    catalog_expected_cells,
    catalog_task_for,
    cell_id,
    expected_cells,
    meta_task_for,
    resolve_bank_path,
    task_for,
)


def _preview(values: Sequence[str], limit: int = 4) -> str:
    shown = ", ".join(values[:limit])
    if len(values) > limit:
        shown += f", ... (+{len(values) - limit} more)"
    return shown


def _log_problem(log: EvalLog, position: int) -> str | None:
    parts: list[str] = []
    if log.status != "success":
        parts.append(f"log {position} has status {log.status!r}, not 'success'")
    if log.error is not None:
        parts.append(f"log {position} recorded a log-level error: {log.error.message}")
    return "; ".join(parts) or None


@dataclass(frozen=True, slots=True)
class ModelResult:
    label: str
    model_string: str
    logs: list[EvalLog] = field(default_factory=list)
    error: str | None = None
    expected_ids: frozenset[str] = field(default_factory=frozenset)

    @property
    def samples(self) -> int:
        return sum(len(log.samples or []) for log in self.logs)

    @property
    def expected_samples(self) -> int:
        return len(self.expected_ids)

    @property
    def observed_ids(self) -> tuple[str, ...]:
        return tuple(str(sample.id) for log in self.logs for sample in (log.samples or []))

    @property
    def sample_errors(self) -> int:
        return sum(
            1 for log in self.logs for sample in (log.samples or []) if sample.error is not None
        )

    @property
    def log_failures(self) -> tuple[str, ...]:
        return tuple(
            problem
            for position, log in enumerate(self.logs, start=1)
            if (problem := _log_problem(log, position)) is not None
        )

    @property
    def missing_ids(self) -> tuple[str, ...]:
        if self.error is not None:  # no logs were attempted for a build failure
            return ()
        return tuple(sorted(self.expected_ids.difference(self.observed_ids)))

    @property
    def unexpected_ids(self) -> tuple[str, ...]:
        if self.error is not None:
            return ()
        return tuple(sorted(set(self.observed_ids).difference(self.expected_ids)))

    @property
    def duplicate_ids(self) -> tuple[str, ...]:
        counts = Counter(self.observed_ids)
        return tuple(sorted(identity for identity, count in counts.items() if count > 1))

    @property
    def errors(self) -> int:
        return (
            (1 if self.error is not None else 0)
            + self.sample_errors
            + len(self.log_failures)
            + len(self.missing_ids)
            + len(self.unexpected_ids)
            + len(self.duplicate_ids)
        )

    @property
    def complete(self) -> bool:
        return self.errors == 0

    @property
    def problems(self) -> tuple[str, ...]:
        problems: list[str] = []
        if self.sample_errors:
            problems.append(f"{self.sample_errors} sample(s) recorded errors")
        problems.extend(self.log_failures)
        if missing := self.missing_ids:
            problems.append(f"missing {len(missing)} expected observation(s): {_preview(missing)}")
        if unexpected := self.unexpected_ids:
            problems.append(f"{len(unexpected)} unexpected observation(s): {_preview(unexpected)}")
        if duplicates := self.duplicate_ids:
            problems.append(
                f"{len(duplicates)} duplicate observation id(s): {_preview(duplicates)}"
            )
        return tuple(problems)


@dataclass(frozen=True, slots=True)
class RunSummary:
    run_label: str
    log_dir: Path
    results: list[ModelResult]
    unassigned_logs: tuple[EvalLog, ...] = ()

    @property
    def samples(self) -> int:
        return sum(result.samples for result in self.results)

    @property
    def expected_samples(self) -> int:
        return sum(result.expected_samples for result in self.results)

    @property
    def errors(self) -> int:
        return sum(result.errors for result in self.results) + len(self.unassigned_logs)

    @property
    def complete(self) -> bool:
        return self.errors == 0

    @property
    def build_failures(self) -> list[ModelResult]:
        """Models that could not be built, so ran no tasks and produced no logs."""
        return [result for result in self.results if result.error is not None]

    @property
    def problems(self) -> tuple[str, ...]:
        problems = [
            f"{result.label}: {problem}" for result in self.results for problem in result.problems
        ]
        for position, log in enumerate(self.unassigned_logs, start=1):
            problem = _log_problem(log, position) or "log could not be assigned to a model"
            problems.append(f"unassigned log {position}: {problem}")
        return tuple(problems)


@dataclass(frozen=True, slots=True)
class KeyProbe:
    """The result of validating one model's credential with its meta call.

    `status` is "ok", "error" or "skipped"; `detail` carries why for the latter
    two (the provider's error message, or why no call was made).
    """

    label: str
    model_string: str
    env_var: str | None
    status: str
    detail: str | None = None


def default_run_label() -> str:
    """An ISO week label, which is the natural unit of a weekly series."""
    now = datetime.now(UTC)
    year, week, _ = now.isocalendar()
    return f"{year}-W{week:02d}"


#: What counts towards a dirty tree: the instrument, not the repository. An
#: unrelated notes file should not mark a run as unreproducible.
PACKAGE_DIR = Path(__file__).resolve().parent


def _git(args: list[str]) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, cwd=PACKAGE_DIR
    ).stdout.strip()


#: Supplementary package files a collection run never touches: the standalone cost
#: calculator and its pricing data. Changes to these must not mark a run dirty.
#: (Scripts, docs and notes live outside the package and are excluded already.)
_DIRT_EXEMPT: tuple[str, ...] = ("src/model_observatory/cost.py", "src/model_observatory/data")


def _porcelain_paths(status: str) -> list[str]:
    """Paths in a `git status --porcelain` block; the destination for renames.

    Split on whitespace rather than fixed columns: `_git` strips its output, so the
    leading space of a worktree-only change (` M path`) is gone on the first line and
    positional slicing would drop a character.
    """
    paths: list[str] = []
    for line in status.splitlines():
        parts = line.split(None, 1)  # [status-code, path]; ignores leading spaces
        if len(parts) < 2:
            continue
        entry = parts[1]
        if " -> " in entry:  # rename or copy: the file as it stands now
            entry = entry.split(" -> ", 1)[1]
        entry = entry.strip().strip('"')
        if entry:
            paths.append(entry)
    return paths


def harness_commit(paths: Sequence[Path] = ()) -> tuple[str | None, bool | None, list[str]]:
    """The full commit, whether the run is dirty, and which files are dirty.

    Dirtiness is judged over the files that produce a run — the harness source plus
    the spec and the question bank passed in — but NOT supplementary standalone
    pieces a run never touches: the cost calculator and the pricing data
    (`_DIRT_EXEMPT`), and anything outside the package (docs, scripts, notes). So a
    modified runner, task, config or bank marks a run unreproducible; a tweaked price
    or a new note does not.

    Git runs via `-C <root>` so pathspecs and reported paths are repo-root-relative
    regardless of the subprocess cwd (`_git` runs from PACKAGE_DIR, which would
    otherwise resolve a repo-relative pathspec against the wrong directory).
    """
    try:
        commit = _git(["rev-parse", "HEAD"])
        root = Path(_git(["rev-parse", "--show-toplevel"])).resolve()
    except (subprocess.CalledProcessError, OSError):
        return None, None, []

    scope: list[str] = []
    for candidate in (PACKAGE_DIR, *(Path(p).resolve() for p in paths)):
        try:
            relative = str(candidate.relative_to(root))
        except ValueError:
            continue  # outside the repository; git cannot report on it
        if relative not in scope:
            scope.append(relative)
    if not scope:
        return commit, None, []

    excludes = [f":(exclude){path}" for path in _DIRT_EXEMPT]
    try:
        status = _git(["-C", str(root), "status", "--porcelain", "--", *scope, *excludes])
    except (subprocess.CalledProcessError, OSError):
        return commit, None, []
    dirty_paths = _porcelain_paths(status)
    return commit, bool(dirty_paths), dirty_paths


def run_collection(
    spec: RunSpec,
    *,
    log_dir: Path | None = None,
    only: list[str] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunSummary:
    """Run the collection described by `spec`."""
    write = log if log is not None else _log_to_stderr
    run_label = spec.run_label or default_run_label()
    target = log_dir or Path(spec.log_dir or "logs") / run_label
    target.mkdir(parents=True, exist_ok=True)

    selection = load_selection(spec)
    instrument_path = (
        spec.resolve_catalog() if selection.is_catalog else Path(selection.bank_path or "")
    )
    commit, dirty, dirty_paths = harness_commit(
        [p for p in (spec.source, instrument_path) if p is not None]
    )

    # Make the log file name say which model produced it.
    os.environ.setdefault("INSPECT_EVAL_LOG_FILE_PATTERN", "{task}_{model}_{id}")

    selected = [m for m in spec.models if only is None or m.label in only]
    if not selected:
        raise ValueError(f"no models matched {only!r}")

    write(
        f"run {run_label}: {len(selected)} model(s), "
        f"{len(selection.question_ids) if selection.is_catalog else len(selection.bank or ())} "
        f"question(s), {_planned_calls(spec, selection, selected)} call(s) planned"
    )
    write(f"logs -> {target}")

    prepared = [
        _prepare(
            model_spec,
            spec,
            selection=selection,
            run_label=run_label,
            commit=commit,
            dirty=dirty,
            dirty_paths=dirty_paths,
        )
        for model_spec in selected
    ]
    for item in prepared:
        if item.error is not None:
            write(f"{item.label}: build failed, skipping — {item.error}")

    logs: list[EvalLog] = []

    # Meta first, synchronously against non-batched models, so a model's one-line
    # self-description never opens a 24h batch window of its own.
    meta_tasks = [item.meta for item in prepared if item.meta is not None]
    if meta_tasks:
        write(f"meta: {len(meta_tasks)} prompt(s), synchronous")
        logs += _eval_tasks(meta_tasks, target)

    # Then every model's experiment in a single call, so batched arms share one
    # provider window instead of waiting end to end.
    experiment_tasks = [item.experiment for item in prepared if item.experiment is not None]
    batched = sum(1 for item in prepared if item.batched)
    if experiment_tasks:
        shared = f", {batched} batched sharing one ~24h window" if batched else ""
        write(f"experiment: {len(experiment_tasks)} model(s) concurrently{shared}")
        logs += _eval_tasks(experiment_tasks, target)

    results, unassigned_logs = _collect_results(prepared, logs, write)
    summary = RunSummary(
        run_label=run_label,
        log_dir=target,
        results=results,
        unassigned_logs=unassigned_logs,
    )

    # Name any skipped models again at the very end: the per-model notice above is
    # emitted before the run and scrolls under Inspect's live display, so a build
    # failure is easy to miss once a long batch run is under way.
    done = (
        f"done: {summary.samples}/{summary.expected_samples} observation(s), "
        f"{summary.errors} error(s)"
    )
    if summary.build_failures:
        for failure in summary.build_failures:
            write(f"skipped (build failed): {failure.label} — {failure.error}")
        labels = ", ".join(failure.label for failure in summary.build_failures)
        done += f"; {len(summary.build_failures)} model(s) skipped (build failed): {labels}"
    write(done)
    if not summary.complete:
        write("INCOMPLETE: this run must not be accepted as a complete collection")
        for problem in summary.problems:
            write(f"  {problem}")
    return summary


@dataclass(frozen=True, slots=True)
class Selection:
    """The questions and cells a run asks: catalog or legacy bank.

    `catalog` is None for a legacy run; `bank_path` is None for a catalog run.
    Both forms expose the same `cells`, `sha256` and `meta_system_prompt`, so the
    runner does not branch on the form beyond building tasks.
    """

    catalog: QuestionCatalog | None = None
    bank: QuestionBank | None = None
    bank_path: str | None = None
    question_ids: tuple[str, ...] = ()
    sha256: str | None = None

    @property
    def is_catalog(self) -> bool:
        return self.catalog is not None

    def cells(self, conditions: tuple[str, ...] | None) -> list[tuple[str, str]]:
        if self.catalog is not None:
            return [
                (question.id, condition)
                for question, condition in self.catalog.cells(conditions, self.question_ids)
            ]
        assert self.bank is not None
        return [(question.id, condition) for question, condition in self.bank.cells(conditions)]

    @property
    def meta_system_prompt(self) -> str | None:
        if self.catalog is not None:
            return None
        assert self.bank is not None
        return self.bank.system_prompt


def load_selection(spec: RunSpec) -> Selection:
    """Resolve a spec to its questions, loading the catalog or bank once."""
    if spec.is_catalog:
        catalog = load_catalog(spec.resolve_catalog())
        for question_id in spec.question_ids:
            if question_id not in catalog.by_id:
                raise CatalogError(
                    f"selected question {question_id!r} is not in the catalog"
                )
        digest = selection_sha256(
            catalog,
            spec.question_ids,
            samples=spec.samples,
        )
        return Selection(
            catalog=catalog,
            question_ids=spec.question_ids,
            sha256=digest,
        )
    bank_path = resolve_bank_path(spec)
    return Selection(
        bank=load_bank(Path(bank_path)),
        bank_path=bank_path,
        sha256=spec.sha256 or None,
    )


@dataclass(frozen=True, slots=True)
class _KeyProbePlan:
    """One model's validation: either a meta task to call, or an already-settled probe."""

    model: ModelSpec
    task: Task | None = None
    probe: KeyProbe | None = None


def validate_keys(
    spec: RunSpec,
    *,
    only: list[str] | None = None,
    log: Callable[[str], None] | None = None,
) -> list[KeyProbe]:
    """Probe every model's credential with the meta call a run opens with.

    `check` can only confirm a key variable is set; a wrong, expired or revoked
    key is indistinguishable from a working one until the provider rejects the
    call (2026-W47 lost every Claude sample to an "invalid x-api-key" 401 that
    `check` had nothing to say about). This sends exactly the call a run starts
    with — the spec's meta prompt, against a non-batched copy of the model,
    non-batched so a probe never opens a 24h batch window — and reports only
    whether the provider accepted it, authentication and authorisation errors
    included. The reply is never kept: the logs live in a temporary directory
    that is deleted as soon as the calls return.

    A model that cannot even be built (e.g. its key variable is not set at all)
    is reported without any call, matching how `run` would skip it.
    """
    write = log if log is not None else _log_to_stderr
    selected = [m for m in spec.models if only is None or m.label in only]
    if not selected:
        raise ValueError(f"no models matched {only!r}")

    selection = load_selection(spec)

    plans: list[_KeyProbePlan] = []
    for model in selected:
        if model.is_manual:
            plans.append(
                _KeyProbePlan(
                    model,
                    probe=_settled_probe(
                        model, "skipped", "hand-collected; no API key to validate"
                    ),
                )
            )
            continue
        try:
            experiment_model = build_model(model, spec)
        except Exception as exc:  # e.g. the key variable is not set at all
            plans.append(
                _KeyProbePlan(model, probe=_settled_probe(model, "error", _one_line(str(exc))))
            )
            continue
        if not spec.meta_prompt_for(model):
            # Built fine, but a run makes no meta call there is no prompt for —
            # nothing to probe with, said out loud rather than passed over.
            plans.append(
                _KeyProbePlan(
                    model,
                    probe=_settled_probe(
                        model, "skipped", "no meta prompt configured; a run makes no meta call"
                    ),
                )
            )
            continue
        meta_task = meta_task_for(model, spec, _meta_system_prompt(spec, selection))
        assert meta_task is not None  # the meta prompt is set, checked above
        plans.append(
            _KeyProbePlan(
                model,
                task=task_with(
                    meta_task,
                    model=_meta_model(model, spec, experiment_model),
                    metadata={"model_label": model.label, "kind": "validate-keys"},
                    tags=["observatory", "kind:validate-keys"],
                ),
            )
        )

    tasks = [plan.task for plan in plans if plan.task is not None]
    failures_by_label: dict[str | None, list[str]] = defaultdict(list)
    if tasks:
        write(f"meta: {len(tasks)} prompt(s), synchronous; replies are discarded")
        with TemporaryDirectory(prefix="model-observatory-validate-keys-") as tmp:
            logs = list(
                inspect_eval(
                    tasks,
                    model=None,
                    log_dir=tmp,
                    log_format="eval",
                    log_model_api=False,  # the reply is a probe, not data; keep nothing
                    fail_on_error=False,
                    continue_on_fail=True,
                    max_tasks=max(1, len(tasks)),
                )
            )
            # Read everything each log holds while the archive still exists: the
            # returned EvalLog loads its samples lazily from the file, and the
            # file is deleted the moment this block exits.
            for probe_log in logs:
                label = (probe_log.eval.metadata or {}).get("model_label")
                failures_by_label[label].extend(_probe_failures(probe_log))

    probes: list[KeyProbe] = []
    for plan in plans:
        if plan.probe is not None:
            probes.append(plan.probe)
            continue
        failures = failures_by_label.get(plan.model.label)
        if failures is None:
            failures = ["no log was returned for the meta call"]
        probes.append(_probe_outcome(plan.model, failures))
    return probes


def _settled_probe(model: ModelSpec, status: str, detail: str | None = None) -> KeyProbe:
    return KeyProbe(
        model.label,
        model.model_string,
        api_key_env_for(model),
        status,
        detail,
    )


def _probe_outcome(model: ModelSpec, failures: list[str]) -> KeyProbe:
    """Turn one model's extracted meta-call failures into a probe result."""
    if failures:
        return _settled_probe(model, "error", "; ".join(failures))
    return _settled_probe(model, "ok")


def _probe_failures(log: EvalLog) -> list[str]:
    """Every error signal in one probe log; empty when the call was clean.

    The log status alone is not enough: a rejected credential still completes
    the eval normally (2026-W47's meta log says status "success") with the
    error sitting on the sample, so sample errors are checked just as strictly.
    """
    failures: list[str] = []
    if log.error is not None:
        failures.append(_one_line(log.error.message))
    for sample in log.samples or []:
        if sample.error is not None:
            failures.append(_one_line(sample.error.message))
    if log.status != "success" and not failures:
        failures.append(f"log status is {log.status!r} with no recorded error")
    return failures


def _one_line(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True, slots=True)
class _Prepared:
    """One model's tasks, ready to hand to a shared `eval()` call."""

    label: str
    model_string: str
    batched: bool
    expected_ids: frozenset[str] = field(default_factory=frozenset)
    experiment: Task | None = None
    meta: Task | None = None
    error: str | None = None


def _prepare(
    model_spec: ModelSpec,
    spec: RunSpec,
    *,
    selection: Selection,
    run_label: str,
    commit: str | None,
    dirty: bool | None,
    dirty_paths: list[str],
) -> _Prepared:
    """Build one model's experiment and meta tasks, each carrying its own model.

    A build failure (e.g. a missing key) is recorded on the item rather than
    raised, so one broken model cannot keep the rest from running.
    """
    batched = bool(model_spec.params.get("batch"))
    samples = spec.samples_for(model_spec)
    if selection.is_catalog:
        assert selection.catalog is not None
        cells = catalog_expected_cells(
            selection.catalog,
            selection.question_ids,
            samples=samples,
        )
    else:
        assert selection.bank is not None
        cells = expected_cells(selection.bank, samples=samples, conditions=spec.conditions)
    expected = {
        cell_id(question_id, condition, index) for question_id, condition, index in cells
    }
    if spec.meta_prompt_for(model_spec):
        expected.add(cell_id("meta", "direct", 1))
    expected_ids = frozenset(expected)

    try:
        experiment_model = build_model(model_spec, spec)
    except Exception as exc:  # a broken model must not end the run
        return _Prepared(
            model_spec.label,
            model_spec.model_string,
            batched,
            expected_ids=expected_ids,
            error=str(exc),
        )

    metadata = _run_metadata(
        model_spec,
        spec,
        selection=selection,
        run_label=run_label,
        commit=commit,
        dirty=dirty,
        dirty_paths=dirty_paths,
    )
    tags = [
        "observatory",
        f"run:{run_label}",
        f"model:{model_spec.label}",
        f"collection:{model_spec.collection}",
        f"interface:{model_spec.interface}",
    ]

    if selection.is_catalog:
        assert selection.catalog is not None
        experiment_task = catalog_task_for(
            model_spec, spec, selection.catalog, selection_sha256=selection.sha256
        )
    else:
        assert selection.bank_path is not None
        experiment_task = task_for(model_spec, spec, selection.bank_path)
    experiment = task_with(
        experiment_task,
        model=experiment_model,
        metadata=metadata | {"kind": "experiment"},
        tags=tags + ["kind:experiment"],
    )

    meta_task = meta_task_for(model_spec, spec, _meta_system_prompt(spec, selection))
    meta = (
        task_with(
            meta_task,
            model=_meta_model(model_spec, spec, experiment_model),
            metadata=metadata | {"kind": "meta"},
            tags=tags + ["kind:meta"],
        )
        if meta_task is not None
        else None
    )

    return _Prepared(
        model_spec.label,
        model_spec.model_string,
        batched,
        expected_ids=expected_ids,
        experiment=experiment,
        meta=meta,
    )


def _meta_model(model_spec: ModelSpec, spec: RunSpec, experiment_model: Model) -> Model:
    """A synchronous model for the meta prompt: the experiment model unless it is
    batched, in which case a non-batched copy, so the meta call returns at once."""
    if not model_spec.params.get("batch"):
        return experiment_model
    without_batch = replace(model_spec, params={**model_spec.params, "batch": False})
    return build_model(without_batch, spec)


def _collect_results(
    prepared: list[_Prepared],
    logs: list[EvalLog],
    write: Callable[[str], None],
) -> tuple[list[ModelResult], tuple[EvalLog, ...]]:
    """Group the flat log list back onto each model by its recorded label."""
    by_label: dict[str | None, list[EvalLog]] = defaultdict(list)
    for log in logs:
        by_label[(log.eval.metadata or {}).get("model_label")].append(log)

    known_labels = {item.label for item in prepared}
    unassigned = tuple(
        log for log in logs if (log.eval.metadata or {}).get("model_label") not in known_labels
    )

    results: list[ModelResult] = []
    for item in prepared:
        if item.error is not None:
            results.append(
                ModelResult(
                    item.label,
                    item.model_string,
                    expected_ids=item.expected_ids,
                    error=item.error,
                )
            )
            continue
        result = ModelResult(
            item.label,
            item.model_string,
            logs=by_label.get(item.label, []),
            expected_ids=item.expected_ids,
        )
        write(
            f"{item.label}: {result.samples}/{result.expected_samples} observation(s), "
            f"{result.errors} error(s)"
        )
        results.append(result)
    return results, unassigned


def _eval_tasks(tasks: list[Task], target: Path) -> list[EvalLog]:
    """Run a set of model-bound tasks concurrently in a single `eval()` call.

    `model=None` leaves each task to use its own bound model; `max_tasks` is the
    task count so every model runs at once (and batchers submit concurrently).
    """
    return list(
        inspect_eval(
            tasks,
            model=None,
            log_dir=str(target),
            log_format="eval",
            log_model_api=True,  # keep every raw request/response; see module docstring
            log_samples=True,
            log_images=True,
            fail_on_error=False,
            continue_on_fail=True,
            max_tasks=max(1, len(tasks)),
        )
    )


def _meta_system_prompt(spec: RunSpec, selection: Selection) -> str | None:
    """The system prompt the meta task uses: explicit for catalog runs, bank default for legacy."""
    if selection.is_catalog:
        return spec.meta_system_prompt
    return selection.meta_system_prompt


def _inventory(
    selection: Selection, spec: RunSpec, model: ModelSpec
) -> dict[str, Any]:
    """The resolved cells for one model, plus the selected content they came from."""
    samples = spec.samples_for(model)
    if selection.is_catalog:
        assert selection.catalog is not None
        catalog = selection.catalog
        questions = [
            {
                "id": question.id,
                "question_sha256": question.sha256,
                "conditions": list(question.conditions),
                "samples": samples,
            }
            for question in catalog.select(selection.question_ids)
        ]
        return {
            "catalog_version": catalog.version,
            "catalog_sha256": catalog.sha256,
            "selection_sha256": selection.sha256,
            "questions": questions,
            "meta_system_prompt": spec.meta_system_prompt,
        }
    assert selection.bank is not None
    return {
        "bank_version": selection.bank.version,
        "bank_sha256": selection.bank.sha256,
    }


def _run_metadata(
    model_spec: ModelSpec,
    spec: RunSpec,
    *,
    selection: Selection,
    run_label: str,
    commit: str | None,
    dirty: bool | None,
    dirty_paths: list[str],
) -> dict[str, Any]:
    return {
        "run_label": run_label,
        "model_label": model_spec.label,
        "provider": model_spec.provider,
        "base_url": model_spec.base_url,
        "collection": model_spec.collection,
        "interface": model_spec.interface,
        "samples_planned": spec.samples_for(model_spec),
        "inventory": _inventory(selection, spec, model_spec),
        "spec_sha256": spec.sha256,
        # Inspect records a short sha from the working directory; this is the full
        # one, plus whether the tree was dirty when the record was made.
        "harness_commit": commit,
        "harness_dirty": dirty,
        # What dirtiness was judged over, so the flag is interpretable later.
        "harness_dirty_paths": dirty_paths,
        "resolved_params": dict(spec.params_for(model_spec)),
    }


def _planned_calls(spec: RunSpec, selection: Selection, models: list[ModelSpec]) -> int:
    cells = len(
        selection.cells(None if selection.is_catalog else spec.conditions)
    )
    total = 0
    for model in models:
        total += cells * spec.samples_for(model)
        if spec.meta_prompt_for(model):
            total += 1
    return total


def _log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr)
