"""Executing a collection run.

One `eval()` call per model, rather than one call fanned across models, because
each model may have its own sample count and its own collection mode. That also
means one log file per model per run, which is what makes a weekly directory
readable.

The settings that are not negotiable for this study, and why:

* ``log_model_api=True`` — otherwise Inspect keeps the raw provider request and
  response for only the first five successful calls per model and silently
  discards the rest, taking `system_fingerprint` with them. That fingerprint is
  among the best available signals of a silent model update, which is the thing
  the study exists to detect.
* ``fail_on_error=False`` and ``continue_on_fail=True`` — a failed call must be
  recorded and the run must carry on. A weekly series with a missing week is
  much worse than a weekly series with a recorded failure.
* Sampling parameters are never passed here. Inspect merges an eval-level config
  over each model's own config, so passing them at this level would silently
  override the per-model settings resolved in `models.py`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog
from inspect_ai.model import Model

from model_observatory.config import ModelSpec, RunSpec
from model_observatory.models import build_model
from model_observatory.questions import QuestionBank, load_bank
from model_observatory.task import meta_task_for, resolve_bank_path, task_for


@dataclass(frozen=True, slots=True)
class ModelResult:
    label: str
    model_string: str
    logs: list[EvalLog] = field(default_factory=list)
    error: str | None = None

    @property
    def samples(self) -> int:
        return sum(len(log.samples or []) for log in self.logs)

    @property
    def errors(self) -> int:
        return sum(
            1 for log in self.logs for sample in (log.samples or []) if sample.error is not None
        )


@dataclass(frozen=True, slots=True)
class RunSummary:
    run_label: str
    log_dir: Path
    results: list[ModelResult]

    @property
    def samples(self) -> int:
        return sum(result.samples for result in self.results)

    @property
    def errors(self) -> int:
        return sum(result.errors for result in self.results) + sum(
            1 for result in self.results if result.error
        )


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

    bank_path = resolve_bank_path(spec)
    bank = load_bank(Path(bank_path))
    commit, dirty, dirty_paths = harness_commit(
        [p for p in (spec.source, Path(bank_path)) if p is not None]
    )

    # Make the log file name say which model produced it.
    os.environ.setdefault("INSPECT_EVAL_LOG_FILE_PATTERN", "{task}_{model}_{id}")

    selected = [m for m in spec.models if only is None or m.label in only]
    if not selected:
        raise ValueError(f"no models matched {only!r}")

    write(
        f"run {run_label}: {len(selected)} model(s), {len(bank)} question(s), "
        f"{_planned_calls(spec, bank, selected)} call(s) planned"
    )
    write(f"logs -> {target}")

    results: list[ModelResult] = []
    for index, model_spec in enumerate(selected, start=1):
        prefix = f"[{index}/{len(selected)}] {model_spec.label}"
        try:
            results.append(
                _run_one(
                    model_spec,
                    spec,
                    bank=bank,
                    bank_path=bank_path,
                    target=target,
                    run_label=run_label,
                    commit=commit,
                    dirty=dirty,
                    dirty_paths=dirty_paths,
                    write=write,
                    prefix=prefix,
                )
            )
        except Exception as exc:  # a broken model must not end the run
            write(f"{prefix}: FAILED: {exc}")
            results.append(
                ModelResult(
                    label=model_spec.label,
                    model_string=model_spec.model_string,
                    error=str(exc),
                )
            )

    summary = RunSummary(run_label=run_label, log_dir=target, results=results)
    write(f"done: {summary.samples} observation(s), {summary.errors} error(s)")
    return summary


def _run_one(
    model_spec: ModelSpec,
    spec: RunSpec,
    *,
    bank: QuestionBank,
    bank_path: str,
    target: Path,
    run_label: str,
    commit: str | None,
    dirty: bool | None,
    dirty_paths: list[str],
    write: Callable[[str], None],
    prefix: str,
) -> ModelResult:
    model = build_model(model_spec, spec)
    metadata = _run_metadata(
        model_spec,
        spec,
        bank=bank,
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
    logs: list[EvalLog] = []

    meta = meta_task_for(model_spec, spec, bank.system_prompt)
    if meta is not None:
        write(f"{prefix}: meta prompt")
        logs += _eval(meta, model, target, metadata | {"kind": "meta"}, tags + ["kind:meta"])

    write(f"{prefix}: {spec.samples_for(model_spec)} sample(s) per cell")
    logs += _eval(
        task_for(model_spec, spec, bank_path),
        model,
        target,
        metadata | {"kind": "experiment"},
        tags + ["kind:experiment"],
    )

    result = ModelResult(label=model_spec.label, model_string=model_spec.model_string, logs=logs)
    write(f"{prefix}: {result.samples} observation(s), {result.errors} error(s)")
    return result


def _eval(
    task: Task,
    model: Model,
    target: Path,
    metadata: dict[str, Any],
    tags: list[str],
) -> list[EvalLog]:
    return inspect_eval(
        task,
        model=[model],
        log_dir=str(target),
        log_format="eval",
        log_model_api=True,  # keep every raw request/response; see module docstring
        log_samples=True,
        log_images=True,
        fail_on_error=False,
        continue_on_fail=True,
        metadata=metadata,
        tags=tags,
    )


def _run_metadata(
    model_spec: ModelSpec,
    spec: RunSpec,
    *,
    bank: QuestionBank,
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
        "bank_version": bank.version,
        "bank_sha256": bank.sha256,
        "spec_sha256": spec.sha256,
        # Inspect records a short sha from the working directory; this is the full
        # one, plus whether the tree was dirty when the record was made.
        "harness_commit": commit,
        "harness_dirty": dirty,
        # What dirtiness was judged over, so the flag is interpretable later.
        "harness_dirty_paths": dirty_paths,
        "resolved_params": dict(spec.params_for(model_spec)),
    }


def _planned_calls(spec: RunSpec, bank: QuestionBank, models: list[ModelSpec]) -> int:
    cells = len(bank.cells(spec.conditions))
    total = 0
    for model in models:
        total += cells * spec.samples_for(model)
        if spec.meta_prompt_for(model):
            total += 1
    return total


def _log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr)
