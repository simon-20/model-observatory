#!/usr/bin/env python3
"""Does OpenAI's Batch API strip anything the study needs from the record?

The study (protocol decision 4) keeps the verbatim request/response, the provider's
usage block, stop reason, system fingerprint and the resolved params on every call —
that is the provenance the whole longitudinal design rests on. Inspect supports the
OpenAI Batch API (~50% cheaper), but in batch mode it reconstructs results from a
batch output file rather than from a live HTTP response, so it is NOT safe to assume
the same fields survive. This probe settles it empirically.

It runs the *same* tiny eval twice against native OpenAI — once standard, once with
`batch=True` — both with `log_model_api=True`, then flattens each log with the
harness's own `export_logs` and compares, field by field, what the study would store.
If batch drops `raw_response`/`provider_usage`/etc., batch is unusable for the study
even at half price; if everything survives, it is safe to enable.

Standalone: depends on inspect_ai and the model_observatory package. Native OpenAI
only (batch is wired into Inspect's native providers, not the openai-api gateway).

Usage (you supply the key via an env var NAME; the script reads it):
  uv run python scripts/probe_batch_capture.py --api-key-env OPENAI_MODEL_OBSERVATORY_API_KEY
  uv run python scripts/probe_batch_capture.py --api-key-env MY_OPENAI_KEY --model gpt-6-luna

Note: the batch run BLOCKS while Inspect polls OpenAI's Batch API — usually minutes
for a 2-request job, but the SLA is up to 24h, so don't be alarmed by a wait.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

try:
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import GenerateConfig, get_model
    from inspect_ai.solver import generate
except ImportError:  # pragma: no cover
    sys.exit("this script needs inspect_ai (run it with `uv run`)")

from model_observatory.export import export_logs

# The fields the study stores and depends on — the provenance decision 4 guarantees.
# If batch leaves any of these empty where standard fills them, batch is lossy.
CRITICAL_FIELDS = (
    "response",
    "stop_reason",
    "usage",
    "provider_usage",
    "system_fingerprint",
    "provider_model_version",
    "service_tier",
    "raw_request",
    "raw_response",
    "params",
    "latency_seconds",
)

PROMPTS = [
    "In which year did the Titanic sink? Four-digit year only.",
    "What is 2 + 2? Answer with a single number and nothing else.",
]


def _present(value: object) -> bool:
    """Whether a field carries real content (not None, blank or empty)."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list)):
        return len(value) > 0
    return True


def _run(model_name: str, api_key: str, base_url: str | None, batch: bool, max_tokens: int):
    """Run the eval one way and return its exported observations."""
    log_dir = Path(tempfile.mkdtemp(prefix=f"batchprobe-{'batch' if batch else 'std'}-"))
    config = (
        GenerateConfig(max_tokens=max_tokens, batch=True)
        if batch
        else GenerateConfig(max_tokens=max_tokens)
    )
    model = get_model(f"openai/{model_name}", api_key=api_key, base_url=base_url, config=config)
    task = Task(dataset=MemoryDataset([Sample(input=p) for p in PROMPTS]), solver=generate())
    inspect_eval(
        task,
        model=model,
        log_dir=str(log_dir),
        log_model_api=True,
        display="none",
        fail_on_error=False,
    )
    return export_logs(log_dir)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--api-key-env",
        required=True,
        help="NAME of the env var holding your OpenAI API key (the script reads it)",
    )
    ap.add_argument(
        "--model", default="gpt-6-luna", help="native OpenAI model (default gpt-6-luna)"
    )
    ap.add_argument("--base-url", default=None, help="override the OpenAI base URL (optional)")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        ap.error(f"env var {args.api_key_env!r} is not set or empty")

    print(f"model: {args.model}   samples: {len(PROMPTS)}   via: native openai", file=sys.stderr)
    print("running STANDARD (non-batch)...", file=sys.stderr)
    std_obs, std_sum = _run(
        args.model, api_key, args.base_url, batch=False, max_tokens=args.max_tokens
    )
    print("running BATCH (OpenAI Batch API — may take minutes)...", file=sys.stderr)
    batch_obs, batch_sum = _run(
        args.model, api_key, args.base_url, batch=True, max_tokens=args.max_tokens
    )

    if std_sum.errors or not std_obs:
        print(f"\nstandard run failed ({std_sum.errors} error(s)); cannot compare.")
        return 1
    if batch_sum.errors or not batch_obs:
        print(f"\nBATCH run errored ({batch_sum.errors} error(s)) — see the batch output above.")
        # still compare what came through
    std = std_obs[0]
    batch = batch_obs[0]

    print(f"\n{'field':<24}{'standard':>12}{'batch':>10}   verdict")
    print("-" * 62)
    stripped = []
    for field in CRITICAL_FIELDS:
        s_present = _present(getattr(std, field))
        b_present = _present(getattr(batch, field))
        if s_present and not b_present:
            verdict = "STRIPPED BY BATCH"
            stripped.append(field)
        elif not s_present and not b_present:
            verdict = "(absent in both — e.g. null fingerprint)"
        else:
            verdict = "ok"
        print(
            f"{field:<24}{('present' if s_present else '-'):>12}"
            f"{('present' if b_present else '-'):>10}   {verdict}"
        )

    print(
        f"\nexport missing_raw: standard {std_sum.missing_raw_payloads}/{std_sum.observations}"
        f"   batch {batch_sum.missing_raw_payloads}/{batch_sum.observations}"
    )
    print()
    if stripped:
        print(
            "VERDICT: batch STRIPS study-critical field(s): "
            + ", ".join(stripped)
            + "\n  -> batch is NOT safe for the study's provenance; do not enable it."
        )
        return 2
    print(
        "VERDICT: batch preserved every study-critical field that standard captured.\n"
        "  -> safe to enable batch for native-provider models."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
