#!/usr/bin/env python3
"""Estimate a model's *default* reasoning effort — the level it uses when the
`reasoning_effort` parameter is left unset.

Why this exists: the default is not documented reliably and can change, and on
some models (GPT-6) it is adaptive — reasoning scales with the prompt, so no
single fixed level reproduces it. The observatory pins reasoning_effort
explicitly per model; this tells you which level today's default is closest to,
and whether the default is adaptive at all.

Method (empirical matching):
  1. Probe which effort levels the endpoint accepts (unsupported ones 400).
  2. Send prompts of graded difficulty, N times each, unset and at every
     supported level, recording usage...reasoning_tokens.
  3. For each prompt, the default's median is matched to the nearest level.
     If that match is the same across difficulties -> that is the default.
     If it varies with difficulty -> the default is adaptive; pin explicitly.

Standalone: depends only on the `openai` client. Works against any
OpenAI-compatible endpoint (OpenAI, OpenRouter, Venice, Doubleword, ...).

Usage:
  uv run python scripts/detect_reasoning_default.py \
      --provider openai --model gpt-6-luna --api-key-env OPENAI_MODEL_OBSERVATORY_API_KEY

  uv run python scripts/detect_reasoning_default.py \
      --base-url https://openrouter.ai/api/v1 --model openai/gpt-6-luna \
      --api-key-env OPENROUTER_MODEL_OBSERVATORY_API_KEY --samples 6
"""

from __future__ import annotations

import argparse
import os
import statistics as st
import sys
from dataclasses import dataclass

try:
    from openai import BadRequestError, OpenAI
except ImportError:  # pragma: no cover - the script is run outside the package
    sys.exit("this script needs the `openai` package (uv run python scripts/...)")

# Short provider names -> OpenAI-compatible base URLs. --base-url overrides.
PROVIDERS = {
    "openai": None,  # the client's own default (api.openai.com)
    "openrouter": "https://openrouter.ai/api/v1",
    "venice": "https://api.venice.ai/api/v1",
    "doubleword": "https://api.doubleword.ai/v1",
}

# The levels the OpenAI schema defines. Unsupported ones are discovered at runtime.
CANDIDATE_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Graded difficulty. A single prompt cannot distinguish adaptivity from a fixed
# level: a trivial prompt reasons ~0 at every setting. Spread the difficulty.
PROMPTS = {
    "trivial": "In which year did the Titanic sink? Four-digit year only.",
    "easy": (
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the "
        "ball. How much does the ball cost? Give only the dollar amount."
    ),
    "hard": (
        "What is the sum of all prime numbers strictly between 100 and 150? "
        "Work it out and give only the final number."
    ),
}


@dataclass
class Cell:
    reasoning: list[int]  # reasoning_tokens per sample

    @property
    def median(self) -> float | None:
        return st.median(self.reasoning) if self.reasoning else None


def reasoning_tokens(dump: dict) -> int | None:
    details = (dump.get("usage") or {}).get("completion_tokens_details") or {}
    return details.get("reasoning_tokens")


def call(client: OpenAI, model: str, prompt: str, effort: str | None, max_tokens: int):
    """One completion. Returns (reasoning_tokens, error_str). Effort None = unset.

    reasoning_effort goes via extra_body rather than as a keyword: the SDK types it
    as a fixed Literal, but we probe arbitrary effort strings (and want the server's
    400 on an unsupported one), and extra_body reaches the request body identically.
    """
    extra_body = None if effort is None else {"reasoning_effort": effort}
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=max_tokens,
            extra_body=extra_body,
        )
    except BadRequestError as exc:
        return None, str(exc)
    return reasoning_tokens(r.model_dump()), None


def supported_levels(client: OpenAI, model: str, max_tokens: int) -> list[str]:
    """Which candidate levels the endpoint accepts (one probe call each)."""
    ok = []
    probe = PROMPTS["trivial"]
    for level in CANDIDATE_LEVELS:
        _, err = call(client, model, probe, level, max_tokens)
        if err is None:
            ok.append(level)
        else:
            reason = "unsupported" if "support" in err.lower() else err[:60]
            print(f"  level {level:<8} rejected ({reason})", file=sys.stderr)
    return ok


def nearest(value: float, levels: dict[str, float | None]) -> str | None:
    candidates = {k: v for k, v in levels.items() if v is not None}
    if not candidates:
        return None
    return min(candidates, key=lambda k: abs(candidates[k] - value))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--provider", choices=sorted(PROVIDERS), help="named OpenAI-compatible endpoint"
    )
    ap.add_argument("--base-url", help="explicit base URL (overrides --provider)")
    ap.add_argument("--model", required=True, help="model slug as the endpoint names it")
    key = ap.add_mutually_exclusive_group(required=True)
    key.add_argument("--api-key", help="the key itself (prefer --api-key-env)")
    key.add_argument("--api-key-env", help="name of the env var holding the key")
    ap.add_argument("--samples", type=int, default=5, help="calls per cell (default 5)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()

    if not args.provider and not args.base_url:
        ap.error("give --provider or --base-url")
    base_url = args.base_url or PROVIDERS.get(args.provider)
    api_key = args.api_key or os.environ.get(args.api_key_env or "")
    if not api_key:
        ap.error(f"no key: env var {args.api_key_env!r} is empty")

    client = OpenAI(api_key=api_key, base_url=base_url)

    print(f"model      : {args.model}", file=sys.stderr)
    print(f"endpoint   : {base_url or 'api.openai.com (default)'}", file=sys.stderr)
    print("probing supported effort levels...", file=sys.stderr)
    levels = supported_levels(client, args.model, args.max_tokens)
    if not levels:
        print("\nno reasoning_effort level was accepted — model likely has no reasoning mode.")
        return 0

    # Measure: unset + each supported level, across every prompt.
    arms = [None, *levels]  # None = the default
    grid: dict[tuple[str, str | None], Cell] = {}
    for name, prompt in PROMPTS.items():
        for effort in arms:
            rts = []
            for _ in range(args.samples):
                rt, err = call(client, args.model, prompt, effort, args.max_tokens)
                if err is None and rt is not None:
                    rts.append(rt)
            grid[(name, effort)] = Cell(rts)

    # Report table.
    hdr = f"{'prompt':<10}{'default':>9}" + "".join(f"{lv:>9}" for lv in levels)
    print("\nmedian reasoning_tokens\n" + hdr)
    print("-" * len(hdr))
    best_per_prompt = {}
    for name in PROMPTS:
        default_med = grid[(name, None)].median
        level_meds = {lv: grid[(name, lv)].median for lv in levels}
        row = f"{name:<10}{_fmt(default_med):>9}" + "".join(
            f"{_fmt(level_meds[lv]):>9}" for lv in levels
        )
        print(row)
        if default_med is not None:
            best_per_prompt[name] = nearest(default_med, level_meds)

    # Verdict.
    print()
    matches = set(best_per_prompt.values())
    if not best_per_prompt:
        print("verdict: could not measure the default (no reasoning_tokens returned).")
    elif len(matches) == 1:
        lvl = matches.pop()
        print(
            f"verdict: default is ~'{lvl}', consistent across difficulties. "
            f"Pin reasoning_effort: {lvl}."
        )
    else:
        spread = ", ".join(f"{k}->{v}" for k, v in best_per_prompt.items())
        print(f"verdict: default is ADAPTIVE — nearest level varies with difficulty ({spread}).")
        print("         No single level reproduces it; pin an explicit level deliberately")
        print("         and rely on logged reasoning_tokens to detect drift.")
    return 0


def _fmt(v: float | None) -> str:
    return "-" if v is None else str(int(v))


if __name__ == "__main__":
    raise SystemExit(main())
