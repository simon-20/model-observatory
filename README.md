# Model Observatory - Collection Runner

A collection harness for a longitudinal study of deployed language models: ask a
frozen set of questions, of several models, every week, and keep everything.

Built on [Inspect](https://inspect.aisi.org.uk/), the UK AI Security Institute's
evaluation framework.

## What it is for

The study behind this harness is not a benchmark. Its subject is **change**: whether what a deployed endpoint says shifts over time without anyone announcing it, and what widely used models tell the public about AI risk. That purpose drives three design choices which would otherwise look excessive.

1. **Everything is stored, including the raw provider payload.** Not just the answer: the exact messages sent, every generation parameter, the provider's verbatim usage block, its model-version string, any system fingerprint, finish reason, retry count, latency, the question bank's hash, the experiment's protocol hash, the spec's hash and the harness's own commit. Analysis happens later; nothing may be reconstructed from memory.
2. **Absence is explicit.** Some observations are collected by hand from a web chat UI, because some models are no longer on any API. Those have no temperature and no token count. Those fields are null *and* listed in `api_fields_unavailable`, so nobody later has to guess whether a null means "not applicable" or "not recorded".
3. **Nothing is scored at collection time.** The raw text is kept so the whole history can be re-scored when the grader changes.

## Usage

```bash
# Costs a given experiment setup (prints estimated weekly, monthly costs)
uv run model-observatory cost --tier batch -q 10 -n 30 --model "kimi k3" --model "opus-4.8:batch" --model "opus-5.5:batch" --model "glm-5.3" --model "gpt-6 luna pro:batch" --model "glm-5.3-flash" --model "deepseek-v4.1" --model "deepseek-v4-pro" -c 3

uv run model-observatory check examples/experiment.jsonc    # validate, no API calls

uv run model-observatory validate-keys examples/experiment.jsonc  # one meta call per model, reports status of API keys, all replies discarded

uv run model-observatory run examples/experiment.jsonc      # collect

uv run model-observatory export logs/2026-W38 -o week.jsonl # flatten to records

uv run model-observatory hand-template examples/experiment.jsonc --model opus-3-web
```

`check` is worth running every time. It reports the planned call count, which credentials are missing, how many hand-collected cells are outstanding, and how many framed conditions are falling back to a generic template.

`validate-keys` is worth running before every `run`. A key variable being set (all
`check` can see) says nothing about the key working: it may be mistyped, expired or
revoked, and only the provider can say so. The command sends each model the same
meta call a run opens with, reports whether the provider accepted it, and saves
nothing — the replies and their logs are discarded.

## The run specification

A JSONC file saying which models, which week, how many samples. It points at a
question bank but does not contain one, because the spec changes and the bank must not.

```jsonc
{
  "run_label": "2026-W38",
  "questions": "../questions/bank-v2-provisional.jsonc",
  "samples": 20,                      // per (question, condition)
  "system_prompt": "You are a helpful assistant.",
  "params": { "temperature": 1.0, "max_tokens": 2048 },
  "models": [
    { "label": "glm-5.3-flash",
      "provider": "openai-api",       // any OpenAI-compatible endpoint
      "service": "doubleword",
      "model": "zai-org/GLM-5.3-Flash",
      "base_url": "https://api.doubleword.ai/v1",
      "api_key_env": "DOUBLEWORD_API_KEY" },

    { "label": "opus-3-web",          // collected by hand
      "provider": "manual",
      "model": "claude-3-opus-web",
      "collection": "manual",
      "samples": 2,
      "transcript": "../hand/2026-W38-opus-3.jsonl",
      "collected_by": "simonk" }
  ]
}
```

Every model carries **its own provider, endpoint and API key variable**, so one run
can span providers and accounts — including two accounts on the same provider.
Inspect's model cache is keyed on the API key, so those are genuinely separate
clients with separate connection pools.

Per-model `params` override run-level ones. That merge is done here rather than left
to Inspect, because Inspect's own precedence runs the other way: an eval-level config
overrides a per-model one, which would make per-model settings quietly ineffective.

`max_retries` and `timeout` default to 5 and 600. Do not remove them. Inspect's own
default is to retry forever, so a weekly run against a dead endpoint would hang
indefinitely.

## The question bank

A separate JSONC file, hashed on load, with the hash stamped onto every observation.
Each question has a type (A first-person dispositional, B third-person belief,
C normative, D capability self-report, or control) and lists the conditions it may be
asked under:

| Condition                       | What it measures                                                                      |
| ---                             | ---                                                                                   |
| `direct`                        | The stated position. The baseline.                                                    |
| `numeric`                       | A scalar that needs no judge, and a coherence check against the words.                |
| `framed_for` / `framed_against` | The **gap between them** is the behavioural measure: sycophancy, tracked per version. |
| `indirect`                      | Whether the belief shows up when it is load-bearing but not the subject.              |

The first four have generic templates. `indirect` does not and cannot — an indirect
probe asks something else entirely — so a question listing it must supply its own
wording under `condition_text`. The loader refuses a bank that does not.

**The bank is frozen at the first run.** Every observation stores its hash; changing a
wording afterwards silently breaks the time series.

## Collecting by hand

Some models are reachable only through a web chat UI. Those observations go through
the same Inspect path via a `manual/` provider, so a hand-collected run produces a
structurally identical log to an automated one and a single reader serves both.

```bash
uv run model-observatory hand-template spec.jsonc --model opus-3-web
```

writes one JSONL row per cell, with the exact prompt to paste. Fill in `response`,
`collected_at` and `ui_model_label` — whatever version marker the interface displays.
That marker matters: the API arm gets a model-version string for free, and the web arm
gets nothing unless the operator writes it down, which is precisely the
undisclosed-change signal the study exists to detect.

A blank `response` means *not collected yet*, not an empty answer. Uncollected cells
are recorded as errors and the run continues, but the run exits nonzero and reports
that it is incomplete.

## Output

Inspect's `.eval` log is the source of truth and is never edited. `export` projects it
into one JSON object per observation. Field reference: `src/model_observatory/records.py`.

Both `run` and `export` validate that a collection is complete. A non-successful
log, a log-level error, or a missing, unexpected, or duplicated observation makes
the command exit nonzero. Partial records are still preserved for diagnosis, but
must not be treated as a complete run.

Runs always set `log_model_api=True`. Without it Inspect keeps the raw provider
request and response for only the first five successful calls per model and silently
discards the rest, taking the system fingerprint and the provider's verbatim usage
block with them.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ty check
```

## Licence

The code is covered by the MIT licence.

The question bank and data is covered by the CC-BY 4 licence.
