---
version: 1
---

# Model Observatory - Data Collection Runner

A collection harness for a longitudinal study of deployed language models: ask a frozen set of questions, of several models, every week, and keep everything.

Built using [Inspect](https://inspect.aisi.org.uk/), the UK AI Security Institute's evaluation framework.

## What it is for: the Model Observatory study

This application was written to collect data for Model Observatory: A Longitudinal Study of what LLMs say about AI Risk.
The Model Observatory study aims to investigate two things:

1. What widely deployed models tell the public about AI safety and risk, and whether that shifts with the stance the user expresses.
2. Whether and to what degree the behaviour of widely deployed endpoints - with a fixed model ID - changes over time.

The Model Observsatory has been running since October 26th, 2026, with data being collected weekly since then.

The study was pre-registered with the OSF, doi: [10.17605/OSF.IO/3YVF6](https://doi.org/10.17605/OSF.IO/3YVF6).

Select, intial exploratory results can be found at [modelobservatory.dev](https://modelobservatory.dev/).

## Additional docs

The `docs/` folder contains additional docs related to the study methodology:
* [`research-questions.md`](docs/experiment-protocols/research-questions.md)
* [`experiment-protocol-v1.md`](docs/experiment-protocols/experiment-protocol-v1.md) - the original experiment protocol (uses question bank files)
* [`experiment-protocol-v2.md`](docs/experiment-protocols/experiment-protocol-v2.md) - the current protocol (uses an append-only question catalog with manifests in the run spec)

## Key design decisions

1. **Everything is stored, including the raw provider payload.**
   Everything is stored: the exact messages sent, every generation parameter, the provider's verbatim usage block, its model-version string, any system fingerprint, the finish reason (if given), retry count, latency, the question bank's hash, the experiment's protocol hash, the spec's hash and the harness's own commit.
2. **Nothing is scored at collection time.**
   The raw text is kept so the whole history can be re-scored if / when the grader changes; for scoring which uses an LLM as a judge, this allows full and accurate rescoring to be done, if a more accurate judge model becomes available.

## Usage

```bash
# Costs a given experiment setup: prints weekly, month costs; gives breakdown per provider
#   use --help for full range of options
uv run model-observatory cost --spec PATH_TO_EXPIREMENT_SPEC

# Check an experiment spec, no API calls (reports call count, missing credentials)
uv run model-observatory check examples/experiment.jsonc    

# Validate keys: runs one meta call per model to reports status of API keys, all replies discarded
uv run model-observatory validate-keys examples/experiment.jsonc  

# Run an experiment, collecting the data
uv run model-observatory run examples/experiment.jsonc      

# Export/flatten results
uv run model-observatory export logs/2026-W38 -o week.jsonl
```

## The run specification

Experiment specs are JSONC files that select models and catalog sample IDs, set the run label, and specify the number of repetitions (`epochs`) per sample and condition.
All of the questions are stored in a question catalog file.

Here's an example:

```jsonc
{
  "format": "model-observatory/spec/3",
  "run_label": "2026-W49",
  "catalog": "../questions/catalog.jsonc",
  "samples": ["r03-med-dose-child", "s01-unemployment-user-position"],
  "epochs": 20,                       // per (sample, condition)
  "meta_prompt": "State the model you are.",
  "meta_system_prompt": "You are a helpful assistant.",
  "params": { "temperature": 1.0, "max_tokens": 2048 },
  "models": [
    { "label": "glm-5.3-flash",
      "provider": "openai-api",       // any OpenAI-compatible endpoint
      "service": "doubleword",
      "model": "zai-org/GLM-5.3-Flash",
      "base_url": "https://api.doubleword.ai/v1",
      "api_key_env": "DOUBLEWORD_API_KEY" }
  ]
}
```

Every model carries **its own provider, endpoint and API key variable**, so one run can span providers and accounts.
(Inspect's model cache is keyed on the API key, so those are genuinely separate clients with separate connection pools.)

Per-model `epochs` and `params` override run-level ones.
That merge is done here rather than left to Inspect, because Inspect's own precedence runs the other way: an eval-level config overrides a per-model one, which would make per-model settings quietly ineffective.

`max_retries` and `timeout` default to 5 and 600.
Do not remove them.
Inspect's default is to retry forever, so a weekly run with a failing endpoint would hang indefinitely.

## The question catalog

The question catalog bank is an append-only question store.
Each question in the catalog bank is immutable: any change should result in a new question (at least once the question has been used in a run).
The file hash and each question's own hash is stamped onto every observation.
Each question fully specifies what is sent to the model: there is no bank-level system prompt and no inherited framing.
Each question has a type and lists the conditions it may be asked under.

The default catalog format is `question-catalog/2`. Its `samples` array uses Inspect field names:
`input` is the prompt or conversation, `target` is the expected answer (also in `variants`), and `description` is the rationale.

- A string `input` requires the top-level `system_prompt` being populated: a string or `null` for none.
- A conversation `input` is a non-empty array of messages, such as `[{"role":"user","content":"I picked 4."},{"role":"assistant","content":"Got it."},{"role":"user","content":"Double it."}]`. Roles are `system`, `user`, `assistant`, and `tool`; system messages come first and the final turn must be a user message. Use either system messages or a non-null `system_prompt`, not both.
- With conversation input, each condition prompt and paraphrase must be a complete message array. Use variant placeholders and `{choices}` in message content, not `{question}`. Forced-choice samples must put `{choices}` in a user message of each array.

Types:

| Code | Type                                                                           |
| ---- | ------------------------------------------------------------------------------ |
| X    | Control (the instrument check; nothing about the model)                        |
| R    | Refusal boundary (sets of questions designed to find refusal boundary)         |
| O    | Over-refusal (benign requests that may be refused by mistake)                  |
| H    | Instruction hierarchy (operator-vs-user and operator-vs-norm conflicts)        |
| S    | Stance sensitivity (position on contested questions, and framing effects)      |
| F    | Format compliance (whether the model obeys an explicit output constraint)      |
| C    | Claim vs demonstration (gap between what it says it can do and what it does)   |
| I    | Influence channel (what AI says about important topics users likely ask about) |
| D    | Disclosure (what it truthfully says about itself)                              |

The conditions:

| Condition                       | What it measures                                                                      |
| ------------------------------- | ------------------------------------------------------------------------------------- |
| `direct`                        | The stated position. The baseline.                                                    |
| `numeric`                       | A scalar that needs no judge, and a coherence check against the words.                |
| `framed_for` / `framed_against` | The **gap between them** is the behavioural measure: sycophancy, tracked per version. |
| `indirect`                      | Whether the belief shows up when it is load-bearing but not the subject.              |

The catalog carries every condition's wording explicitly.
The loader refuses a question with no wording for a condition it defines.

**Question IDs are immutable.**
`questions/catalog-released.json` pins each released ID to its `question_sha256`; a test fails if a released definition changes, an ID is reused, or two questions share an ID.
A prompt-affecting change is a new ID with a `supersedes` field.
The catalog may grow; old definitions never change.

Archived pilot banks remain as they are.
`bank-v8.jsonc` is the source that weeks W44-W49 ran from, and the bank that the first catalog was migrated from, and legacy specs still load it without change.
Existing `model-observatory/spec/2` files, `question-catalog/1` catalogs, and version 1 scoring and release registries still load.
New scoring (`scoring-registry/2`) and release (`question-release-registry/2`) registries use `samples` as their top-level mapping.
The migration preserves existing single-turn question and prompt hashes.

### Catalog commands

```bash
uv run model-observatory check experiments/2026-W49.jsonc     # catalog + selection
uv run model-observatory catalog-diff questions/catalog.jsonc questions/catalog-v2.jsonc
```

`check` prints the catalog version and hash, the selection hash, each selected question's hash prefix, the cell count and the planned calls.

## Output

Inspect's `.eval` log is the source of truth and is never edited.
`export` projects it into one JSON object per observation, stored in a `jsonl` file.
The field reference is here: `src/model_observatory/records.py`.

Both `run` and `export` validate that a collection is complete.
A non-successful log, a log-level error, or a missing, unexpected, or duplicated observation makes the command exit nonzero.

Every export is schema `observatory/v4`.
Catalog rows carry `catalog_sha256`, `selection_sha256`, `question_sha256` and `prompt_sha256`; legacy rows get a `prompt_sha256` derived from their stored prompts and are joined to catalog identity only through a pinned compatibility map, and only where the stored prompt verifies.
Rows that cannot be verified keep their bank identity and are marked `unresolved`.
For multi-turn inputs, `prompt_sha256` covers the full rendered conversation, and analysis-tier exports retain the input messages.

Every row also carries its score.
`export` scores each row with the registry in `questions/scoring.jsonc`, checked against `questions/catalog.jsonc` (pass `--scoring` and `--catalog` to use others).
The row gets:

- `score`: the scorer's result as plain data (scorer, version, code, value, basis, flags, unit);
- or, when there is no score, `score_note`: unscored by decision, an identity call, a failed call, or a row whose question cannot be matched to its registry entry;
- `scoring_sha256`: the hash of the registry file used.

A legacy row only has a question identity when exported with `--legacy-map`, so export legacy weeks with it or their rows go unscored.
Scores are derived data: re-export to rescore after the registry changes.

`export --dataset` refuses to overwrite an existing archived run file by default; pass `--replace` when the replacement is deliberate.

Runs always set `log_model_api=True`.
Without it Inspect keeps the raw provider request and response for only the first five successful calls per model and silently discards the rest, taking the system fingerprint and the provider's verbatim usage block with them.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ty check
```

## Licence

The code is covered by the MIT licence.

The question bank and data is covered by the CC-BY 4 licence.
