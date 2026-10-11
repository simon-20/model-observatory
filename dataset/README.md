# Dataset

The committed record of every collection run, one gzipped JSONL file per model
per run:

```
dataset/<run_label>/<model_label>.jsonl.gz
```

Written by:

```
uv run model-observatory export logs/<run_label> --dataset dataset
```

## Tiers

| Tier       | Contents                                | Size per model-week | Where it lives           |
| ---------- | --------------------------------------- | ------------------- | ------------------------ |
| `full`     | every field, including the wire payloads | 8.6 MB (`.eval`)    | external archive         |
| `analysis` | everything except duplicated bytes       | 0.28 MB gzipped     | this directory, in git   |

`analysis` drops three things, all of them repetition of data held elsewhere in
the same row:

- `messages` — repeats `system_prompt`, `user_prompt` and `response`
- `raw_request` — repeats the prompt and `params`
- `raw_response.choices` — repeats `response`

Every measured value and every provenance field survives, including
`provider_route`, `service_tier`, `provider_usage`, `usage`, `stop_reason`,
`params`, `bank_sha256`, `spec_sha256` and `harness_commit`. Prompt text is
reconstructible from the question bank identified by `bank_sha256`, which is
committed and frozen.

Each row carries a `tier` field, so a reader never has to infer from a missing
key whether a field was dropped or never collected.

## The source of truth

The `.eval` logs under `logs/` remain authoritative and are never edited. They
hold the full wire payloads and every retry attempt, including failed ones that
no observation row represents. Archive them per run and record the checksum
alongside the dataset.
