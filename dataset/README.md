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

| Tier       | Contents                                 | Size per model-week | Where it lives           |
| ---------- | ---------------------------------------- | ------------------- | ------------------------ |
| `full`     | every field, including the wire payloads | 8.6 MB (`.eval`)    | external archive         |
| `analysis` | everything except duplicated bytes       | 0.28 MB gzipped     | this directory, in git   |

`analysis` drops three things, all of them repetition of data held elsewhere in
the same row:

- `messages` — repeats `system_prompt`, `user_prompt` and `response`
- `raw_request` — repeats the prompt and `params`
- `raw_response.choices` — repeats `response`

Every measured value and every provenance field survives, including
`provider_route`, `service_tier`, `provider_usage`, `usage`, `stop_reason`,
`params`, `bank_sha256`, `spec_sha256` and `harness_commit`.

**The prompt is in the row.** `system_prompt` and `user_prompt` hold the text as
sent, verbatim, so a row is self-contained and no lookup against the bank is
needed to read it. The dropped fields are the *second and third copies* of that
same text, not the only one.

Each row carries a `tier` field, so a reader never has to infer from a missing
key whether a field was dropped or never collected.

## Identifying the bank

`bank_sha256` is a SHA-256 over the raw bytes of the bank file. It identifies the
file exactly, so it also changes when a comment or whitespace changes and no
question does.

Because nothing indexes a hash back to its contents, **give each frozen bank its
own filename** rather than editing one in place. Recovering the bank behind a
hash is otherwise a search back through git history, hashing the file at each
commit. `bank_version` is a human label and is not a substitute: it is set by
hand inside the file and nothing enforces that it changes when the bytes do.

## The source of truth

The `.eval` logs under `logs/` remain authoritative and are never edited. They
hold the full wire payloads and every retry attempt, including failed ones that
no observation row represents. Archive them per run and record the checksum
alongside the dataset.
