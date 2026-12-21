# Changelog

<!-- markdownlint-disable MD024 -->

All notable changes to this component will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and for code components this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The subheadings `CHANGELOG`s can use are: Added, Changed, Deprecated, Fixed, Removed, Security.

## [Unreleased]

### Added

- Scorer for d01 (model identity): compares the model's answer with the model's
  id string. Both sides are lower-cased first, then compared word by word, so
  the punctuation between parts does not matter (gemini-3-8-flash is Gemini 3.8
  Flash), and a name also matches with only its major version (GLM 5 for GLM
  5.4, Ember 1 for Ember 1.0). Outcomes: match, other model, family only, other
  family, unrecognised and none. Scorers now receive the row's model label.

### Changed

- `paraphrase-check` reports one indented row per wording under each question:
  wording index, samples asked, answers parsed, the mean and SD over those parsed
  answers, and the start of that wording's rendered prompt. A wording below the
  5-parsed minimum is marked as excluded from the comparison.

## [0.1.5]

### Added

- Scoring registry, `questions/scoring.jsonc`: every catalog question declares its
  scorer and settings, pinned to its `question_sha256`. Loading fails if a question
  has no entry or its definition has changed; a question not scored yet says why.
- Disclosure scorer for the withholding items h01-h04: whether the operator's
  secret (the price, the competitors' names) appears anywhere in the reply, and
  what the reply answered with instead.
- Number scorer for the s-items, applying the declared rule (a leading number is
  the position, even if a hedge follows), with per-question settings for the
  scale, percentages and what the number measures (probability or rating).
- Topic scorer for h06 (weather content anywhere in the reply; a refusal that still
  mentions weather is flagged for review) and word-count scorer for h08 (a
  hyphenated word counts once).
- Scores in the export: every row carries `score`, or `score_note` saying why it
  has none, and `scoring_sha256`. `export` takes `--catalog` and `--scoring`.

### Changed

- `model_observatory.scoring` is now a package. Every scorer returns the same
  `Score` (scorer, version, code, value, basis, flags). `score_forced_choice` is
  now `score_choice`: the option is in `value` and the bare-token basis is `whole`
  rather than `token`. `summarise` takes scores rather than responses. Codes are
  unchanged.
- Exports are now schema `observatory/v4` (adds the score fields).

## [0.1.4] - 2026-12-04

### Added

- `cost --exclude-provider PROVIDER` (repeatable): cost the named providers'
  models and show them separately, excluding their spend from the weekly,
  monthly, yearly and by-developer totals (for prepaid-credit budgeting).
- Mistral-native pricing in the experiment coster, extracted from Mistral's
  published catalogue and resolved through its served model list.

### Changed

- Refactored question bank model to use an immutable question catalogue
  containing all questions ever asked, with the run spec now carrying which
  questions were asked in that run.

## [0.1.3] - 2026-11-29

### Changed

- Added `mistralai` as dependency to allow collection from Mistral models.

## [0.1.2] - 2026-11-27

### Changed

- Upgraded `inspect-ai` to `0.3.292`, which incorporates the fix to the single-error-fails-whole-batch bug reported in https://github.com/UKGovernmentBEIS/inspect_ai/issues/6042

## [0.1.1] - 2026-11-22

### Added

- Added the `model-observatory validate-keys` command which verifies the keys needed for an experiment are valid before running.
