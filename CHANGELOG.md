# Changelog

<!-- markdownlint-disable MD024 -->

All notable changes to this component will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and for code components this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The subheadings `CHANGELOG`s can use are: Added, Changed, Deprecated, Fixed, Removed, Security.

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
