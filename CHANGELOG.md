# Changelog

## 3.0.2

- Update HTML evaluation, comparison and research reports with compact tables, clearer figures and expandable evidence. The reports retain their measurements, uncertainty and provenance.

- Show paired EvilMath monitor disagreements and ASVspoof false alarms in the README, with counts, data sources and a plotting script.

## 3.0.0.post1

- Refresh the installation guide, live inference example and report previews. Link the EvilMath reproduction, monitor studies and optional backend requirements from the package description. Evaluation methods and runtime dependencies are unchanged.

## 3.0.0

- Stabilize the documented CLI, Python and versioned evidence interfaces. Document exit codes, integration requirements and migration. Require patched dependency versions for supported installs. [Interface contracts](docs/contracts.md) · [Migration guide](MIGRATION.md)

- Add experimental monitor transfer and matched intervention analysis. Compare frozen, recalibrated and retrained operating points, or link paired control effects to a declared operator and hook. The Pythia study example verifies five related sets of local evidence. [Research guide](docs/research.md) · [Pythia verifier](docs/pythia-study.md)

- Compare native and Inspect logs by compound observation ID. Reports retain missingness, repeated observations, scorer identity and raw responses where available. Evaluate bounded missing outcomes and ordered checkpoint contrasts.
- Freeze monitor thresholds on calibration data and measure class-specific held-out errors. Compare paired binary decisions and report judge abstentions and directional disagreement.
- Apply versioned policies or re-score saved text without rerunning inference. Verify portable bundles that link paired behavioural evidence to a structurally measured checkpoint pair.
- Require exact token and attention-mask alignment for model representation comparisons. Revise runner uncertainty, regression gates and failure handling. See the [measurement rules](VALIDATION.md).
- Require Python 3.11 or newer. Core caches use JSON-only SQLite. Existing cached scores are recomputed. The optional inference stack uses Transformers 5. [Migration guide](MIGRATION.md)

## 2.0.2 — Download badge

- Shows package downloads in the README

## 2.0.1 — Packaging fixes

- Cleaner docs and release builds

## 2.0.0 — Major fixes

- Safer evaluation and report handling
- More reliable metrics and cache results
- Better packaging, CLI, MCP, and tests
