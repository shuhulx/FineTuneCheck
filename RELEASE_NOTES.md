# FineTuneCheck 3.0.2

HTML reports bring comparisons and figures forward and keep detailed source records available for inspection.

The README now plots measured monitor results for EvilMath and ASVspoof. The [figure guide](docs/figures.md) lists the underlying counts and explains how to reproduce the plots.

## FineTuneCheck 3.0.0.post1

This documentation update adds a CPU inference example, clarifies optional backend requirements and makes report previews available on PyPI. It retains the 3.0.0 evaluation methods, dependencies and supported Python versions.

## FineTuneCheck 3.0.0

Review model changes on matched examples, inspect individual regressions and measure monitor errors against a separate reference. Version 3.0 reads native results and a documented subset of Inspect logs without running a model. Reports retain observation IDs, failures, coverage and the settings used to score each arm.

The documented CLI commands, Python entry points and versioned evidence formats are stable in 3.x. Scientific conclusions depend on the evaluation protocol and cohort. [Supported interfaces](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/contracts.md)

- Compare saved evaluations, bound missing outcomes and follow a checkpoint across successive comparisons.
- Calibrate a monitor threshold once, then apply it to disjoint held-out scores. Inspect paired monitor disagreements, class-specific judge errors and abstentions.
- Use experimental offline methods for monitor transfer, matched intervention outcomes and a five-part Pythia study. These reports retain coverage, thresholds, control bindings and design limitations. [Research methods](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/research.md) · [Study verifier](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/pythia-study.md)
- Re-score recorded text under a versioned rule and evaluate a policy against the resulting ledger. Bind compatible structural and behavioural evidence in a portable bundle protected by a separately recorded digest.

The [EvilMath example](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/evilmath.md) reproduces the published aggregate monitoring table. The [ASVspoof example](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/monitor.md) illustrates a calibration target that held-out data did not sustain. The reported rates apply to those selected cohorts.

Python 3.11 or newer is required. Legacy score caches are recomputed. Review the [migration guide](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/MIGRATION.md) before comparing results across versions. To try a synthetic paired evaluation with a core installation, run `ftcheck demo evaluation-demo` in a directory where `evaluation-demo` does not yet exist.
