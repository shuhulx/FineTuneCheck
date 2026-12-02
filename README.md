# FineTuneCheck

**See what changed after fine-tuning, one example at a time.** FineTuneCheck compares paired model evaluations, surfaces regressions and missing scores, and shows whether both runs used comparable settings. Use saved results to review a checkpoint or measure when a monitor raises false alarms or misses detections.

[![CI](https://github.com/shuhulx/FineTuneCheck/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shuhulx/FineTuneCheck/actions/workflows/ci.yml?query=branch%3Amain)
[![PyPI](https://img.shields.io/pypi/v/finetunecheck?cacheSeconds=300&label=PyPI)](https://pypi.org/project/finetunecheck/)
[![Python versions](https://img.shields.io/pypi/pyversions/finetunecheck?cacheSeconds=300&label=Python)](https://pypi.org/project/finetunecheck/)
[![License](https://img.shields.io/pypi/l/finetunecheck?cacheSeconds=300&label=License)](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/LICENSE)
[![Development status](https://img.shields.io/pypi/status/finetunecheck?cacheSeconds=300&label=Status)](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/contracts.md)
[![PyPI downloads](https://pepy.tech/badge/finetunecheck)](https://pepy.tech/projects/finetunecheck)

[Quick demo](#try-the-demo) · [Documentation](#documentation) · [Release notes](https://github.com/shuhulx/FineTuneCheck/releases/tag/v3.0.0) · [MergeLens](https://github.com/shuhulx/MergeLens)

## Try the demo

Use Python 3.11 or newer. Run the demo where `evaluation-demo` does not already exist.

```sh
python -m pip install "finetunecheck==3.0.0"
ftcheck demo evaluation-demo
```

Open `evaluation-demo/comparison.html`. The synthetic example compares `yes` with `YES` under a case-sensitive scorer, then applies a case-insensitive rubric to the same recorded answers. The first scoring violates the zero-regression policy, and the revised scoring satisfies it. Inspect the decisions in `before.json` and `after.json`. The core demo runs offline after installation and needs no model weights or credentials. [Demo workflow and evidence bundles](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/research-ci.md)

![Synthetic saved evaluation report showing a mean change of −0.5 across two paired items and no sampling interval](docs/images/paired-evaluation.png)

## What you can do

- **Compare saved runs.** Align native and supported Inspect logs, review individual changes and check scoring and prompt compatibility. Track missing results and checkpoint-to-checkpoint changes.
- **Test monitors and judges.** Freeze a threshold on calibration data and apply it to held-out scores. Inspect false alarms, missed detections, disagreements and abstentions.
- **Review changes in CI.** Re-score existing outputs, apply a regression policy and keep a digest-bound evidence bundle for review.

FineTuneCheck 3.0 provides stable CLI commands, Python entry points and evidence formats for the documented evaluation and reporting workflows. Monitor transfer, matched interventions and deep diagnostics are experimental. [Supported interfaces](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/contracts.md)

## Research examples

| Example | What the evidence showed |
| --- | --- |
| [EvilMath monitor agreement](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/evilmath.md) | Two monitors disagreed on 21 of 159 jointly retained items. Including the final response increased agreement with an answer-correctness proxy from 134 to 139 items. The reproduction matched all 18 rounded entries in the published bootstrap table. |
| [ASVspoof threshold evaluation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/monitor.md) | A frozen threshold raised one false alarm among 12 calibration negatives and eight among 15 held-out negatives, despite separating speakers across splits. These small cohorts include repeated speakers within splits. |
| [Experimental Pythia-70M study](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/pythia-study.md) | A matched zeroing intervention changed mean two-choice probability by about +0.00109 on 12 fixed items. The study used one model family, and a retrained monitor was unavailable. |

![ASVspoof held-out monitor report showing eight false alarms among 15 negatives](docs/images/held-out-monitor.png)

Read these results in the context of their cohorts and reference labels. General monitor reliability and mechanistic necessity require separate evidence. Score-range bounds describe possible changes among missing outcomes. Population intervals require a defensible independence assumption, especially with repeated prompts or speakers. [Scientific limitations](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/LIMITATIONS.md) · [Metric definitions and validation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/VALIDATION.md)

## Documentation

| Task | Start here |
| --- | --- |
| Compare existing evaluations | [Saved results, CLI and Python examples](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/saved.md) · [Checkpoint series and missing outcomes](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/trajectory.md) |
| Evaluate monitors and judges | [Frozen thresholds](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/monitor.md) · [Judge errors and abstention](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/reliability.md) |
| Run local inference | [Installation and migration](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/MIGRATION.md) · [Runnable evaluation example](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/examples/basic_evaluation.py) |
| Explore experimental methods | [Monitor transfer and matched interventions](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/research.md) · [Link evaluations to checkpoint measurements](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/study.md) |

### Optional dependencies

Use `finetunecheck[inspect]` for documented JSON and binary Inspect logs, and `finetunecheck[inference]` for Transformers and PEFT. The 147 bundled probes across 12 categories and the refusal heuristics are smoke tests. Use representative examples, a documented scorer and held-out data for deployment decisions. Subjective probes require a separate judge, and code execution requires a caller-provided isolated executor.

- **vLLM.** The `all` extra omits vLLM. Public vLLM 0.34.0 pins Torch 2.14.0, which conflicts with FineTuneCheck’s patched Torch requirement. The vLLM backend requires a separately provisioned compatible environment. GPU inference was outside release validation. [Installation and migration](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/MIGRATION.md)
- **GGUF.** The optional `gguf` and `all` extras can install DiskCache 5.6.3 through llama-cpp-python. That version has an unresolved advisory involving untrusted cache contents. FineTuneCheck disables the optional GGUF model cache by default. The dependency remains installed and exposure varies by deployment. GGUF runtime execution was outside release validation. The core package supports offline evaluation without this dependency. [DiskCache advisory](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v)

## Related project

[MergeLens](https://github.com/shuhulx/MergeLens) compares what changed in model weights. Use it alongside FineTuneCheck to inspect structural changes and evaluate what changed in model responses.

[Changelog](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/CHANGELOG.md) · [Contributing](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/CONTRIBUTING.md) · [Security](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/SECURITY.md) · [Citation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/CITATION.cff)
