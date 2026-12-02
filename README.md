# FineTuneCheck

FineTuneCheck evaluates a fine-tuned language model alongside its base model. Run local inference on the same prompts, inspect regressions and check which capabilities the model retained. You can also compare saved evaluations from FineTuneCheck or Inspect AI and measure how often monitors and judges disagree with reference labels.

[![CI](https://img.shields.io/github/actions/workflow/status/shuhulx/FineTuneCheck/ci.yml?branch=main&style=flat&label=CI)](https://github.com/shuhulx/FineTuneCheck/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/finetunecheck?style=flat)](https://pypi.org/project/finetunecheck/)
[![Python](https://img.shields.io/pypi/pyversions/finetunecheck?style=flat)](https://pypi.org/project/finetunecheck/)
[![License](https://img.shields.io/pypi/l/finetunecheck?style=flat)](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/LICENSE)
[![Stable status](https://img.shields.io/pypi/status/finetunecheck?style=flat)](https://pypi.org/project/finetunecheck/)
[![PyPI downloads](https://static.pepy.tech/badge/finetunecheck)](https://pepy.tech/project/finetunecheck)

## Installation

FineTuneCheck 3.0.2 supports Python 3.11, 3.12 and 3.13. Install the core package to work with saved results:

```sh
python -m pip install "finetunecheck==3.0.2"
```

For local model inference with Transformers and PEFT, install the inference extra:

```sh
python -m pip install "finetunecheck[inference]==3.0.2"
```

Inspect AI logs require the `inspect` extra. vLLM 0.34.0 pins an incompatible Torch version. The optional GGUF backend can install DiskCache 5.6.3, which has an unresolved advisory involving untrusted cache contents. See the [installation guide](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/MIGRATION.md#optional-inference-backends) for backend requirements and exposure details.

## Quick start

Try a comparison without downloading any models. Run this in a directory where `evaluation-demo` does not yet exist:

```sh
ftcheck demo evaluation-demo
```

Open `evaluation-demo/comparison.html` to compare the answers side by side. One answer changed from `yes` to `YES`. Exact-match scoring flags a regression. A case-insensitive scorer accepts both answers. The demo saves both policy decisions so you can see why the verdict changed.

## Evaluate two models

With the inference extra installed, point `base_model` and `finetuned_model` at local Transformers model directories. This CPU example scores two prompts from each of two categories. Both use built-in scoring rules.

```python
from finetunecheck import EvalRunner
from finetunecheck.config import EvalConfig

config = EvalConfig(
    base_model="models/base",
    finetuned_model="models/fine-tuned",
    general_probes=["math", "classification"],
    num_samples=2,
    max_tokens=16,
    device="cpu",
    cache_baseline=False,
)
result = EvalRunner(config).run()
for name in config.general_probes:
    print(name, result.base_scores[name].mean_score, result.ft_scores[name].mean_score)
```

Use `ftcheck list-probes` to see the bundled categories. The 147 examples across 12 categories are smoke tests, including the refusal checks. Choose representative tasks and reference answers for your own evaluation. Subjective probes require a separate judge. Code-execution probes require an isolated executor supplied by the caller.

## Features

- **Regression and forgetting analysis.** Check for signs of catastrophic forgetting by comparing performance on target tasks and other capabilities. Inspect per-category scores, backward transfer and capability retention.
- **Saved comparisons.** Match examples across native results or supported Inspect AI logs. Inspect individual answers, failures and missing scores in HTML or JSON. Follow changes across a sequence of checkpoints. [Saved evaluations](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/saved.md) · [Checkpoint comparisons](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/trajectory.md)
- **Statistics.** Compute paired score differences, bounds for missing outcomes and uncertainty intervals when the sampling design supports them. [Statistical assumptions](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/saved.md#statistical-interpretation)
- **Regression policies for CI.** Rescore recorded answers and apply a policy for regressions, failures and coverage. The exit code distinguishes a violation from insufficient evidence. [Commands and exit codes](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/research-ci.md)
- **Monitors and judges.** Set a decision threshold on calibration data, measure false alarms and misses on held-out data, and inspect disagreements or abstentions against separate reference labels. [Thresholds](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/monitor.md) · [Judge evaluation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/reliability.md)

To apply the quick-start policy to the rescored answers in CI, run:

```sh
ftcheck policy evaluation-demo/policy.json evaluation-demo/rescored.json -o decision.json
```

## Research examples

[EvilMath reproduction](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/evilmath.md). Two text monitors disagreed on 21 of 159 filtered QwQ-32B examples. On those 21, the monitor that saw both reasoning and the final answer matched the authors’ reference label 13 times. The reasoning-only monitor matched it eight times. Across all 159 examples, that difference raised agreement from 134 to 139. The labels describe a change in answer correctness under the experiment’s manipulation. They do not establish intent. The reproduction matched all 18 rounded entries in the published table.

<img src="https://raw.githubusercontent.com/shuhulx/FineTuneCheck/v3.0.2/docs/images/evilmath-disagreements.png" alt="EvilMath: among 21 disagreements, reasoning alone matched the outcome label eight times and reasoning plus the answer matched it 13 times." width="480">

[ASVspoof threshold evaluation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/monitor.md#reanalyse-published-scores). A threshold selected on calibration data flagged one of 12 genuine trials (8.3%). The same threshold flagged eight of 15 genuine trials (53.3%) on held-out speakers. These small groups contain repeated trials from individual speakers, so the percentages describe the selected trials.

<img src="https://raw.githubusercontent.com/shuhulx/FineTuneCheck/v3.0.2/docs/images/asvspoof-false-alarms.png" alt="ASVspoof false alarm rates at a fixed threshold: one of 12 genuine calibration trials and eight of 15 genuine held-out trials." width="480">

[Figure data and plotting instructions](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/figures.md)

## Experimental features

[Monitor transfer and matched interventions](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/research.md) compare outcomes across checkpoints and experimental conditions. In the [Pythia-70M example](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/pythia-study.md), a matched zeroing intervention changed mean two-choice probability by about +0.00109 on 12 fixed items. The study covered one model family and had no retrained monitor for comparison. Deep diagnostics, including representation and spectral comparisons, are also experimental.

## Documentation

[CLI and Python API](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/contracts.md) · [Metric definitions and validation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/VALIDATION.md) · [Limitations](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/LIMITATIONS.md) · [Migration](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/MIGRATION.md) · [Changelog](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/CHANGELOG.md)

To inspect the underlying checkpoint weights, see [MergeLens](https://github.com/shuhulx/MergeLens). The [linked report guide](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/docs/study.md) shows how to review a weight comparison alongside the corresponding evaluation.

## Citation and contributing

Use [CITATION.cff](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/CITATION.cff) to cite FineTuneCheck and cite the original sources for any datasets you use. See the [contribution guide](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/CONTRIBUTING.md) for development setup and tests. FineTuneCheck is licensed under [Apache 2.0](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.2/LICENSE).
