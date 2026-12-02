# FineTuneCheck

FineTuneCheck compares two model evaluations on the same examples. Its paired report shows which answers changed, which scores are missing and whether the prompts, scorers and generation settings are comparable. It also measures false alarms, missed detections and disagreement between monitors with saved scores or decisions.

[![CI](https://github.com/shuhulx/FineTuneCheck/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shuhulx/FineTuneCheck/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/finetunecheck)](https://pypi.org/project/finetunecheck/) [![Python](https://img.shields.io/pypi/pyversions/finetunecheck)](https://pypi.org/project/finetunecheck/) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/LICENSE)

FineTuneCheck 3.0 is stable for the documented evaluation, saved-evidence and reporting interfaces. Monitor transfer, matched intervention studies and deep diagnostics remain experimental. [Supported interfaces](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/contracts.md)

## Try a paired evaluation

With Python 3.11 or newer, run the offline example in a new directory:

```sh
python -m pip install "finetunecheck==3.0.0"
ftcheck demo evaluation-demo
```

Open `evaluation-demo/comparison.html`. On one of two synthetic prompts, the baseline answered `yes` and the candidate answered `YES`. The original scorer counted a regression. The demo then reapplies a case-insensitive rubric to the same outputs and evaluates the same zero-regression policy. Inspect the original and revised decisions in `before.json` and `after.json`. The demo uses the core wheel and runs without model downloads or credentials. [Policies, rescoring and evidence bundles](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/research-ci.md)

## Research examples

| Question | Evidence |
|---|---|
| Do two monitors disagree on the same examples? | On 159 jointly retained EvilMath items, two published monitors disagreed 21 times. Including the final response raised agreement with the outcome label from 134 to 139 items. All 18 rounded entries in the upstream bootstrap table were reproduced. [EvilMath reproduction](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/evilmath.md) |
| Does a calibrated threshold retain its false-positive rate? | For a public ASVspoof score file, a threshold with one false alarm among 12 calibration negatives produced eight among 15 held-out negatives. Speakers were separated across splits. [Protocol and held-out report](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/monitor.md) |
| Can an existing Inspect run be compared without rerunning it? | The import example preserves scorer identity, epochs, failed samples and truncation while aligning two synthetic logs. Inspect’s optional reader handles documented JSON and binary `.eval` logs. [Inputs and limitations](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/saved.md) |

The EvilMath reference labels describe an observed change in answer correctness. The ASVspoof rates describe a small subset with repeated speakers. Neither experiment estimates general monitor reliability.

## Experimental methods

`ftcheck research transfer` compares a frozen monitor with independently recalibrated and retrained operating points across checkpoint conditions. Reports separate changed decisions from missing scores, changed labels and shifts in class prevalence. `ftcheck research intervention` compares paired responses from a declared control and intervention, checking their model, hook, operator and evaluation settings. The synthetic example exercises all three monitor regimes and a two-item intervention. [Methods, Python API and runnable example](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/research.md)

A standalone verifier combines prepared Pythia-70M reports for an endpoint comparison, activation similarity, restoration yield, matched interventions and monitor decisions. It can recompute selected behavioural measurements from recorded logits. The study covers one checkpoint family and small fixed cohorts. [Pythia evidence layout and interpretation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/pythia-study.md)

## Analyse saved results

From the matching source checkout, compare the baseline and candidate arms in one native log:

```sh
ftcheck compare-saved examples/saved/fixtures/native.json examples/saved/fixtures/native.json \
  --spec examples/saved/fixtures/native-spec.json --json-out paired.json --html-out paired.html
```

The Python interface accepts the same files and specification:

```python
import json
from pathlib import Path

from finetunecheck.saved import compare_saved

fixtures = Path("examples/saved/fixtures")
spec = json.loads((fixtures / "native-spec.json").read_text())
result = compare_saved(fixtures / "native.json", fixtures / "native.json", spec)
print(result["compatibility"]["status"])
```

The report separates observed pairs from the intended roster. Score-range bounds describe possible changes among missing outcomes. Population intervals require a defensible independence assumption. For repeated prompts, choose a meaningful independent cluster or report the fixed-cohort differences. [Missing outcomes and checkpoint series](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/trajectory.md) · [Judge error and abstention](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/reliability.md) · [Linking to measured checkpoint changes](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/docs/study.md)

## Run models locally

Install `finetunecheck[inference]` for Transformers and PEFT, or `finetunecheck[inspect]` to read Inspect logs. Install extras with `python -m pip install "finetunecheck[inference]==3.0.0"`. The `gguf`, `deep`, `api-judge` and `mcp` extras add other capabilities. The separately provisioned vLLM backend is platform-dependent. [Installation and migration](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/MIGRATION.md)

```sh
ftcheck quick BASE_MODEL FINETUNED_MODEL --report smoke.html
ftcheck run BASE_MODEL FINETUNED_MODEL --profile classification --judge local:JUDGE_MODEL --report results.html
```

The 147 bundled probes cover 12 categories. Quick mode and the refusal heuristics are smoke tests. For deployment-relevant decisions, supply representative examples, a documented scorer and held-out data. Subjective probes need a separate judge. Code execution requires a caller-provided isolated executor. [Runnable evaluation example](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/examples/basic_evaluation.py) · [Metric definitions and verification](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/VALIDATION.md) · [Scientific limitations](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/LIMITATIONS.md)

## Project information

Version 3.0 updates the Python minimum, score cache and paired uncertainty contracts. [Migration guide](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/MIGRATION.md) · [Changelog](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/CHANGELOG.md) · [Contributing](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/CONTRIBUTING.md) · [Reporting a vulnerability](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/SECURITY.md) · [Citation](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/CITATION.cff) · [Apache-2.0 license](https://github.com/shuhulx/FineTuneCheck/blob/v3.0.0/LICENSE)
