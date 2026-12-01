# Compare saved evaluations

Use this workflow to compare one task and one scalar scorer from two local artifacts. It can also compare the original base and fine-tuned arms in a single FineTuneCheck result. The loader reads stored records. It never loads a checkpoint, contacts a model endpoint, retries a task, runs recorded tools or recalculates a score. The HTML report opens offline.

## Run the native fixture

From the FineTuneCheck checkout with the package installed, run:

```sh
ftcheck compare-saved examples/saved/fixtures/native.json examples/saved/fixtures/native.json \
  --spec examples/saved/fixtures/native-spec.json \
  --json-out output/native-ledger.json --html-out output/native.html
```

This labelled synthetic fixture has five planned prompts, four matched observations, and three successfully scored pairs. It includes an improvement, a regression, a scored truncated answer, a judge error and an absent candidate record. Open a row in the HTML report to compare prompts, answers, explanations, statuses and references. The JSON retains the validated native verdict, including detailed judge evidence. New runner logs store the original input and reference in verdict details. If an old log omitted them the reader reports missing information.

The two paths may differ. The default selectors use `base_scores` from the first result and `ft_scores` from the second. To compare the fine-tuned arms of two saved runs use `"arms": {"baseline": {"source_arm": "ft"}, "candidate": {"source_arm": "ft"}} `. Supported native input is the current exported EvalResults JSON schema `2.0.0`. Aggregate-only results lack the verdict-to-sample associations this workflow needs. Counts or a positional vector of scores cannot reconstruct that ledger.

## Import Inspect logs

Use Python 3.11+ and the pinned optional reader. Native analysis has no Inspect or inference dependency.

```sh
python -m pip install '.[inspect]'
ftcheck compare-saved examples/saved/fixtures/baseline.json examples/saved/fixtures/candidate.eval \
  --spec examples/saved/fixtures/inspect-spec.json \
  --json-out output/inspect-ledger.json --html-out output/inspect.html
```

Both files are synthetic fixtures written with Inspect AI 0.3.292. The importer uses its public `read_eval_log` on a local bytes stream, resolves recorded core attachments and reads v2 JSON or .eval. It preserves typed sample IDs, epochs, the selected scorer, other recorded scores, raw input, answer choices, targets, model output, errors, limits and scorer explanations. No recorded expression is evaluated. Only finite scalar numbers, booleans and the Inspect codes C and I map to numeric scores. Other label/structured-score types retain their recorded value with unsupported status. A sample-level failure takes precedence over any attached score. Inspect inputs require an explicit numeric score range. Select a scorer by name if multiple appear. The reader limits input files and the estimated uncompressed .eval archive to 64 MiB each. Python object expansion and generated report sizes add memory overhead. [Inspect log reference](https://inspect.aisi.org.uk/eval-logs.html)

The Inspect fixture contains two scorers and two epochs of two independent sample IDs. The selected scorer has three successful pairs from two sample IDs. One failed score stays in the ledger. To regenerate the input files, use:

```sh
python examples/saved/generate_native.py output/saved-fixtures
python examples/saved/generate_inspect.py output/saved-fixtures
```

## Comparison specification

The specification JSON accepts the following fields. Unknown fields raise an error.

|Field|Meaning|
|---|---|
|`purpose`|Use `weights` for an interpretation conditional on fixed evaluation settings, or `system` for end-to-end differences.|
|`task`, `scorer`|One scalar endpoint. A unique task and scorer can be inferred. Specify a task when a native arm contains multiple categories.|
|`direction`, `score_range`|Use `higher` or `lower` and a finite increasing range. Native verdicts default to [0,1].|
|`independent_unit`|Use `sample` or `cluster`. The latter needs cluster membership from metadata or the roster.|
|`assume_independent`|Explicit sampling-design assertion, default false. A complete engineering smoke suite can be a fixed convenience set.|
|`roster`|Optional planned list of objects with `sample_id`, `epoch` (default 1), `condition` (default empty string), and optional `cluster_id`.|
|`available_pairs`|Default false. True permits a descriptive mean over successfully observed pairs, conditional on availability.|
|`confidence`, `margin`|Confidence defaults to 0.95. Margin is a nonnegative practical change in the original score units, default zero.|
|`arms.baseline`, `arms.candidate`|Each arm may declare `format` (native or inspect), native `source_arm`, and the optional `protocol` object below.|
|`weight_content_sha256` within an arm|Optional externally supplied MergeLens logical tensor-content binding. The ledger cannot verify the weights used by a historical evaluation. The separate source SHA-256 identifies the bytes actually read.|

`protocol` can supply missing dataset identity/version, tokenizer identity, template identity (e.g. `"plain-text-v1"`), generation configuration, judge/rubric, and evaluation settings. Declarations are recorded separately and cannot replace conflicting logged values. Use stable identities for the **actual** settings; assigning matching labels to unknown settings cannot establish comparability. Native task version uses probe version, and dataset version uses the saved content digest of the selected probe when available. Inspect log metadata can supply `dataset_version`, `tokenizer`, and `template`. A dataset name alone cannot establish that its contents match.

Task, task version, dataset, dataset version, typed sample ID, epoch, shared condition and scorer form the pairing key. Per-arm generation settings remain separate. Two distinct Inspect epochs survive as distinct observations. Native producers that record repeats can place epoch, condition and cluster_id in verdict details. For Inspect these grouping fields can be carried in sample metadata. Encode any additional shared filter in condition before export. Ambiguous duplicates fail validation. Different prompts or known reference targets within a matched unit are conflicts.

The native runner's preselected prompt roster and Inspect's unfiltered dataset-ID list with epoch count can identify planned observations. A category's verdict IDs alone do not prove what was intended. For filtered or conditional Inspect logs, supply a roster from the study design. With no common declared or logged roster, completeness beyond supplied logs stays unknown. Counts separate planned, observed, matched, missing, unscored, conflicted and successfully scored records. A stored score for a truncated answer remains usable for the observed capped-generation system and is flagged; unknown truncation stays unknown.

For weight comparisons, logged or explicitly supplied task, dataset, scorer, tokenizer, template, generation and evaluation conditions must agree before inference. System comparisons retain per-arm differences and describe the observed systems. They still require a comparable task, dataset and scoring protocol. Inspect solver/model arguments and plans are retained where recorded. Missing or incompatible metadata keeps the evidence view usable but can withhold inference.

## Statistical interpretation

The ledger stores the raw candidate-minus-baseline delta and a direction-adjusted effect, where positive favours the candidate. Each independent unit gets equal weight after averaging its paired epochs and conditions. A declared family shared by multiple samples blocks sample-level inference until the cluster policy is selected. Scores from multiple scorers are never pooled.

With independently sampled units, complete matches, a common roster and compatible protocols, the reader reuses the runner's two-sided Hoeffding calculation. For score range width w, n independent units and confidence 1−α, the radius is w × sqrt(2 log(2/α)/n), intersected with the possible mean-difference range [−w,w]. At n=8 for scores in [0,1] the 95% radius is about 0.9603. Intervals entirely beyond the signed practical margin support improvement or regression. An interval entirely within a positive declared margin supports a within-margin result under the sampling assumptions. An interval spanning zero alone does not establish equivalence. Individual rows remain exploratory.

A separate finite-roster bound assigns each missing arm score its allowed range, uses known scores on the available side, and averages with the same cluster weighting. That bound describes the recorded cohort. It has no confidence level. If the roster, alignment or cluster structure cannot support this calculation, the value is null. Neither calculation measures judge bias or recovers unlogged outcomes.

```python
import json
from pathlib import Path
from finetunecheck.saved import compare_saved
from finetunecheck.saved.report import write_report

fixtures = Path("examples/saved/fixtures")
spec = json.loads((fixtures / "native-spec.json").read_text())
report = compare_saved(fixtures / "native.json", fixtures / "native.json", spec)
write_report(report, "output/native-ledger.json", "output/native.html")
```

The versioned output records each source digest, native arm selector or Inspect single-model role, producer/reader information, per-arm protocol, counts, statistical assumptions and the sample ledger. Each record has a locator within the parsed source identified by its digest. The report repeats potentially sensitive prompts, outputs and scorer explanations. Store it under the same access controls as the original evaluation.
