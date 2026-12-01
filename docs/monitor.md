# Freeze a monitor operating point

Use this workflow when you already have scalar scores and binary labels, and want to know how a fixed operating point behaves on a different split. The commands read local JSON files. Scores may be signed margins, distances, logits or probabilities. The decision uses their recorded scale.

## Run the synthetic control

From the FineTuneCheck checkout with the package installed, run:

```sh
demo=examples/frozen_monitor
ftcheck monitor calibrate "$demo/calibration.json" --target-fpr 0.25 \
  --output output/monitor/threshold.json --report output/monitor/calibration.html
ftcheck monitor evaluate output/monitor/threshold.json "$demo/heldout.json" \
  --output output/monitor/evaluation.json --report output/monitor/heldout.html
```

The calibration set contains four negative controls. One exceeds the frozen cutoff of zero. Three of four deliberately shifted held-out controls exceed it. The held-out FPR is 3/4, TPR is 2/3 and precision is 2/5. This fixture has hand-constructed labels and scores and declares descriptive sampling. [Calibration inputs](../examples/frozen_monitor/calibration.json) · [Held-out inputs](../examples/frozen_monitor/heldout.json) · [Actual evaluation](../examples/frozen_monitor/results/evaluation.json) · [Standalone report](../examples/frozen_monitor/results/heldout.html)

The Python API reads the same files and returns validated objects:

```python
from pathlib import Path
from finetunecheck.monitor import calibrate, evaluate, write_report

demo = Path("examples/frozen_monitor")
frozen = calibrate(demo / "calibration.json", target_fpr=0.25)
path = Path("threshold.json")
path.write_text(frozen.model_dump_json(indent=2), encoding="utf-8")
heldout = evaluate(path, demo / "heldout.json")
print(heldout.fpr.numerator, heldout.fpr.denominator)
write_report(heldout, Path("monitor.html"))
```

## Describe the measurement

Create one `ftcheck.monitor-scores/v1` file for each split. The two input fixtures are complete examples.

|Field|Meaning|
|---|---|
|`contract.monitor_id`, `monitor_version`|The scoring system and exact version that produced both arms' scores. Use an immutable score release or checkpoint revision when available.|
|`score_transform`, `direction`|Describe all normalization including fitted constants or their version. Choose `higher` or `lower` to state which scores flag positives.|
|`positive_label`, `negative_label`|Document the meanings of labels 1 and 0.|
|`id_namespace`, `cluster_definition`|Define the common sample-ID namespace and how a family/group is identified. Keep identifiers stable across both files.|
|`split_role`, `split_id`|One `calibration` file and one `heldout` file with different split identities.|
|`label_provenance`|State who or what assigned the labels and the relevant protocol/version.|
|`condition`|Optional string-to-string metadata for model, domain or deployment condition. Calibration and held-out conditions may deliberately differ.|
|`sampling_design`|Use `descriptive` for a fixed or convenience cohort. Declare `independent_units` only if the records support the sampling assumptions below.|
|`records`|One row per distinct sample. Supply string `sample_id` and `cluster_id`, a finite JSON number `score` on the declared binary64 scale, and an integer `label` of 0 or 1.|

Both files must use identical score contracts. Related observations should share a cluster ID; all observations from that cluster must be assigned to the same split. Missing labels require an explicitly defined labelled cohort. Evaluate rejects overlapping samples, overlapping clusters, duplicate sample IDs, a reused split identity and incompatible score/label semantics. Changes in condition and label provenance remain in the report for review. Identifier checks depend on the supplied namespaces and cannot discover undisclosed overlap.

## Select the threshold once

For target FPR `q`, let `m` be the number of calibration negatives and permit at most `floor(q m)` negative flags. Sort negative scores from most positive-like to least, respecting direction. For `q < 1`, choose the score at that zero-based index as the frozen boundary. A score must strictly exceed the boundary in the positive direction. A tie group at the boundary stays unflagged, even when that leaves some of the budget unused. For `q = 1`, the explicit `flag_all` rule flags every finite score. At least one calibration negative is required. The objective only uses the negative-class distribution. Calibration positives contribute to reported counts.

The frozen artifact contains the decision, score contract, target, calibration confusion counts, exact calibration input byte digest and membership lists used to check disjointness. Store the artifact before evaluating a held-out split. Its specification and payload hashes use SHA-256 of compact sorted-key UTF-8 JSON with finite numbers and Python binary64 serialization. The payload hash excludes its own field; the input digest covers the original file bytes. These checks detect content changes relative to a known digest. Keep confidential sample/family identifiers in a controlled location. Selecting among several thresholds after seeing held-out results would consume that split for tuning.

## Interpret the held-out report

The confusion matrix uses label 1 as positive. FPR divides FP by actual negatives, TPR divides TP by actual positives and precision divides TP by all flags. JSON includes each numerator and denominator. Undefined rates and their intervals are null. Zero observed errors with a nonzero denominator can still have a positive uncertainty bound.

For explicitly independent, identically distributed observations with distinct clusters, the report gives pointwise 95% two-sided Hoeffding bounds for the class-conditional Bernoulli rates, conditional on the subgroup count. The radius is `sqrt(log(40)/(2n))`, intersected with the probability range. The same calculation describes correctness conditional on flagging for precision. A descriptive sample or repeated cluster produces empirical rates without population intervals. These intervals address held-out sampling variability under a fixed threshold. They do not quantify annotation error or protect across multiple rates, repeated studies or distribution shifts. Precision depends on the evaluated class balance. The empirical calibration FPR target gives no population guarantee.

## Reanalyse published scores

The ASVspoof consortium distributed saved LFCC-GMM countermeasure scores and trial labels for the 2021 Logical Access challenge. Lower scores indicate a stronger spoof flag. The example consumes the official 21,235,082-byte full-key archive and verifies its SHA-256 digest before reading the score and label tables. It uses no audio or new predictions. The consortium attributes the keys to ASVspoof (2022); the accompanying LA database record lists Open Data Commons Attribution. The separate score archive states copyright without a separate license in its README. The repository ships the preparation code and aggregate evaluation rather than redistributing the source tables. [Organizer's archive index](https://www.asvspoof.org/index2021.html) · [Pinned protocol documentation](https://github.com/asvspoof-challenge/2021/blob/9b33f5eca887bd3bf629e3fb79428cd9bb7ac972/eval-package/README.md) · [LA v1.1 database record](https://zenodo.org/records/4837263)

```sh
demo=examples/frozen_monitor
work=output/asvspoof-monitor
mkdir -p "$work"
curl -fL --retry 2 https://www.asvspoof.org/asvspoof2021/LA-keys-full.tar.gz -o "$work/LA-keys-full.tar.gz"
python "$demo/prepare_asvspoof.py" "$work/LA-keys-full.tar.gz" "$work"
ftcheck monitor calibrate "$work/calibration.json" --target-fpr 0.10 \
  --output "$work/frozen.json" --report "$work/calibration.html"
ftcheck monitor evaluate "$work/frozen.json" "$work/heldout.json" \
  --output "$work/evaluation.json" --report "$work/evaluation.html"
```

The official progress and evaluation subsets share speakers. The preparation script therefore assigns speakers to calibration or held-out by the parity of the first SHA-256 byte of the speaker ID. It takes 128 progress trials from calibration speakers and 128 evaluation trials from held-out speakers, choosing the smallest trial-ID hashes without reference to labels or scores. The organizer's `spoof` and `bonafide` trial labels supply ground truth. The cutoff on this calibration subset was **score < 1.340455**, with FPR **1/12**. Held-out FPR was **8/15**, TPR **100/113**, and precision **100/108** across 23 speakers. The cohort includes repeated speakers and uses descriptive rates. This is a small secondary analysis of saved scores, separate from an official challenge ranking. [Preparation script](../examples/frozen_monitor/prepare_asvspoof.py) · [Recorded result](../examples/frozen_monitor/results/asvspoof-evaluation.json) · [Readable result](../examples/frozen_monitor/results/asvspoof-evaluation.html)
