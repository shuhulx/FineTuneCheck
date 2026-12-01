# Offline binary monitor comparisons and judge reliability

These commands answer two questions on a fixed set of labeled items. How often do two producers make different decisions, and which one agrees with the reference? Which reference classes does a judge misclassify or abstain on? They read local files and never call a judge or change an operating point.

From the repository root, run the descriptive fixture with an installed FineTuneCheck CLI.

```sh
ftcheck reliability decisions examples/reliability/left.json examples/reliability/right.json examples/reliability/reference.json -o ftcheck-decisions.json
ftcheck reliability judge examples/reliability/judge.json examples/reliability/reference.json -o ftcheck-judge.json
```

The seven synthetic references include three positives. The left and right producers disagree on four items. Their false-positive rates are 3/4 and 2/4 and their recalls are 2/3 and 1/3. The judge labels five items, misclassifies one positive and one negative, and abstains on one of each class. These fixtures check arithmetic and format handling.

## Frozen score monitors

```sh
ftcheck monitor calibrate left-cal.json --target-fpr 0.05 -o left-rule.json
ftcheck monitor calibrate right-cal.json --target-fpr 0.05 -o right-rule.json
ftcheck reliability monitors left-rule.json left-test.json right-rule.json right-test.json reference.json -o paired.json
```

Each producer must match its own [frozen monitor contract](monitor.md). Each calibration sample and cluster roster must be disjoint from the held-out roster. Both held-out files must agree on the named condition, split ID, ID namespace, class meanings and cluster definition. Every held-out sample must match the independently supplied reference label and cluster. IDs carry the alignment across arbitrary file order. Results include the frozen thresholds, each calibration specification and source fingerprints. A difference between producers also reflects any differences in calibration sample, target or score transformation. For a controlled comparison, hold the calibration population and target fixed.

For sources that publish binary decisions without calibration artifacts, use `decisions`. Its output records that the upstream operating points are unverified. It requires two full decision rosters. Each input to `decisions` and `judge` uses the [decision fixture format](../examples/reliability/left.json). Supply a version or source revision and document the decision rule in `rubric`. A null decision explicitly records a judge abstention. For paired comparisons, resolve abstentions through a prespecified policy before invoking the command or analyze coverage separately.

## Independent reference labels

Use the [reference fixture format](../examples/reliability/reference.json). Supply a binary label per unique sample ID, the sampling cluster, class meanings, source and any predeclared subgroup labels. A reference file must describe how labels were obtained independently of the decisions, including any outcome proxy, structural negatives or adjudication. The software verifies label values, declared split and matching identities. It cannot authenticate blinding, annotation independence, completeness relative to the original source, training-set exclusion, or the truth of a reference label. Fixed decision files carry a split identifier but provide no calibration roster. Reports retain IDs and disagreement records for local inspection, so use an appropriate artifact-sharing policy.

## Estimands and uncertainty

The confusion matrix contains true/false positives/negatives and class-specific abstentions. TPR (recall) and the false-negative rate use answered positives. FPR uses answered negatives. The paired disagreement rate uses the entire roster. Precision uses predicted positives. Accuracy uses all answered examples, and coverage uses all reference examples. Reporting conditional accuracy without coverage would conceal selective abstention. Empty denominators produce JSON null. All examples in a paired comparison are answered. Subgroups are marginal slices of each supplied grouping field, including a separate null slice for items missing that annotation. The same sample can appear under several different grouping fields.

* `descriptive` reports counts and sample-weighted rates. Use it for convenience samples, hand-constructed evaluations, or unknown dependence.
* `independent_units` requires unique cluster IDs and assumes independently and identically sampled test units. Overall results add pointwise conditional 95% Hoeffding intervals.
* `independent_clusters` assumes independently and identically sampled clusters. Members inside a cluster may be dependent. Within each eligible cluster, average the eligible row indicators, then give each eligible cluster equal weight. The interval targets the population mean of that **cluster-average** conditional on cluster eligibility. It can differ from the displayed row-weighted rate when cluster sizes differ. The reference manifest supplies the sampling-design declaration. Justify that declaration from how the data were collected.

For unit or cluster means in [0,1], the two-sided radius is `sqrt(log(40)/(2*n))`. For signed paired differences (right minus left) in accuracy, TPR and FPR, first subtract decisions at the unit level, reversing the sign on negative-class accuracy as appropriate. Use twice that radius for bounded differences in [-1,1]. Precision conditions on producer-specific sets of positives. Its difference interval subtracts endpoints of two 97.5% marginal intervals, giving at least 95% joint coverage by a union bound. The report gives each denominator. All intervals are clipped to their feasible range. Small denominators often yield uninformative intervals. This procedure does not adjust for exploring multiple rates, labels or datasets. Subgroup results are descriptive throughout. No result establishes annotation validity, cross-domain reliability, probability calibration, or safety.

For a published-score example, see the [EvilMath monitoring-table reproduction](evilmath.md).
