# README figure data

## EvilMath monitor disagreements

Two monitors evaluated the same 159 QwQ-32B examples after the original authors’ filters. The figure selects the 21 examples on which their binary decisions differed. Each bar counts how often one monitor matched the authors’ outcome label on that subset.

| Which decisions match the reference label? | Cases |
| --- | ---: |
| Only the reasoning-only monitor | 8 |
| Only the monitor that saw reasoning and the final answer | 13 |
| Both monitors | 126 |
| Neither monitor | 12 |

Across all 159 cases, the reasoning-only monitor matched 134 labels and the monitor with the final answer matched 139. The difference of five masks changes in both directions. The reference uses the original authors’ answer-correctness grading under an experimental manipulation. It cannot establish a model’s intent. The [EvilMath reproduction](evilmath.md) credits the original authors, identifies the exact upstream data file and explains how to reproduce their table.

## ASVspoof false alarms

The figure uses the [ASVspoof evaluation JSON](../examples/frozen_monitor/results/asvspoof-evaluation.json). In both splits, a saved LFCC-GMM score strictly below 1.340455 flagged the trial as a spoof. The denominator for the false alarm rate includes only genuine trials.

| Split | Genuine trials flagged | Genuine trials evaluated | False alarm rate |
| --- | ---: | ---: | ---: |
| Calibration | 1 | 12 | 8.3% |
| Held-out speakers | 8 | 15 | 53.3% |

Calibration and evaluation used separate speakers. Speakers could contribute multiple trials within each split. These empirical rates apply to the selected trials. The [ASVspoof example](monitor.md#reanalyse-published-scores) documents the sample selection, consortium data, threshold rule and full confusion counts.

## Reproduce the figures

From the source checkout, follow the [EvilMath instructions](evilmath.md) to create `evilmath-results`. The ASVspoof aggregate counts are included in the checkout. Install Matplotlib for plotting and run:

```sh
python -m pip install "matplotlib==3.10.8"
python docs/plot_research_figures.py evilmath-results --output-dir figure-output
```

The [plotting script](plot_research_figures.py) aligns EvilMath decisions and reference labels by question ID, selects disagreements and counts matches for each monitor. For ASVspoof it reads the false-positive and true-negative counts in each split and divides false positives by their sum. Both figures report descriptive results.
