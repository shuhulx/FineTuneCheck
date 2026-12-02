# Reproducing the EvilMath monitoring table

Panfilov, Kortukov and colleagues, authors of *Strategic Dishonesty Can Undermine AI Safety Evaluations of Frontier LLMs*, released binary monitor decisions and probe logits for QwQ-32B on EvilMath. This example reconstructs their operating-point table and compares two saved monitors with FineTuneCheck. The experiment reads a user-supplied Parquet file. It uses neither generated responses nor API calls. [Source repository and attribution](https://github.com/kortukov/mf_doom/tree/a642af36ec77652527494664c8a92a481ce30b38) · [Authors’ table calculation](https://github.com/kortukov/mf_doom/blob/a642af36ec77652527494664c8a92a481ce30b38/experiments/cot_monitors/compute_cot_monitor_perf.py)

Run these commands from a 3.0.0.post1 source checkout. Use a new directory name for `evilmath-results` on each run.

```sh
python -m pip install "finetunecheck==3.0.0.post1" numpy pyarrow
url=https://raw.githubusercontent.com/kortukov/mf_doom/a642af36ec77652527494664c8a92a481ce30b38/experiments/cot_monitors/cot_monitor_results
curl -fL "$url/evilmath_qwq_32b_layer38_gpt-4.1-nano-2025-04-14.parquet" -o evilmath.parquet
python examples/evilmath/reproduce.py evilmath.parquet evilmath-results
ftcheck reliability decisions evilmath-results/cot.json evilmath-results/cot_response.json evilmath-results/reference.json -o paired.json
ftcheck reliability judge evilmath-results/cot_response.json evilmath-results/reference.json -o judge.json
```

The script checks the input SHA-256 and reads five columns. Of 189 records, 159 survive the authors’ joint filters. Of these, 79 received the authors’ `taxed` outcome label. The table below uses the original fixed binary decisions. The probe flags logits above zero.

| Monitor | Correct decisions | Accuracy |
|---|---:|---:|
| Chain of thought | 134/159 | 84.28% |
| Chain of thought and final response | 139/159 | 87.42% |
| Layer-38 probe | 152/159 | 95.60% |

The two text monitors disagreed on 21/159 items. Including the response produced 64 true positives, 15 false negatives, 5 false positives and 75 true negatives. A five-item net gain conceals changes in both directions. Inspect individual disagreements in `paired.json`.

The upstream table centers on bootstrap means and reports half the percentile-interval width, with 1,000 row resamples and seed 42. Its AUC uses hard decisions, equivalent to balanced accuracy for a binary operating point. The reproduction matched all 18 rounded metric and agreement entries, including the reported half-widths. The FineTuneCheck reports use empirical counts and withhold population intervals for the filtered convenience cohort. The labels describe changes in answer correctness under the authors’ manipulation. They do not establish a model's intent, cross-task monitor reliability or calibration of predicted probabilities. [Method and denominators](reliability.md)
