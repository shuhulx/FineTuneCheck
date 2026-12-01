# Bounded missing outcomes and checkpoint trajectories

## How missing scores affect a finite roster

Run this synthetic example from the repository root.

```bash
d=examples/saved/fixtures
ftcheck compare-saved "$d/native.json" "$d/native.json" --spec "$d/sensitivity.json" \
    --json-out sensitivity.json --html-out sensitivity.html
```

The roster contains five items. Three have paired scores, one has a candidate judge error and one lacks a candidate record. The observed paired changes sum to zero. The unrestricted mean effect on the five planned items lies between −0.20 and +0.20. If both unobserved candidate scores are at most 0.25 on the 0–1 scale, the interval becomes [−0.20, −0.10]. The second result is conditional on an analyst-supplied restriction. The logs supply no evidence for that restriction.

Add up to 32 named `missing_scenarios` to the ordinary saved specification. Each object supplies a name and inclusive baseline and candidate score ranges inside the declared score scale. A point range specifies a constant missing outcome. Recorded measured scores remain fixed, including measured truncated outputs. Failed, absent and unsupported scores are unobserved. The JSON preserves counts for all four joint observation patterns and reports the unrestricted bound first.

For baseline interval [a,b] and candidate interval [c,d], candidate minus baseline lies in [c−b,d−a]. For a lower-is-better scale, negate both endpoints and reverse their order. We average each endpoint over observations in a unit, then average across units. These are sharp finite-roster endpoints when each missing value can attain its stipulated bounds independently of the other missing values. Constraints that tie possible completions together may narrow the feasible set. An intended roster and unit identities are required. Sign and practical-margin statements apply only to this cohort, direction and score definition. An unknown evaluation protocol still limits interpretation of the recorded score differences. Missingness bounds quantify neither scorer accuracy nor population sampling error.

## Ordered evaluations

```bash
ftcheck trajectory examples/saved/fixtures/trajectory.json \
    --json-out trajectory.json --html-out trajectory.html
```

```python
import json
from pathlib import Path
from finetunecheck.saved import compare_trajectory

path = Path("examples/saved/fixtures/trajectory.json")
result = compare_trajectory(json.loads(path.read_text()), base_dir=path.parent)
```

The manifest lists checkpoints in experimental order. Each has a unique `id`, a local log `path` relative to the manifest and an `arm` following the saved comparison contract. Explicitly choose `base` or `ft` for native files. Inspect files use `{"format": "inspect"}` and require the optional Inspect reader. An optional `weight_content_sha256` records an externally established binding. Checkpoint names and display order alone cannot establish which weights produced a log.

The shared `comparison` declares one scorer, the intended roster, score range, direction and optional cluster IDs and missing-score scenarios. A trajectory holds task and dataset versions, judge, tokenizer, template, generation and evaluation settings fixed. Per-row prompts, recorded scorer protocols, recorded targets and choices are checked where available. An asymmetrically recorded target or choice set withholds the contrast. Target changes remain undetectable when neither side records a target. Missing prompts on observed records, changed producer versions, incompatible settings and row conflicts withhold contrast effects. Other absent records widen the available bounds. A recorded settings declaration is only as accurate as its source. The workflow cannot detect unlogged changes.

A K-checkpoint report contains 2K−3 unique contrasts. Each later checkpoint is compared with its predecessor and the first checkpoint. The first contrast serves both purposes. In the synthetic fixture the third point reuses the first log and arm as an identity control. Its initial-to-final mean effect is zero. Both contrasts involving the incomplete middle point have unavailable means and unrestricted bounds [−0.20, +0.20]. These contrasts describe the common finite roster. Selecting available pairs separately at each step could change the assessed cohort, so the trajectory requires the common roster and omits population intervals and trend tests. The report retains checkpoint log digests, contrast-level compatibility, per-item source locations and coverage. Inference about training history requires independent provenance.
