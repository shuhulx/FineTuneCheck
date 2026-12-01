# Monitor transfer and controlled interventions

The experimental commands analyse local, versioned artifacts. Generate synthetic controls from a release checkout.

```bash
python examples/research/synthetic.py research-demo
ftcheck research transfer research-demo/transfer.json -o transfer.json --report transfer.html
ftcheck research intervention research-demo/intervention.json -o effects.json --report effects.html
```

The Python entry points are `finetunecheck.research.transfer.transfer(manifest_path)` and `finetunecheck.research.intervention.intervention(manifest_path)`. Manifest paths resolve relative to the manifest. Each command requires new output paths and retains the source digests.

## Monitor transfer

Specify a source frozen threshold and at least two checkpoint conditions. Each condition supplies a held-out score file, an intended roster with independently supplied labels, and a checkpoint ID that matches the score file's `condition.checkpoint`. The frozen monitor contract includes version, preprocessing/score transform, direction, class definitions and identity namespace. Include all preprocessing revisions in the transform identifier. Independently recalibrating the same monitor requires a separate calibration score file for that condition and preserves the source target FPR. A retrained monitor requires a separate frozen rule bound to a different monitor identity, training provenance with IDs and clusters, and its own held-out scores. A declaration documents the upstream training history; latent or unreported training exposure is unverifiable.

All calibration and training IDs, groups and split identities must be disjoint from held-out reference records across the experiment. The same evaluation cases can recur at different checkpoints. Changed labels and changed frozen decisions are reported separately. Each regime records actual scores, score file references, thresholds, confusion counts, precision, TPR, FPR, class prevalence and abstentions by class. Compare `relative_to_frozen` within each condition. Binary disagreement uses only records with both decisions; `joint_coverage` identifies each availability pattern. The `frozen_from_initial` contrasts report changes in condition-specific rates, roster overlap, label changes, and gains and losses in accuracy on common decided cases. Micro rates describe the eligible observations. Where eligible independent clusters have been declared, the pointwise interval averages within clusters first. Incomplete score rosters produce descriptive rates. No probability calibration claim follows from a decision score.

In the synthetic example one of four later evaluations is missing. The source threshold is 2, the later recalibrated threshold is 3, and both flag the same observed cases. The illustrative retrained producer's strict threshold is 1, which flags none of its binary-valued scores. The records exercise three pathways; they supply no estimate of an actual retraining benefit.

## Matched intervention outcomes

The control is the baseline arm and the intervention is the candidate. Bind both to the same logical weight digest and hook. The manifest records the donor, recipient, seed, hypothesis, ordered operation IDs and expected operator digests. Both native logs must record the corresponding binding in `generation.intervention`. An independently hashed `mergelens.affine-geometry.v1` report must carry the same hook, weight identity and two operator hashes. Supply a saved comparison from a common roster; all remaining generation, scorer, dataset, tokenizer, template and evaluation settings must match. The result retains the recorded source references and responses.

The synthetic paired effects are −1 and 0 on two examples, with mean −0.5. Source bytes, record identities, declared design, finite-cohort missingness and sampling uncertainty are separate report fields. The immutable specification excludes source locations and artifact output hashes; exact file hashes bind this execution. Controlled behaviour here concerns the specified operator, hook, cases, controls and score. Decodability, sufficiency, necessity under a chosen ablation, natural mediation and a complete mechanism are distinct hypotheses. The importer supports the declared affine-geometry protocol. It does not execute hooks or infer unrecorded interventions.


## Python API

```python
from pathlib import Path
from finetunecheck.research.intervention import intervention
from finetunecheck.research.transfer import transfer

conditions = transfer(Path("research-demo/transfer.json"))
effects = intervention(Path("research-demo/intervention.json"))
print(len(conditions["conditions"]), effects["statistics"]["mean_effect"])
```

On the fixed 12-item Pythia-70M study, zeroing one final hidden channel versus a matched control changed the mean two-choice probability by about +0.00109. This measures a specified intervention on a particular recipient and set of items. On 20 held-out questions per checkpoint, independent recalibration of the negative absolute logit margin left the same decisions as the frozen rule. Error labels came from the two-choice answer key. A retrained monitor was unavailable for that study. The observations do not establish degradation or broad mechanistic necessity. [Study design and verifier](pythia-study.md)
