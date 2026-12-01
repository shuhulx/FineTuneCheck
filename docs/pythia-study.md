# Verifying a Pythia-70M study from prepared evidence

This standalone Python 3.11+ example checks one specific study of EleutherAI Pythia-70M at training steps 1000, 2000 and 3000. It uses only the standard library. Supply local artifacts for the exact design and revisions declared in the script. The package does not distribute checkpoints, activations, individual evaluation records or a completed public bundle for this study. The verifier neither fetches data nor runs inference. [Verifier source and fixed revisions](../examples/linked_study/verify_pythia.py)

## Record and verify

```sh
python -I -S examples/linked_study/verify_pythia.py record pythia-bundle --inputs prepared
python -I -S examples/linked_study/verify_pythia.py verify pythia-bundle --expected-sha256 EXPECTED_MANIFEST_SHA256
```

Use a new bundle directory. Record the printed SHA-256 digest independently before transport. The verifier writes `study.json` and a readable `study.html`. Exit 0 means all five sections verified, 3 means at least one expected file is missing, and 1 means an integrity or semantic check failed. Modified or missing inputs suppress their section’s observation. The manifest binds the role and expected digest of every file. Verification follows only fixed paths inside the bundle.

## Prepared layout

Provide five directories beneath `prepared/`. Names in braces indicate separate files.

| Directory | Inputs |
|---|---|
| `endpoint/` | `weights.json`, `evaluation.json`, `manifest.json`, `step1000-step2000.json`, `step2000-step3000.json`. The structural report compares steps 1000 and 3000. Each saved score points to its native observation. |
| `representations/` | For each of the six attention output matrices and six MLP output matrices, supply `result-HOOK.json`, `step1000-HOOK.json`, `step3000-HOOK.json`. Also supply `activations-step1000.safetensors` and `activations-step3000.safetensors`. The script enumerates exact hook names in `KEYS`. |
| `ranking/` | `design.json`, `plan.json`, `yield.json`, `outcomes.json`, `observations.json`. Restore one named matrix at a time, using attention blocks for exploration and MLP blocks for the held-out operation class. |
| `affine/` | `design.json`, `manifest.json`, `geometry-input.json`, `geometry.json`, `control.json`, `intervention.json`, `ledger.json`, `observations.json`, `result.json`. Keep control/intervention roles, matched recipient, logits and common item IDs explicit. |
| `transfer/` | `design.json`, `manifest.json`, `observations.json`, `result.json`, `frozen.json` and `{calibration,heldout,reference}-step{1000,2000,3000}.json`. Supply original two-choice logits and an independently supplied answer key. |

The 71 expected names and producer schema IDs are listed in the verifier’s `layout()`. The checksum identifies the bytes supplied for one execution. It cannot authenticate an investigator, establish an intervention history or certify the truth of an annotation. Review per-item content before sharing a bundle.

## Scientific scope

The verifier recomputes selected paired scores, restoration yield, matched intervention effects and held-out monitor errors. It verifies the activation hashes, role assignments and representation report bindings. Computing CKA itself requires the aligned activations and a separate numerical implementation. The design fixes the shared model family and checkpoint direction. An endpoint change cannot identify its cause. A measured restoration effect on these cases does not establish that its ranking policy will be useful on new operations. Fixed-cohort monitor error rates cannot establish population degradation. [Monitor and intervention methods](research.md)
