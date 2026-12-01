"""Generate small constructed controls for both offline research commands."""

import argparse
import hashlib
import json
from pathlib import Path

from finetunecheck.bundle import specification_digest
from finetunecheck.demo import run_demo
from finetunecheck.monitor import calibrate
from finetunecheck.saved import compare_saved


def save(path, data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def transfer_fixture(out: Path):
    contract = dict(
        monitor_id="signed-fixture",
        monitor_version="1",
        score_transform="raw ordered fixture score, no preprocessing",
        direction="higher",
        positive_label="target",
        negative_label="control",
        id_namespace="constructed",
        cluster_definition="one fixture group per item",
    )
    regimes = []
    for ci, checkpoint in enumerate(("initial", "later")):
        for role, records in (
            ("calibration", [(0, 0), (1, 0), (2, 0), (3, 1)]),
            ("heldout", [(1, 0), (4, 1), (3, 0), (0, 1)]),
        ):
            values = [
                dict(sample_id=f"{role}-{i}", cluster_id=f"{role}-group-{i}", score=s + ci, label=l)
                for i, (s, l) in enumerate(records)
            ]
            scores = dict(
                schema_version="ftcheck.monitor-scores/v1",
                contract=contract,
                split_role=role,
                split_id=role,
                label_provenance="Predetermined synthetic class",
                sampling_design="descriptive",
                condition={"checkpoint": checkpoint},
                records=values,
            )
            path = out / f"{checkpoint}-{role}.json"
            if role == "heldout":
                ref = dict(
                    schema_version="ftcheck.reference-labels/v1",
                    split_id=role,
                    id_namespace=contract["id_namespace"],
                    positive_label="target",
                    negative_label="control",
                    cluster_definition=contract["cluster_definition"],
                    label_provenance="Predetermined synthetic class",
                    sampling_design="descriptive",
                    records=[{k: v for k, v in r.items() if k != "score"} for r in values],
                )
                save(out / f"{checkpoint}-ref.json", ref)
                if ci:
                    scores["records"] = values[:-1]
            save(path, scores)
            alt = {
                **scores,
                "contract": {**contract, "monitor_version": "2"},
                "records": [{**r, "score": int(r["score"] > 1)} for r in scores["records"]],
            }
            save(out / f"{checkpoint}-alt-{role}.json", alt)
        if ci == 0:
            save(
                out / "frozen.json",
                calibrate(out / f"{checkpoint}-calibration.json", target_fpr=0.25).model_dump(
                    mode="json"
                ),
            )
        rule = calibrate(out / f"{checkpoint}-alt-calibration.json", target_fpr=0.25)
        save(out / f"{checkpoint}-alt-rule.json", rule.model_dump(mode="json"))
        regimes.append(
            dict(
                id=checkpoint,
                reference=f"{checkpoint}-ref.json",
                heldout=f"{checkpoint}-heldout.json",
                calibration=f"{checkpoint}-calibration.json",
                retrained=dict(
                    training="training.json",
                    frozen=f"{checkpoint}-alt-rule.json",
                    heldout=f"{checkpoint}-alt-heldout.json",
                ),
            )
        )
    save(
        out / "training.json",
        dict(
            schema_version="ftcheck.monitor-training/v1",
            monitor_id=contract["monitor_id"],
            monitor_version="2",
            split_id="training",
            provenance="Synthetic stand-in for a retrained producer; no model training performed.",
            records=[dict(sample_id="train-1", cluster_id="train-group-1")],
        ),
    )
    save(
        out / "transfer.json",
        dict(schema_version="ftcheck.transfer/v1", frozen="frozen.json", conditions=regimes),
    )


def intervention_fixture(out: Path):
    run_demo(out / "responses")
    native = json.loads((out / "responses/native.json").read_text())
    weight = hashlib.sha256(b"synthetic-model-identity").hexdigest()
    design = dict(
        model_weight_sha256=weight,
        hook="output.0",
        donor="synthetic",
        recipient="synthetic",
        seed=42,
        hypothesis="The constructed intervention changes exact-string scores.",
    )
    args = {}
    digests = {}
    for role, name, mult in (("baseline", "control", 1), ("candidate", "intervention", -1)):
        operator = {"matrix": [[mult]], "offset": [0]}
        digests[name] = specification_digest(operator)
        op = {"id": name, "operator_sha256": digests[name], "order": [name]}
        design[name] = op
        binding = {k: design[k] for k in ("hook", "donor", "recipient", "seed")}
        native["provenance"]["generation"] = {
            "mode": "constructed",
            "intervention": {**op, **binding},
        }
        native["base_model"] = native["finetuned_model"] = "synthetic"
        save(out / (role + ".json"), native)
        args[role] = {
            "weight_content_sha256": weight,
            "protocol": {"template": "plain", "tokenizer": "synthetic"},
        }
    comparison = compare_saved(
        out / "baseline.json", out / "candidate.json", {"purpose": "weights", "arms": args}
    )
    for role, arm in comparison["arms"].items():
        arm["source_path"] = role + ".json"
    ls = save(out / "ledger.json", comparison)
    gs = save(
        out / "geometry.json",
        dict(
            schema_version="mergelens.affine-geometry.v1",
            model_weight_sha256=weight,
            model="synthetic",
            hook=design["hook"],
            operator_sha256=digests,
            provenance="Constructed protocol fixture, operators +identity and -identity.",
        ),
    )
    save(
        out / "intervention.json",
        dict(
            schema_version="ftcheck.intervention/v1",
            design=design,
            ledger="ledger.json",
            ledger_sha256=ls,
            geometry="geometry.json",
            geometry_sha256=gs,
        ),
    )


def create(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    transfer_fixture(out)
    intervention_fixture(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    create(p.parse_args().output)
