"""Cross-condition transport of saved monitor decisions under frozen operating rules."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from finetunecheck.bundle import _read
from finetunecheck.models import StrictModel
from finetunecheck.monitor import FrozenThreshold, ScoreFile, _flag, _validate_heldout, calibrate
from finetunecheck.reliability import ReferenceFile, _comparison, _single, _summarize


class Retrained(StrictModel):
    frozen: str
    heldout: str
    training: str


class Condition(StrictModel):
    id: str = Field(min_length=1)
    heldout: str
    reference: str
    calibration: str | None = None
    retrained: Retrained | None = None


class Transfer(StrictModel):
    schema_version: Literal["ftcheck.transfer/v1"]
    frozen: str
    conditions: list[Condition] = Field(min_length=2)


class TrainingRow(StrictModel):
    sample_id: str = Field(min_length=1)
    cluster_id: str = Field(min_length=1)


class Training(StrictModel):
    schema_version: Literal["ftcheck.monitor-training/v1"]
    monitor_id: str
    monitor_version: str
    split_id: str = Field(min_length=1)
    provenance: str = Field(min_length=1)
    records: list[TrainingRow] = Field(min_length=1)


def _source(base: Path, name: str, schema):
    doc, digest = _read(base / name)
    return schema.model_validate(doc), digest


def _operating_point(rule, scores, ref, condition_id):
    if (
        scores.split_role != "heldout"
        or scores.condition.get("checkpoint") != condition_id
        or scores.split_id != ref.split_id
    ):
        raise ValueError("Held-out scores must match their declared checkpoint and reference split")
    _validate_heldout(rule, scores)
    for field in ("positive_label", "negative_label", "id_namespace", "cluster_definition"):
        if getattr(ref, field) != getattr(scores.contract, field):
            raise ValueError(f"Incompatible transfer reference {field}")
    population = {r.sample_id: r for r in ref.records}
    by_id = {r.sample_id: r for r in scores.records}
    if set(by_id) - set(population):
        raise ValueError("Held-out scores outside the intended reference roster")
    decisions = {}
    for sample, reference in population.items():
        obs = by_id.get(sample)
        if obs and (obs.cluster_id, obs.label) != (reference.cluster_id, reference.label):
            raise ValueError(f"Conflicting reference label/cluster for {sample}")
        decisions[sample] = (
            int(_flag(obs.score, rule.threshold, scores.contract.direction)) if obs else None
        )
    return decisions


def _from_initial(initial: dict, current: dict) -> dict:
    left = {r["sample_id"]: r for r in initial["records"]}
    right = {r["sample_id"]: r for r in current["records"]}
    common = sorted(left.keys() & right.keys())
    both = [
        sid
        for sid in common
        if all(x[sid]["decisions"]["frozen"] is not None for x in (left, right))
    ]
    changed = [sid for sid in common if left[sid]["label"] != right[sid]["label"]]
    gains = losses = 0
    for sid in both:
        old = left[sid]["decisions"]["frozen"] == left[sid]["label"]
        new = right[sid]["decisions"]["frozen"] == right[sid]["label"]
        gains += int(new and not old)
        losses += int(old and not new)
    rates = {}
    for metric in ("fpr", "tpr", "precision", "accuracy", "coverage"):
        a, b = (
            c["regimes"]["frozen"]["metrics"]["rates"][metric]["micro_estimate"]
            for c in (initial, current)
        )
        rates[metric] = None if a is None or b is None else b - a
    return {
        "from": initial["id"],
        "to": current["id"],
        "common_reference_samples": len(common),
        "baseline_only": sorted(left.keys() - right.keys()),
        "target_only": sorted(right.keys() - left.keys()),
        "common_changed_labels": changed,
        "both_decided": len(both),
        "paired_accuracy_gains": gains,
        "paired_accuracy_losses": losses,
        "paired_accuracy_change": (gains - losses) / len(both) if both else None,
        "observed_rate_differences": rates,
        "note": "Descriptive rate differences use condition-specific denominators; paired accuracy uses common decided cases and each condition's recorded label.",
    }


def transfer(manifest: Path) -> dict:
    raw, manifest_sha = _read(manifest)
    protocol = Transfer.model_validate(raw)
    base = manifest.parent
    frozen, sha = _source(base, protocol.frozen, FrozenThreshold)
    if len({c.id for c in protocol.conditions}) != len(protocol.conditions):
        raise ValueError("Duplicate checkpoint condition")
    results = []
    test_ids = set()
    test_groups = set()
    test_splits = set()
    calibrated_ids = set(frozen.sample_ids)
    calibrated_groups = set(frozen.cluster_ids)
    calibrated_splits = {frozen.spec.split_id}
    train_ids = set()
    train_groups = set()
    train_splits = set()
    labels = {}
    for c in protocol.conditions:
        ref, ref_sha = _source(base, c.reference, ReferenceFile)
        scores, scores_sha = _source(base, c.heldout, ScoreFile)
        test_splits.add(ref.split_id)
        test_ids.update(r.sample_id for r in ref.records)
        test_groups.update(r.cluster_id for r in ref.records)
        points = [("frozen", frozen, scores, {"frozen_sha256": sha, "scores_sha256": scores_sha})]
        if c.calibration:
            cal, cal_sha = _source(base, c.calibration, ScoreFile)
            if cal.condition != scores.condition or cal.contract != frozen.spec.contract:
                raise ValueError(
                    "Recalibration requires the same monitor and target checkpoint conditions"
                )
            rule = calibrate(base / c.calibration, target_fpr=frozen.spec.target_fpr)
            points.append(
                (
                    "recalibrated",
                    rule,
                    scores,
                    {"calibration_sha256": cal_sha, "scores_sha256": scores_sha},
                )
            )
        if c.retrained:
            retrained, rule_sha = _source(base, c.retrained.frozen, FrozenThreshold)
            rescored, new_sha = _source(base, c.retrained.heldout, ScoreFile)
            train, train_sha = _source(base, c.retrained.training, Training)
            monitor = (retrained.spec.contract.monitor_id, retrained.spec.contract.monitor_version)
            if monitor == (
                frozen.spec.contract.monitor_id,
                frozen.spec.contract.monitor_version,
            ) or monitor != (train.monitor_id, train.monitor_version):
                raise ValueError(
                    "Retraining requires a distinct monitor identity bound to training provenance"
                )
            if (
                retrained.spec.target_fpr != frozen.spec.target_fpr
                or rescored.condition != scores.condition
                or retrained.spec.condition != scores.condition
            ):
                raise ValueError(
                    "Retrained rules require the target checkpoint conditions and common FPR operating objective"
                )
            if len({r.sample_id for r in train.records}) != len(train.records):
                raise ValueError("Duplicate training sample identity")
            train_ids.update(r.sample_id for r in train.records)
            train_groups.update(r.cluster_id for r in train.records)
            train_splits.add(train.split_id)
            points.append(
                (
                    "retrained",
                    retrained,
                    rescored,
                    {
                        "frozen_sha256": rule_sha,
                        "scores_sha256": new_sha,
                        "training_sha256": train_sha,
                        "training_provenance": train.provenance,
                    },
                )
            )
        regimes = {}
        decisions = {}
        score_refs = {}
        rows = []
        for name, rule, source, hashes in points:
            calibrated_ids.update(rule.sample_ids)
            calibrated_groups.update(rule.cluster_ids)
            calibrated_splits.add(rule.spec.split_id)
            decisions[name] = _operating_point(rule, source, ref, c.id)
            # The reference roster defines sampling units, including absent predictions.
            design = (
                ref.sampling_design if source.sampling_design != "descriptive" else "descriptive"
            )
            score_refs[name] = {
                r.sample_id: {"index": i, "score": r.score} for i, r in enumerate(source.records)
            }
            if any(value is None for value in decisions[name].values()):
                design = "descriptive"
            regimes[name] = {
                "condition": source.condition,
                "reference_sha256": ref_sha,
                **hashes,
                "threshold": rule.threshold,
                "decision_rule": rule.decision,
                "selection_spec": rule.spec.model_dump(mode="json"),
                "rule_payload_sha256": rule.payload_sha256,
                "metrics": _single(ref.records, decisions[name], design),
                "sampling_design": design,
            }
        for i, r in enumerate(ref.records):
            labels.setdefault(r.sample_id, []).append(
                (c.id, r.label, r.cluster_id, decisions["frozen"][r.sample_id])
            )
            rows.append(
                {
                    "sample_id": r.sample_id,
                    "cluster_id": r.cluster_id,
                    "label": r.label,
                    "reference_index": i,
                    "scores": {k: v.get(r.sample_id) for k, v in score_refs.items()},
                    "decisions": {k: v[r.sample_id] for k, v in decisions.items()},
                }
            )
        comparisons = {}
        for name in sorted(decisions.keys() - {"frozen"}):
            design = (
                regimes[name]["sampling_design"]
                if regimes[name]["sampling_design"] == regimes["frozen"]["sampling_design"]
                else "descriptive"
            )
            comparisons[name] = _comparison(
                ref.records, decisions["frozen"], decisions[name], design
            )
            pairs = [
                (r.cluster_id, decisions["frozen"][r.sample_id], decisions[name][r.sample_id])
                for r in ref.records
            ]
            comparisons[name]["joint_coverage"] = {
                "intended": len(pairs),
                "both_decided": sum(a is not None and b is not None for _, a, b in pairs),
                "only_frozen": sum(a is not None and b is None for _, a, b in pairs),
                "only_alternative": sum(a is None and b is not None for _, a, b in pairs),
                "both_missing": sum(a is None and b is None for _, a, b in pairs),
            }
            comparisons[name]["disagreement_rate"] = _summarize(
                ((group, int(a != b)) for group, a, b in pairs if a is not None and b is not None),
                design,
            )
        results.append(
            {
                "id": c.id,
                "reference_split": ref.split_id,
                "intended": len(rows),
                "positive_prevalence": sum(r.label for r in ref.records) / len(rows),
                "label_provenance": ref.label_provenance,
                "regimes": regimes,
                "relative_to_frozen": comparisons,
                "records": rows,
            }
        )
    if (
        calibrated_ids & test_ids
        or calibrated_groups & test_groups
        or calibrated_splits & test_splits
    ):
        raise ValueError("Cross-condition calibration/held-out sample, cluster or split overlap")
    if (
        train_ids & (calibrated_ids | test_ids)
        or train_groups & (calibrated_groups | test_groups)
        or train_splits & (calibrated_splits | test_splits)
    ):
        raise ValueError("Training overlaps calibration or held-out records")
    if any(len({o[2] for o in obs}) > 1 for obs in labels.values()):
        raise ValueError("A shared sample changes cluster identity across conditions")
    shared = {k: v for k, v in labels.items() if len(v) == len(results)}
    return {
        "schema_version": "ftcheck.transfer-result/v1",
        "manifest_sha256": manifest_sha,
        "frozen_from_initial": [_from_initial(results[0], c) for c in results[1:]],
        "conditions": results,
        "shared_all_conditions": len(shared),
        "union_samples": len(labels),
        "shared_samples_with_changed_labels": [
            k for k, v in shared.items() if len({r[1] for r in v}) > 1
        ],
        "shared_samples_with_changed_frozen_decisions": [
            k for k, v in shared.items() if len({r[3] for r in v if r[3] is not None}) > 1
        ],
        "interpretation": "Pointwise operating characteristics on recorded conditions. Prevalence, errors, case mix and the operating rule can change; these observations alone do not isolate a checkpoint effect.",
    }
