"""Offline, role-aware analysis of one task and scalar scorer at a time."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Any

from finetunecheck._version import __version__
from finetunecheck.forgetting.metrics import bounded_delta_interval
from finetunecheck.saved.readers import Source, load_source
from finetunecheck.saved.schema import ComparisonSpec, Observation
from finetunecheck.saved.sensitivity import missing_sensitivity


def _identity(unit: Any) -> str:
    # JSON encoding distinguishes Inspect integer and string IDs.
    return json.dumps(
        unit, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def _unit(obs: Observation, context: dict, scorer: str) -> dict:
    return {
        **{key: context[key] for key in ("task", "task_version", "dataset", "dataset_version")},
        "scorer": scorer,
        "sample_id": obs.sample_id,
        "condition": obs.condition,
        "epoch": obs.epoch,
    }


def _index(source: Source, scorer: str, bounds: tuple[float, float]) -> dict[str, dict]:
    indexed = {}
    for record in source.records:
        if record["scorer"] not in (scorer, None):
            continue
        unit = _unit(record["unit"], source.settings, scorer)
        key = _identity(unit)
        if key in indexed:
            raise ValueError(
                f"Ambiguous duplicate observation {key}. Check condition, epoch and scorer."
            )
        score = record["score"]
        if score is not None and not bounds[0] <= score <= bounds[1]:
            raise ValueError(
                f"Recorded score {score} outside declared range {bounds} at {record['source_ref']}"
            )
        if record["scorer"] is None and record["status"] == "measured":
            record = {
                **record,
                "status": "unknown_scorer",
                "error": "Unidentified scorer for the recorded numeric value.",
            }
        indexed[key] = {
            **record,
            "cluster_id": record["unit"].cluster_id,
            "unit": unit,
            "source_sha256": source.metadata["source_sha256"],
        }
    return indexed


def _roster(observations: Iterable[Observation], settings: dict, scorer: str) -> dict:
    result = {}
    for observation in observations:
        key = _identity(_unit(observation, settings, scorer))
        if key in result:
            raise ValueError(f"Ambiguous duplicate planned observation {key}.")
        result[key] = observation.cluster_id
    return result


def _compatibility(a: Source, b: Source, spec: ComparisonSpec) -> dict:
    differences = {
        k: {"baseline": v, "candidate": b.settings[k]}
        for k, v in a.settings.items()
        if k != "model" and v != b.settings[k]
    }
    # The construct (task, items and scoring rule) must remain fixed in both designs.
    held = ["task", "task_version", "dataset", "dataset_version", "judge"]
    if spec.purpose == "weights":
        held.extend(["tokenizer", "template", "generation", "evaluation"])
    unknown = [k for k in held if a.settings[k] is None or b.settings[k] is None]
    conflicts = [k for k in held if k not in unknown and k in differences]
    return {
        "status": "incompatible" if conflicts else "unknown" if unknown else "compatible",
        "missing_protocol": unknown,
        "conflicts": conflicts,
        "differences": differences,
        "interpretation": (
            "Conditional comparison holding recorded evaluation settings fixed."
            if spec.purpose == "weights"
            else "Difference between the recorded end-to-end systems."
        ),
    }


def _paired_row(
    unit: dict,
    a: dict | None,
    b: dict | None,
    expected: bool | None,
    expected_cluster: Any,
    spec: ComparisonSpec,
) -> dict:
    direction = 1 if spec.direction == "higher" else -1
    cluster_values = {r["cluster_id"] for r in (a, b) if r and r["cluster_id"] is not None}
    if expected_cluster is not None:
        cluster_values.add(expected_cluster)
    cluster = (
        unit["sample_id"] if spec.independent_unit == "sample" else next(iter(cluster_values), None)
    )
    issues = []
    if a and b and a.get("judge_provenance") != b.get("judge_provenance"):
        issues.append("different recorded per-sample scorer protocols")
    if len(cluster_values) > 1:
        issues.append("different cluster assignments")
    if (
        a
        and b
        and a["prompt"] is not None
        and b["prompt"] is not None
        and a["prompt"] != b["prompt"]
    ):
        issues.append("different inputs for one evaluation unit")
    if a and b:
        for field in ("target", "choices"):
            if a.get(field) is not None and b.get(field) is not None and a[field] != b[field]:
                issues.append(f"different {field} for one evaluation unit")
    if expected is False:
        issues.append("outside the declared roster")
    delta = effect = None
    if issues:
        status = "conflict"
    elif a is None or b is None:
        status = "missing"
    elif a["status"] != "measured" or b["status"] != "measured":
        status = "unscored"
    else:
        delta = b["score"] - a["score"]
        effect = direction * delta
        status = "improvement" if effect > 0 else "regression" if effect < 0 else "unchanged"
    return {
        "unit": unit,
        "baseline": a,
        "candidate": b,
        "cluster_id": cluster,
        "declared_cluster_id": next(iter(cluster_values)) if len(cluster_values) == 1 else None,
        "planned": expected,
        "status": status,
        "issues": issues,
        "delta": delta,
        "effect": effect,
    }


def _cluster_mean(values: dict[str, list[float]]) -> float | None:
    return mean(mean(group) for group in values.values()) if values else None


def _statistics(
    rows: list[dict],
    spec: ComparisonSpec,
    compatibility_status: str,
    roster_known: bool,
    run_errors: list[str],
) -> dict:
    low, high = spec.score_range
    span = high - low
    groups: dict[str, list[float]] = defaultdict(list)
    complete = bool(rows) and all(r["effect"] is not None for r in rows)
    clusters_known = all(r["cluster_id"] is not None for r in rows)
    for row in rows:
        if row["cluster_id"] is None:
            continue
        key = _identity(row["cluster_id"])
        if row["effect"] is not None:
            groups[key].append(row["effect"])
    center = (
        _cluster_mean(groups) if clusters_known and (complete or spec.available_pairs) else None
    )
    reasons = list(run_errors)
    if spec.independent_unit == "sample":
        memberships: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            if row["declared_cluster_id"] is not None:
                memberships[_identity(row["declared_cluster_id"])].add(
                    _identity(row["unit"]["sample_id"])
                )
        if any(len(members) > 1 for members in memberships.values()):
            reasons.append(
                "Declared clusters contain multiple samples. Select cluster as the independent unit."
            )

    if spec.independent_unit == "cluster":
        clusters_by_sample: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            clusters_by_sample[_identity(row["unit"]["sample_id"])].add(
                _identity(row["cluster_id"])
            )
        if any(len(clusters) > 1 for clusters in clusters_by_sample.values()):
            reasons.append("Repeated observations of a sample span multiple declared clusters.")
    if compatibility_status != "compatible":
        reasons.append("Unknown or incompatible evaluation conditions.")
    if not complete:
        reasons.append("Incomplete, conflicted or unscored pairs.")
    if not roster_known:
        reasons.append("Completeness beyond the supplied logs is unknown.")
    if not spec.assume_independent:
        reasons.append("Independent sampling was not declared.")
    if not clusters_known or len(groups) < 2:
        reasons.append("At least two identified independently sampled units are required.")
    if spec.available_pairs and not complete:
        reasons.append("Available-pair mean describes selected observed pairs only.")
    interval = None
    verdict = "insufficient_evidence"
    if not reasons and center is not None:
        interval = list(
            bounded_delta_interval(center, len(groups), span=span, confidence=spec.confidence)
        )
        if interval[0] > spec.margin:
            verdict = "improvement"
        elif interval[1] < -spec.margin:
            verdict = "regression"
        elif spec.margin > 0 and interval[0] >= -spec.margin and interval[1] <= spec.margin:
            verdict = "within_margin"
        else:
            reasons.append("The interval does not resolve the declared practical effect margin.")
    sensitivity = missing_sensitivity(
        rows, spec, roster_known, compatibility_status != "incompatible"
    )
    return {
        "status": verdict,
        "estimand": "Equal-weight mean over units of their mean direction-adjusted paired differences.",
        "independent_unit": spec.independent_unit,
        "repeat_policy": "Average paired epochs and conditions within unit.",
        "method": "Two-sided Hoeffding bound for independent bounded unit means.",
        "confidence": spec.confidence,
        "assumptions": "Independent representative units; bounded scores; fixed task and score semantics.",
        "mean_effect": center,
        "scored_observations": sum(map(len, groups.values())),
        "scored_units": len(groups),
        "interval": interval,
        "margin": spec.margin,
        "finite_cohort_bounds": sensitivity["scenarios"][0]["effect_bounds"],
        "missing_sensitivity": sensitivity,
        "judge_uncertainty": "Systematic scorer error is unquantified by these bounds.",
        "limitations": reasons,
    }


def compare_saved(baseline: str | Path, candidate: str | Path, spec: ComparisonSpec | dict) -> dict:
    """Read local saved artifacts and compare one task under an explicit protocol."""
    spec = ComparisonSpec.model_validate(spec)
    a, b = (
        load_source(Path(path), arm, role, spec.task, spec.scorer)
        for path, arm, role in (
            (baseline, spec.arms.baseline, "baseline"),
            (candidate, spec.arms.candidate, "candidate"),
        )
    )
    return compare_sources(a, b, spec)


def compare_sources(a: Source, b: Source, spec: ComparisonSpec) -> dict:
    """Compare two decoded sources with the same rules as the file API."""
    options = a.scorers | b.scorers
    if not spec.scorer and len(options) != 1:
        raise ValueError(f"Select one scorer explicitly. Available scorers: {sorted(options)}.")
    scorer = spec.scorer or next(iter(options))
    if options and scorer not in options:
        raise ValueError(f"Scorer {scorer!r} unavailable. Available scorers: {sorted(options)}")
    left, right = _index(a, scorer, spec.score_range), _index(b, scorer, spec.score_range)
    comp = _compatibility(a, b, spec)
    rosters = [
        _roster(src.roster, src.settings, scorer) if src.roster is not None else None
        for src in (a, b)
    ]
    planned = None
    roster_notes = []
    if spec.roster is not None:
        planned = _roster(spec.roster, a.settings, scorer)
    elif (
        rosters[0] is not None and rosters[1] is not None and rosters[0].keys() == rosters[1].keys()
    ):
        planned = rosters[0]
    if any(
        r is not None and planned is not None and r.keys() != planned.keys() for r in rosters
    ) or (planned is None and all(r is not None for r in rosters)):
        comp["status"] = "incompatible"
        comp["conflicts"].append("intended rosters differ")
        roster_notes.append("Declared rosters disagree.")
    keys = set(left) | set(right) | set(planned or {})
    for roster in rosters:
        keys.update(roster or {})
    ledger = [
        _paired_row(
            json.loads(k),
            left.get(k),
            right.get(k),
            k in planned if planned is not None else None,
            (planned or {}).get(k),
            spec,
        )
        for k in sorted(keys)
    ]
    bad_runs = [
        f"Source {src.metadata['role']} status is {src.metadata['category_status']}."
        for src in (a, b)
        if src.metadata["category_status"] not in {"MEASURED", "success"}
    ]
    counts = {
        "intended": len(planned) if planned is not None else None,
        "baseline_observed": len(left),
        "candidate_observed": len(right),
        "matched": len(left.keys() & right.keys()),
        "scored_pairs": sum(r["effect"] is not None for r in ledger),
        "missing_baseline": sum(r["baseline"] is None for r in ledger),
        "missing_candidate": sum(r["candidate"] is None for r in ledger),
        "unscored_pairs": sum(r["status"] == "unscored" for r in ledger),
        "conflicts": sum(r["status"] == "conflict" for r in ledger),
    }
    return {
        "schema_version": "finetunecheck.saved-comparison.v1",
        "producer_version": __version__,
        "spec": spec.model_dump(mode="json"),
        "arms": {"baseline": a.metadata, "candidate": b.metadata},
        "scorer": scorer,
        "pairing_keys": [
            "task",
            "task_version",
            "dataset",
            "dataset_version",
            "sample_id",
            "epoch",
            "condition",
            "scorer",
        ],
        "compatibility": comp,
        "coverage": counts,
        "roster_notes": roster_notes,
        "statistics": _statistics(ledger, spec, comp["status"], planned is not None, bad_runs),
        "ledger": ledger,
    }
