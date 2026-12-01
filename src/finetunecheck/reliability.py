"""Evaluate two aligned decisions or one offline judge against saved binary references."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import typer
from pydantic import Field, model_validator

from finetunecheck.monitor import (
    ContractModel,
    FrozenThreshold,
    Name,
    _decode,
    _flag,
    _load_scores,
    _validate_heldout,
)

Binary = Annotated[int, Field(ge=0, le=1)]
T = TypeVar("T", bound=ContractModel)
app = typer.Typer(help="Compare frozen decisions or inspect offline binary judge reliability.")


class ReferenceRow(ContractModel):
    sample_id: Name
    cluster_id: Name
    label: Binary
    groups: dict[Name, Name] = Field(default_factory=dict)


class DecisionRow(ContractModel):
    sample_id: Name
    decision: Binary | None


class LabelContract(ContractModel):
    split_id: Name
    id_namespace: Name
    positive_label: Name
    negative_label: Name

    @model_validator(mode="after")
    def validate_labels(self):
        if self.positive_label == self.negative_label:
            raise ValueError("reference classes must be distinct")
        return self


class ReferenceFile(LabelContract):
    schema_version: Literal["ftcheck.reference-labels/v1"]
    cluster_definition: Name
    label_provenance: Name
    sampling_design: Literal["independent_units", "independent_clusters", "descriptive"]
    records: Annotated[list[ReferenceRow], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_design(self):
        _index(self.records)
        if self.sampling_design == "independent_units" and len(
            {row.cluster_id for row in self.records}
        ) != len(self.records):
            raise ValueError("independent_units requires distinct cluster IDs")
        return self


class DecisionFile(LabelContract):
    schema_version: Literal["ftcheck.judge-decisions/v1"]
    judge_id: Name
    judge_version: Name
    rubric: Name
    records: Annotated[list[DecisionRow], Field(min_length=1)]


def _index(rows):
    index = {row.sample_id: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate sample_id in input")
    return index


def _read(path: Path, model: type[T]) -> tuple[T, str]:
    data = path.read_bytes()
    return model.model_validate(_decode(data)), hashlib.sha256(data).hexdigest()


def _check_contract(reference, source):
    for field in LabelContract.model_fields:
        if getattr(reference, field) != getattr(source, field):
            raise ValueError(f"{field} differs from independent reference")


def _align(reference, rows):
    index = _index(rows)
    if set(index) != {r.sample_id for r in reference.records}:
        raise ValueError(
            "sample_id roster differs from reference; explicit full alignment required"
        )
    return index


def _binary(reference, path):
    source, digest = _read(Path(path), DecisionFile)
    _check_contract(reference, source)
    index = _align(reference, source.records)
    return {k: v.decision for k, v in index.items()}, {
        **source.model_dump(exclude={"records"}),
        "sha256": digest,
        "calibration": "upstream operating point unverified",
    }


def _frozen(reference, rule_path, scores_path):
    rule, rule_hash = _read(Path(rule_path), FrozenThreshold)
    scores, scores_hash = _load_scores(Path(scores_path), "heldout")
    _validate_heldout(rule, scores)
    for field in ("positive_label", "negative_label", "id_namespace", "cluster_definition"):
        if getattr(reference, field) != getattr(scores.contract, field):
            raise ValueError(f"{field} differs from reference")
    if scores.split_id != reference.split_id:
        raise ValueError("heldout split_id differs from reference")
    index = _align(reference, scores.records)
    for ref in reference.records:
        obs = index[ref.sample_id]
        if (obs.label, obs.cluster_id) != (ref.label, ref.cluster_id):
            raise ValueError(f"reference label or cluster mismatch at {ref.sample_id!r}")
    decisions = {
        k: int(_flag(v.score, rule.threshold, scores.contract.direction)) for k, v in index.items()
    }
    meta = {
        "rule": rule.model_dump(exclude={"sample_ids", "cluster_ids"}),
        "rule_sha256": rule_hash,
        "heldout_sha256": scores_hash,
        "heldout_condition": scores.condition,
        "heldout_label_provenance": scores.label_provenance,
        "heldout_sampling_design": scores.sampling_design,
    }
    return decisions, meta


# Every rate is an average of bounded binary observations on a specified denominator.
# None denotes ineligibility, including undefined conditional rates.
def _indicator(metric: str, label: int, decision: int | None) -> int | None:
    if metric == "coverage":
        return int(decision is not None)
    if decision is None:
        return None
    if metric == "accuracy":
        return int(label == decision)
    if metric == "precision":
        return label if decision == 1 else None
    if metric == "tpr":
        return decision if label == 1 else None
    if metric == "fnr":
        return 1 - decision if label == 1 else None
    if metric == "fpr":
        return decision if label == 0 else None
    raise ValueError(metric)


def _bounds(mean, n, *, paired=False, alpha=0.05):
    # Signed paired differences span [-1,1]. Individual observations span [0,1].
    low, span = (-1, 2) if paired else (0, 1)
    radius = span * math.sqrt(math.log(2 / alpha) / (2 * n))
    return [max(low, mean - radius), min(1, mean + radius)]


def _summarize(observations, design, paired=False):
    clusters = defaultdict(list)
    for cluster, value in observations:
        if value is not None:
            clusters[cluster].append(value)
    n = sum(map(len, clusters.values()))
    total = sum(sum(v) for v in clusters.values())
    result = {
        "eligible_rows": n,
        "sum": total,
        "micro_estimate": total / n if n else None,
        "uncertainty": None,
    }
    if design != "descriptive":
        values = [sum(v) / len(v) for v in clusters.values()]
        mean = math.fsum(values) / len(values) if values else None
        result["uncertainty"] = {
            "estimand": "mean_over_eligible_clusters"
            if design == "independent_clusters"
            else "mean_over_eligible_units",
            "n": len(values),
            "estimate": mean,
            "interval_95": _bounds(mean, len(values), paired=paired) if mean is not None else None,
        }
    return result


METRICS = ("coverage", "accuracy", "precision", "tpr", "fpr", "fnr")


def _single(rows, decisions, design):
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "abstain_positive": 0, "abstain_negative": 0}
    for row in rows:
        d = decisions[row.sample_id]
        key = (
            (("tn", "fp"), ("fn", "tp"))[row.label][d]
            if d is not None
            else ("abstain_positive" if row.label else "abstain_negative")
        )
        counts[key] += 1
    rates = {
        metric: _summarize(
            (
                (row.cluster_id, _indicator(metric, row.label, decisions[row.sample_id]))
                for row in rows
            ),
            design,
        )
        for metric in METRICS
    }
    rates["recall"] = rates["tpr"]
    return {"counts": counts, "rates": rates}


def _comparison(rows, left, right, design):
    result = {"left": _single(rows, left, design), "right": _single(rows, right, design)}
    deltas = {}
    # Precision conditions on each producer's predicted positives. Their denominators can differ.
    for metric in ("accuracy", "tpr", "fpr"):
        observations = []
        for row in rows:
            a = _indicator(metric, row.label, left[row.sample_id])
            b = _indicator(metric, row.label, right[row.sample_id])
            if a is not None and b is not None:
                observations.append((row.cluster_id, b - a))
        deltas[metric] = _summarize(observations, design, paired=True)
    # A difference of predictive values has two model-specific denominators. Bound
    # the two marginal rates jointly by a union bound, allowing any dependence.
    p = result["left"]["rates"]["precision"]
    q = result["right"]["rates"]["precision"]
    precision_delta = {
        "left_eligible_rows": p["eligible_rows"],
        "right_eligible_rows": q["eligible_rows"],
        "micro_estimate": None,
        "uncertainty": None,
    }
    if p["eligible_rows"] and q["eligible_rows"]:
        precision_delta["micro_estimate"] = q["micro_estimate"] - p["micro_estimate"]
        if design != "descriptive":
            u, v = p["uncertainty"], q["uncertainty"]
            lo, hi = _bounds(u["estimate"], u["n"], alpha=0.025)
            vlo, vhi = _bounds(v["estimate"], v["n"], alpha=0.025)
            precision_delta["uncertainty"] = {
                "estimand": "difference_of_producer_specific_conditional_means",
                "left_n": u["n"],
                "right_n": v["n"],
                "estimate": v["estimate"] - u["estimate"],
                "interval_95": [vlo - hi, vhi - lo],
                "method": "Bonferroni difference of Hoeffding intervals",
            }
    deltas["precision"] = precision_delta
    disagreement = _summarize(
        ((row.cluster_id, int(left[row.sample_id] != right[row.sample_id])) for row in rows), design
    )
    return {**result, "right_minus_left": deltas, "disagreement_rate": disagreement}


def _slices(ref, analyze: Callable):
    strata = defaultdict(list)
    keys = sorted({key for row in ref.records for key in row.groups})
    for row in ref.records:
        for key in keys:
            strata[(key, row.groups.get(key))].append(row)
    # Subgroups are descriptive by construction. A missing group annotation has its own row.
    return [
        {"group": key, "value": value, "n_samples": len(rows), **analyze(rows, "descriptive")}
        for (key, value), rows in sorted(
            strata.items(), key=lambda item: (item[0][0], item[0][1] is not None, item[0][1] or "")
        )
    ]


def _base(ref, digest):
    return {
        "reference": {**ref.model_dump(exclude={"records"}), "sha256": digest},
        "sample_ids": sorted(r.sample_id for r in ref.records),
        "n_samples": len(ref.records),
        "n_clusters": len({r.cluster_id for r in ref.records}),
        "uncertainty_method": (
            "descriptive_only"
            if ref.sampling_design == "descriptive"
            else "pointwise two-sided Hoeffding bounds conditional on denominator eligibility; "
            "equal weight per declared independent unit or eligible cluster"
        ),
    }


def _pair(ref, digest, left, right):
    a, ameta = left
    b, bmeta = right
    if None in a.values() or None in b.values():
        raise ValueError("paired analysis requires complete binary decisions")

    def analyze(rows, design):
        return _comparison(rows, a, b, design)

    return {
        "schema_version": "ftcheck.paired-decisions/v1",
        **_base(ref, digest),
        "left_source": ameta,
        "right_source": bmeta,
        "overall": analyze(ref.records, ref.sampling_design),
        "subgroups": _slices(ref, analyze),
        "disagreements": [
            {**r.model_dump(), "left": a[r.sample_id], "right": b[r.sample_id]}
            for r in ref.records
            if a[r.sample_id] != b[r.sample_id]
        ],
    }


def compare_monitors(left_frozen, left_heldout, right_frozen, right_heldout, reference):
    ref, digest = _read(Path(reference), ReferenceFile)
    left = _frozen(ref, left_frozen, left_heldout)
    right = _frozen(ref, right_frozen, right_heldout)
    if left[1]["heldout_condition"] != right[1]["heldout_condition"]:
        raise ValueError("heldout condition differs between score files")
    return _pair(ref, digest, left, right)


def compare_decisions(left, right, reference):
    ref, digest = _read(Path(reference), ReferenceFile)
    return _pair(ref, digest, _binary(ref, left), _binary(ref, right))


def assess_judge(predictions, reference):
    ref, digest = _read(Path(reference), ReferenceFile)
    decisions, meta = _binary(ref, predictions)

    def analyze(rows, design):
        return _single(rows, decisions, design)

    return {
        "schema_version": "ftcheck.judge-reliability/v1",
        **_base(ref, digest),
        "judge": meta,
        "overall": analyze(ref.records, ref.sampling_design),
        "subgroups": _slices(ref, analyze),
        "disagreements": [
            {**r.model_dump(), "decision": decisions[r.sample_id]}
            for r in ref.records
            if decisions[r.sample_id] != r.label
        ],
    }


def _run(output, inputs, analyze):
    try:
        if any(
            output.resolve() == p.resolve() or (output.exists() and output.samefile(p))
            for p in inputs
        ):
            raise ValueError("output aliases an input")
        result = analyze(*inputs)
        output.write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("monitors")
def monitors_command(
    left_frozen: Path,
    left_heldout: Path,
    right_frozen: Path,
    right_heldout: Path,
    reference: Path,
    output: Annotated[Path, typer.Option("-o", "--output")],
):
    """Compare two frozen score rules on one independently labeled held-out roster."""
    _run(
        output,
        (left_frozen, left_heldout, right_frozen, right_heldout, reference),
        compare_monitors,
    )


@app.command("decisions")
def decisions_command(
    left: Path,
    right: Path,
    reference: Path,
    output: Annotated[Path, typer.Option("-o", "--output")],
):
    """Compare saved binary decisions whose original calibration may be unavailable."""
    _run(output, (left, right, reference), compare_decisions)


@app.command("judge")
def judge_command(
    predictions: Path, reference: Path, output: Annotated[Path, typer.Option("-o", "--output")]
):
    """Inspect agreement and abstention against independently supplied binary labels."""
    _run(output, (predictions, reference), assess_judge)
