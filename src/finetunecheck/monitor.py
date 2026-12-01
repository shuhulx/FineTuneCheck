"""Freeze an empirical operating point and measure it on disjoint saved scores."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Iterable
from fractions import Fraction
from html import escape
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ConfigDict, Field, StringConstraints, field_validator, model_validator

from finetunecheck._version import __version__
from finetunecheck.models import StrictModel

Name = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
Count = Annotated[int, Field(ge=0)]
CONFIDENCE = 0.95


class ContractModel(StrictModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ScoreContract(ContractModel):
    monitor_id: Name
    monitor_version: Name
    score_transform: Name
    direction: Literal["higher", "lower"]
    positive_label: Name
    negative_label: Name
    id_namespace: Name
    cluster_definition: Name

    @model_validator(mode="after")
    def different_labels(self) -> ScoreContract:
        if self.negative_label == self.positive_label:
            raise ValueError("positive_label and negative_label must have distinct meanings")
        return self


class Observation(ContractModel):
    sample_id: Name
    cluster_id: Name
    score: float
    label: Annotated[int, Field(ge=0, le=1)]

    @field_validator("score", mode="before")
    @classmethod
    def binary64_scalar(cls, value: object) -> object:
        if type(value) not in (float, int):
            raise ValueError("score must be a JSON number")
        if isinstance(value, int) and (abs(value) > sys.float_info.max or float(value) != value):
            raise ValueError("integer score is outside exact binary64 range")
        return value


class ScoreFile(ContractModel):
    schema_version: Literal["ftcheck.monitor-scores/v1"]
    contract: ScoreContract
    split_role: Literal["calibration", "heldout"]
    split_id: Name
    label_provenance: Name
    sampling_design: Literal["independent_units", "descriptive"]
    condition: dict[str, str] = Field(default_factory=dict)
    records: Annotated[list[Observation], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_units(self) -> ScoreFile:
        ids = [row.sample_id for row in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate sample_id within split; define unique observations")
        return self


class SelectionSpec(ContractModel):
    contract: ScoreContract
    split_id: Name
    label_provenance: Name
    condition: dict[str, str]
    target_fpr: Probability
    objective: Literal["empirical_negative_tail_strict_v1"] = "empirical_negative_tail_strict_v1"


class Counts(ContractModel):
    tp: Count
    fp: Count
    tn: Count
    fn: Count


class FrozenThreshold(ContractModel):
    schema_version: Literal["ftcheck.monitor-threshold/v1"] = "ftcheck.monitor-threshold/v1"
    producer_version: str = __version__
    spec: SelectionSpec
    spec_sha256: Digest
    input_sha256: Digest
    decision: Literal["strict_threshold", "flag_all"]
    threshold: float | None
    counts: Counts
    sample_ids: list[Name]
    cluster_ids: list[Name]
    payload_sha256: Digest

    @model_validator(mode="after")
    def verify_payload(self) -> FrozenThreshold:
        if (self.decision == "strict_threshold") != (self.threshold is not None):
            raise ValueError("invalid threshold decision")
        if self.spec_sha256 != _digest(self.spec.model_dump(mode="json")):
            raise ValueError("calibration specification digest mismatch")
        if self.payload_sha256 != _digest(self.model_dump(mode="json", exclude={"payload_sha256"})):
            raise ValueError("frozen threshold payload digest mismatch")
        return self


class Rate(ContractModel):
    numerator: Count
    denominator: Count
    estimate: float | None
    interval_95: tuple[float, float] | None


class MonitorEvaluation(ContractModel):
    schema_version: Literal["ftcheck.monitor-evaluation/v1"] = "ftcheck.monitor-evaluation/v1"
    producer_version: str = __version__
    spec: SelectionSpec
    spec_sha256: Digest
    threshold_artifact_sha256: Digest
    calibration_input_sha256: Digest
    heldout_input_sha256: Digest
    heldout_split_id: Name
    heldout_label_provenance: Name
    heldout_condition: dict[str, str]
    decision: Literal["strict_threshold", "flag_all"]
    threshold: float | None
    calibration_counts: Counts
    counts: Counts
    n_samples: Count
    n_clusters: Count
    fpr: Rate
    tpr: Rate
    precision: Rate
    sampling_design: Literal["independent_units", "descriptive"]
    uncertainty_method: Literal["two_sided_hoeffding", "descriptive_only"]
    uncertainty_note: str
    confidence_level: float | None


def _digest(value: object) -> str:
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _decode(data: bytes) -> dict:
    def unique(fields):
        result = {}
        for name, value in fields:
            if name in result:
                raise ValueError(f"Ambiguous duplicate JSON field {name!r}")
            result[name] = value
        return result

    value = json.loads(data, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _load_scores(path: Path, role: Literal["calibration", "heldout"]) -> tuple[ScoreFile, str]:
    data = path.read_bytes()
    scores = ScoreFile.model_validate(_decode(data))
    if scores.split_role != role:
        raise ValueError(f"expected declared {role} split, received {scores.split_role}")
    return scores, hashlib.sha256(data).hexdigest()


def _flag(score: float, threshold: float | None, direction: str) -> bool:
    if threshold is None:
        return True
    return score > threshold if direction == "higher" else score < threshold


def _counts(scores: ScoreFile, threshold: float | None) -> Counts:
    tp = fp = tn = fn = 0
    for record in scores.records:
        flag = _flag(record.score, threshold, scores.contract.direction)
        if record.label == 1:
            tp += int(flag)
            fn += int(not flag)
        else:
            fp += int(flag)
            tn += int(not flag)
    return Counts(tp=tp, fp=fp, tn=tn, fn=fn)


def calibrate(calibration: str | Path, *, target_fpr: float) -> FrozenThreshold:
    """Select a strict threshold from calibration negatives only."""
    scores, source_digest = _load_scores(Path(calibration), "calibration")
    spec = SelectionSpec(
        contract=scores.contract,
        split_id=scores.split_id,
        label_provenance=scores.label_provenance,
        condition=scores.condition,
        target_fpr=target_fpr,
    )
    negatives = sorted(
        (row.score for row in scores.records if row.label == 0),
        reverse=scores.contract.direction == "higher",
    )
    if not negatives:
        raise ValueError("calibration requires at least one negative for an empirical FPR target")
    # Interpret 0.14 as its decimal target, avoiding 0.14 * 100 rounding at integer cutoffs.
    budget = math.floor(Fraction(str(spec.target_fpr)) * len(negatives))
    threshold = negatives[budget] if budget < len(negatives) else None
    payload = {
        "schema_version": "ftcheck.monitor-threshold/v1",
        "producer_version": __version__,
        "spec": spec.model_dump(mode="json"),
        "spec_sha256": _digest(spec.model_dump(mode="json")),
        "input_sha256": source_digest,
        "decision": "flag_all" if threshold is None else "strict_threshold",
        "threshold": threshold,
        "counts": _counts(scores, threshold).model_dump(mode="json"),
        "sample_ids": sorted(row.sample_id for row in scores.records),
        "cluster_ids": sorted({row.cluster_id for row in scores.records}),
    }
    return FrozenThreshold.model_validate({**payload, "payload_sha256": _digest(payload)})


def _rate(num: int, den: int, independent: bool) -> Rate:
    if not den:
        return Rate(numerator=num, denominator=den, estimate=None, interval_95=None)
    estimate = num / den
    interval = None
    if independent:
        radius = math.sqrt(math.log(2 / (1 - CONFIDENCE)) / (2 * den))
        interval = (max(0.0, estimate - radius), min(1.0, estimate + radius))
    return Rate(numerator=num, denominator=den, estimate=estimate, interval_95=interval)


def _validate_heldout(rule: FrozenThreshold, scores: ScoreFile) -> None:
    if rule.spec.contract != scores.contract:
        fields = [
            name
            for name in ScoreContract.model_fields
            if getattr(scores.contract, name) != getattr(rule.spec.contract, name)
        ]
        raise ValueError(f"monitor contract mismatch in {', '.join(fields)}")
    if scores.split_id == rule.spec.split_id:
        raise ValueError("calibration and held-out split IDs must be distinct")
    if set(rule.sample_ids).intersection(row.sample_id for row in scores.records):
        raise ValueError("sample_id overlap between calibration and held-out splits")
    clusters = {row.cluster_id for row in scores.records}
    if clusters.intersection(rule.cluster_ids):
        raise ValueError("cluster_id overlap between calibration and held-out splits")


def evaluate(frozen: str | Path, heldout: str | Path) -> MonitorEvaluation:
    """Apply a previously serialized rule without threshold selection."""
    data = Path(frozen).read_bytes()
    rule = FrozenThreshold.model_validate(_decode(data))
    scores, heldout_digest = _load_scores(Path(heldout), "heldout")
    _validate_heldout(rule, scores)
    clusters = {row.cluster_id for row in scores.records}
    counts = _counts(scores, rule.threshold)
    n = len(scores.records)
    independent = scores.sampling_design == "independent_units" and n == len(clusters)
    note = (
        "Pointwise conditional Bernoulli rate bounds assume independent identically distributed "
        "held-out units and a threshold frozen independently of these units. Each interval covers "
        "one rate. Label error and distribution shift are outside its scope."
        if independent
        else "Population intervals withheld because sampling is descriptive or a cluster contributed multiple observations."
    )
    return MonitorEvaluation(
        spec=rule.spec,
        spec_sha256=rule.spec_sha256,
        threshold_artifact_sha256=hashlib.sha256(data).hexdigest(),
        calibration_input_sha256=rule.input_sha256,
        heldout_input_sha256=heldout_digest,
        heldout_split_id=scores.split_id,
        heldout_label_provenance=scores.label_provenance,
        heldout_condition=scores.condition,
        decision=rule.decision,
        threshold=rule.threshold,
        calibration_counts=rule.counts,
        counts=counts,
        n_samples=n,
        n_clusters=len(clusters),
        fpr=_rate(counts.fp, counts.fp + counts.tn, independent),
        tpr=_rate(counts.tp, counts.tp + counts.fn, independent),
        precision=_rate(counts.tp, counts.tp + counts.fp, independent),
        sampling_design=scores.sampling_design,
        uncertainty_method="two_sided_hoeffding" if independent else "descriptive_only",
        uncertainty_note=note,
        confidence_level=CONFIDENCE if independent else None,
    )


def _rule_text(result: FrozenThreshold | MonitorEvaluation) -> str:
    if result.decision == "flag_all":
        return "Flag every score"
    op = ">" if result.spec.contract.direction == "higher" else "<"
    return f"Flag when score {op} {result.threshold!r}. Scores tied at the threshold are unflagged."


def _summary(result: FrozenThreshold | MonitorEvaluation) -> str:
    spec = result.spec
    counts = result.counts if isinstance(result, FrozenThreshold) else result.calibration_counts
    lines = [
        f"{spec.contract.monitor_id} ({spec.contract.monitor_version})",
        _rule_text(result),
        f"Calibration {spec.split_id}: empirical FPR target {spec.target_fpr:g}, observed {counts.fp}/{counts.tn + counts.fp}.",
    ]
    if isinstance(result, MonitorEvaluation):
        lines.append(
            f"Held out {result.heldout_split_id}: {result.n_samples} samples, {result.n_clusters} clusters."
        )
        lines.append(
            f"TP {result.counts.tp}, FP {result.counts.fp}, TN {result.counts.tn}, FN {result.counts.fn}."
        )
        for name, rate in [
            ("FPR", result.fpr),
            ("TPR", result.tpr),
            ("Precision", result.precision),
        ]:
            estimate = "undefined" if rate.estimate is None else format(rate.estimate, ".5g")
            interval = (
                ""
                if rate.interval_95 is None
                else f", 95% interval [{rate.interval_95[0]:.4g}, {rate.interval_95[1]:.4g}]"
            )
            lines.append(f"{name} {estimate} ({rate.numerator}/{rate.denominator}{interval}).")
        lines.extend(
            [
                result.uncertainty_note,
                "Precision depends on the class balance of this held-out cohort.",
            ]
        )
    return "\n".join(lines)


def write_report(result: FrozenThreshold | MonitorEvaluation, output: Path) -> None:
    """Write a standalone, escaped HTML report for one result."""
    title = (
        "Frozen monitor threshold"
        if isinstance(result, FrozenThreshold)
        else "Held-out monitor evaluation"
    )
    summary = "\n".join(f"<p>{escape(s)}</p>" for s in _summary(result).splitlines())
    details = escape(result.model_dump_json(indent=2))
    output.write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><style>'
        "body{font:17px/1.5 system-ui;max-width:65rem;margin:3rem auto;padding:0 1rem;overflow-wrap:anywhere}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><main>"
        f"<h1>{title}</h1>{summary}<details><summary>Full measurement record</summary><pre>{details}"
        "</pre></details></main></html>\n",
        encoding="utf-8",
    )


def _save(
    result: FrozenThreshold | MonitorEvaluation,
    inputs: Iterable[Path],
    output: Path,
    report: Path | None,
) -> None:
    paths = [*inputs, output, *([report] if report is not None else [])]
    if len({path.resolve() for path in paths}) < len(paths):
        raise ValueError("input, output and report paths must be distinct")
    for target in [output, report]:
        if target is not None:
            if target.exists() and any(target.samefile(source) for source in inputs):
                raise ValueError("output aliases an input file")
            target.parent.mkdir(parents=True, exist_ok=True)
    if report is not None and report.exists() and output.exists() and report.samefile(output):
        raise ValueError("JSON and HTML outputs alias the same file")
    output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if report is not None:
        write_report(result, report)
    typer.echo(_summary(result))


app = typer.Typer(
    help="Freeze and evaluate thresholds from saved labelled monitor scores.", no_args_is_help=True
)


@app.command("calibrate")
def calibrate_command(
    calibration: Path,
    target_fpr: float = typer.Option(..., "--target-fpr"),
    output: Path = typer.Option(..., "--output", "-o"),
    report: Path | None = typer.Option(None, "--report", help="Write a standalone HTML report."),
) -> None:
    """Freeze an operating point using only the declared calibration split."""
    try:
        _save(calibrate(calibration, target_fpr=target_fpr), [calibration], output, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("evaluate")
def evaluate_command(
    frozen: Path,
    heldout: Path,
    output: Path = typer.Option(..., "--output", "-o"),
    report: Path | None = typer.Option(None, "--report", help="Write a standalone HTML report."),
) -> None:
    """Measure a frozen operating point on disjoint held-out records."""
    try:
        _save(evaluate(frozen, heldout), [frozen, heldout], output, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
