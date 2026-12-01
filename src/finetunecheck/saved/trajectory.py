"""Ordered, offline checkpoint contrasts on one prespecified evaluation roster."""

from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from finetunecheck._version import __version__
from finetunecheck.models import StrictModel
from finetunecheck.saved.compare import compare_sources
from finetunecheck.saved.readers import Source, load_source
from finetunecheck.saved.schema import Arm, ComparisonSpec


class Checkpoint(StrictModel):
    id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    arm: Arm

    @model_validator(mode="after")
    def require_native_role(self):
        if self.arm.format == "native" and self.arm.source_arm is None:
            raise ValueError("Select source_arm (base or ft) for every native checkpoint.")
        return self


class TrajectorySpec(StrictModel):
    checkpoints: list[Checkpoint] = Field(min_length=2)
    comparison: dict[str, Any]

    @model_validator(mode="after")
    def check_design(self):
        if len({point.id for point in self.checkpoints}) != len(self.checkpoints):
            raise ValueError("Checkpoint IDs must be unique in the declared order.")
        if self.comparison.get("purpose", "weights") != "weights" or "arms" in self.comparison:
            raise ValueError("Trajectories require purpose=weights and per-checkpoint arms.")
        if not self.comparison.get("scorer") or not self.comparison.get("roster"):
            raise ValueError("Declare a common intended roster and one scorer for the trajectory.")
        if self.comparison.get("available_pairs"):
            raise ValueError(
                "Trajectories require the common intended roster, without available-pair selection."
            )
        return self


def _contrast(a: Source, b: Source, spec: ComparisonSpec, before: str, after: str) -> dict:
    pair = compare_sources(a, b, spec)
    reasons = []
    if pair["compatibility"]["status"] != "compatible":
        reasons.append("Held evaluation conditions differ or are unknown.")
    held = (
        "task",
        "task_version",
        "dataset",
        "dataset_version",
        "judge",
        "template",
        "tokenizer",
        "generation",
        "evaluation",
    )
    if any(source.settings[field] in ("", {}) for source in (a, b) for field in held):
        reasons.append("An empty protocol declaration cannot establish the held settings.")
    if a.metadata.get("producer_version") != b.metadata.get("producer_version"):
        reasons.append("Evaluation producer versions differ.")
    if pair["coverage"]["conflicts"]:
        reasons.append("Conflicting evaluation records.")
    if any(
        r[side] and r[side]["prompt"] is None
        for r in pair["ledger"]
        for side in ("baseline", "candidate")
    ):
        reasons.append("Recorded inputs are missing for one or more observed rows.")
    if any(
        (r["baseline"].get(field) is None) != (r["candidate"].get(field) is None)
        for r in pair["ledger"]
        if r["baseline"] and r["candidate"]
        for field in ("target", "choices")
    ):
        reasons.append("Targets or choices are recorded on only one side.")
    stats = pair["statistics"]
    links = []
    for row in pair["ledger"]:
        record = {
            "unit": row["unit"],
            "cluster_id": row["cluster_id"],
            "status": row["status"],
            "issues": row["issues"],
        }
        for side in ("baseline", "candidate"):
            value = row[side]
            record[side] = (
                {k: value[k] for k in ("source_ref", "status", "score", "truncated")}
                if value
                else None
            )
        links.append(record)
    return {
        "from": before,
        "to": after,
        "status": "conditions_unverified"
        if reasons
        else "incomplete"
        if stats["mean_effect"] is None
        else "measured",
        "reasons": reasons,
        "compatibility": pair["compatibility"],
        "coverage": pair["coverage"],
        "mean_effect": None if reasons else stats["mean_effect"],
        "finite_roster_sensitivity": None if reasons else stats["missing_sensitivity"],
        "records": links,
    }


def compare_trajectory(manifest: TrajectorySpec | dict, base_dir: str | Path = ".") -> dict:
    """Compare adjacent and initial-to-current checkpoints, in manifest order.

    Each distinct entry is read once. At most the anchor, previous and current
    decoded sources are required, plus the compact report and current contrast.
    """
    manifest = TrajectorySpec.model_validate(manifest)
    points = manifest.checkpoints
    options = {**manifest.comparison, "purpose": "weights"}

    def protocol(i: int, j: int) -> ComparisonSpec:
        return ComparisonSpec.model_validate(
            {
                **options,
                "arms": {
                    "baseline": points[i].arm.model_dump(),
                    "candidate": points[j].arm.model_dump(),
                },
            }
        )

    spec = protocol(0, 1)

    def load(point: Checkpoint) -> Source:
        return load_source(
            Path(base_dir) / point.path, point.arm, "checkpoint", spec.task, spec.scorer
        )

    anchor = previous = load(points[0])
    metadata = [{**anchor.metadata, "id": points[0].id}]
    contrasts = []
    for i, point in enumerate(points[1:], 1):
        current = load(point)
        metadata.append({**current.metadata, "id": point.id})
        adjacent = _contrast(previous, current, protocol(i - 1, i), points[i - 1].id, point.id)
        contrasts.append(
            {**adjacent, "relations": ["adjacent", "from_initial"] if i == 1 else ["adjacent"]}
        )
        if i > 1:
            cumulative = _contrast(anchor, current, protocol(0, i), points[0].id, point.id)
            contrasts.append({**cumulative, "relations": ["from_initial"]})
        previous = current
    return {
        "schema_version": "finetunecheck.trajectory.v1",
        "producer_version": __version__,
        "comparison": spec.model_dump(mode="json", exclude={"arms"}),
        "checkpoints": metadata,
        "contrasts": contrasts,
        "interpretation": "Descriptive finite-roster effects conditional on the recorded settings and checkpoint order. The trajectory does not identify a causal training effect.",
    }
