"""Link matched intervention/control outcomes to independently hashed operator geometry."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from finetunecheck.bundle import _read, specification_digest
from finetunecheck.models import StrictModel
from finetunecheck.saved.compare import _paired_row, _statistics
from finetunecheck.saved.schema import ComparisonSpec


class Operator(StrictModel):
    id: str = Field(min_length=1)
    operator_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    order: list[str] = Field(min_length=1)


class Design(StrictModel):
    model_weight_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hook: str = Field(min_length=1)
    donor: str = Field(min_length=1)
    recipient: str = Field(min_length=1)
    seed: int = Field(strict=True)
    hypothesis: str = Field(min_length=1)
    control: Operator
    intervention: Operator


class Intervention(StrictModel):
    schema_version: Literal["ftcheck.intervention/v1"]
    geometry: str
    geometry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ledger: str
    ledger_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    design: Design


def intervention(manifest: Path) -> dict:
    doc, md = _read(manifest)
    protocol = Intervention.model_validate(doc)
    design = protocol.design
    geom, gs = _read(manifest.parent / protocol.geometry)
    ledger, ls = _read(manifest.parent / protocol.ledger)
    if (gs, ls) != (protocol.geometry_sha256, protocol.ledger_sha256):
        raise ValueError("Outcome or geometry bytes differ from the expected digest")
    if (
        geom.get("schema_version") != "mergelens.affine-geometry.v1"
        or ledger.get("schema_version") != "finetunecheck.saved-comparison.v1"
    ):
        raise ValueError("Unsupported geometry or outcome schema")
    if (geom.get("model_weight_sha256"), geom.get("hook")) != (
        design.model_weight_sha256,
        design.hook,
    ):
        raise ValueError("Geometry model or hook does not match the design")
    if design.control.id == design.intervention.id:
        raise ValueError("Control and intervention identities must be distinct")
    settings = []
    for role, kind in (("baseline", "control"), ("candidate", "intervention")):
        op = getattr(design, kind)
        if geom["operator_sha256"].get(kind) != op.operator_sha256:
            raise ValueError(f"{kind} operator digest mismatch")
        arm = ledger["arms"][role]
        if (
            arm["role"] != role
            or arm.get("weight_content_sha256") != design.model_weight_sha256
            or ledger["spec"]["arms"][role].get("weight_content_sha256")
            != design.model_weight_sha256
        ):
            raise ValueError(f"Outcome model or role differs on {kind}")
        protocol_settings = dict(arm["settings"])
        gen = dict(protocol_settings.get("generation") or {})
        binding = gen.pop("intervention", None)
        expected = {
            **op.model_dump(),
            **design.model_dump(include={"hook", "donor", "recipient", "seed"}),
        }
        if binding != expected:
            raise ValueError(f"Logged {kind} intervention design differs")
        protocol_settings["generation"] = gen
        protocol_settings.pop("model", None)
        settings.append(protocol_settings)
    spec = ComparisonSpec.model_validate(ledger["spec"])
    rows = ledger["ledger"]
    reasons = []
    if (
        settings[0] != settings[1]
        or any(v is None or v == "" for v in settings[0].values())
        or not settings[0]["generation"]
    ):
        reasons.append("Held evaluation conditions differ or are incomplete.")
    if len({specification_digest(row["unit"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate outcome unit identities")
    if (
        ledger["coverage"]["intended"] != len(rows)
        or not rows
        or any(row.get("planned") is not True for row in rows)
    ):
        reasons.append("Common intended roster is unavailable or inconsistent.")
    if any(r["status"] == "conflict" for r in rows) or any(
        c != "generation" for c in ledger["compatibility"]["conflicts"]
    ):
        reasons.append("The source comparison records a conflict beyond the intended operator.")
    evidence = []
    for r in rows:
        pair = [r[k] for k in ("baseline", "candidate")]
        checked = _paired_row(
            r["unit"], pair[0], pair[1], r["planned"], r["declared_cluster_id"], spec
        )
        if any(r[k] != checked[k] for k in ("effect", "status", "cluster_id")):
            raise ValueError(
                "Paired outcomes differ from their underlying scores or unit identities"
            )
        if any(v and v.get("prompt") is None for v in pair):
            reasons.append("Observed inputs are unrecorded.")
        if all(pair) and any(
            pair[0].get(k) != pair[1].get(k)
            for k in ("prompt", "target", "choices", "judge_provenance")
        ):
            reasons.append("Inputs, references or scorer provenance differ.")
        row = {k: r[k] for k in ("unit", "cluster_id", "status", "effect")}
        for k, item in zip(("control", "intervention"), pair, strict=True):
            row[k] = (
                None
                if item is None
                else {
                    f: item[f]
                    for f in ("score", "output", "prompt", "source_ref", "source_sha256", "status")
                }
            )
        evidence.append(row)
    stats = None
    if not reasons:
        run_errors = [
            role
            for role, a in ledger["arms"].items()
            if a["category_status"] not in ("success", "MEASURED")
        ]
        stats = _statistics(rows, spec, "compatible", True, run_errors)
    immutable = {
        "design": design.model_dump(mode="json"),
        "evaluation": {k: v for k, v in spec.model_dump(mode="json").items() if k != "arms"},
        "held_conditions": settings,
        "roster": sorted((r["unit"] for r in rows if r["planned"]), key=specification_digest),
    }
    from finetunecheck.bundle import _portable

    _portable(immutable)
    return {
        "schema_version": "ftcheck.intervention-result/v1",
        "availability": "withheld" if reasons else "available",
        "limitations": sorted(set(reasons)),
        "manifest_sha256": md,
        "geometry_sha256": gs,
        "ledger_sha256": ls,
        "specification_sha256": specification_digest(immutable),
        "specification": immutable,
        "coverage": ledger["coverage"],
        "statistics": stats,
        "records": evidence,
        "interpretation": "Measured response differences under the declared controlled operation. Natural mediation, mechanistic identification and population safety require separate evidence.",
    }
