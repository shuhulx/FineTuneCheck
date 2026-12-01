"""Bind local structural and saved-evaluation reports by content and ordered roles."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import typer

from finetunecheck._version import __version__
from finetunecheck.bundle import (
    _evaluate,
    _object,
    _read,
    _schema,
    _sha,
    specification_digest,
    verify_bundle,
)

app = typer.Typer(
    help="Link local structural and behavioural report artifacts.", no_args_is_help=True
)
ROLES = ("baseline", "candidate")
DIFF_SCHEMA = "mergelens.precise.v1"
LEDGER_SCHEMA = "finetunecheck.saved-comparison.v1"
MANIFEST_SCHEMA = "finetunecheck.study-manifest.v1"
LINK_SCHEMA = "finetunecheck.study-link.v1"


def _outputs(paths: list[Path], sources: list[Path]) -> None:
    outputs = [p.resolve() for p in paths]
    if len(set(outputs)) != len(outputs) or set(outputs).intersection(p.resolve() for p in sources):
        raise ValueError("Manifest, input reports and output files must use distinct locations")
    for i, out in enumerate(paths):
        if out.exists() and any(other.exists() and out.samefile(other) for other in paths[:i]):
            raise ValueError("Output files refer to the same file")
        if out.exists() and any(source.exists() and out.samefile(source) for source in sources):
            raise ValueError("An output aliases an input file")


def _json_file(path: Path, doc: dict) -> None:
    text = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def record_study(structural: Path, behavioural: Path, manifest: Path) -> dict:
    """Freeze a protocol and the two report byte digests in a portable manifest."""
    _outputs([manifest], [structural, behavioural])
    diff, ds = _read(structural)
    ledger, ls = _read(behavioural)
    spec, issues = _evaluate(diff, ledger)

    def source(path: Path, digest: str, data: dict) -> dict:
        return {
            "location": os.path.relpath(path.resolve(), manifest.resolve().parent),
            "sha256": digest,
            "schema_version": data["schema_version"],
            "producer_version": data.get("producer_version"),
        }

    result = {
        "schema_version": MANIFEST_SCHEMA,
        "producer_version": __version__,
        "execution_id": str(uuid.uuid4()),
        "comparison_specification": spec,
        "comparison_specification_sha256": specification_digest(spec),
        "artifacts": {
            "structural": source(structural, ds, diff),
            "behavioural": source(behavioural, ls, ledger),
        },
        "structural_weight_bindings": {r: diff[r].get("weight_content_sha256") for r in ROLES},
        "evaluation_logs": {
            r: {
                "sha256": ledger["arms"][r].get("source_sha256"),
                "location_as_recorded": ledger["arms"][r].get("source_path"),
            }
            for r in ROLES
        },
        "binding_status": "mismatch" if issues else "matched",
        "issues": issues,
    }
    _json_file(manifest, result)
    return result


def _ref(row: dict, role: str) -> Any:
    record = row.get(role)
    return record.get("source_ref") if isinstance(record, dict) else None


def _excerpt(diff: dict, ledger: dict, limit: int) -> dict:
    tensors = diff.get("tensors")
    rows = ledger.get("ledger")
    if not isinstance(tensors, list) or not isinstance(rows, list):
        raise ValueError("A source report is missing its tensor or sample ledger")
    changed = [
        (i, r) for i, r in enumerate(tensors) if r.get("changed_count") and r["changed_count"] > 0
    ]
    changed.sort(key=lambda x: x[1].get("normalized_l2") or 0, reverse=True)
    # Preserve source order within a class, with changed or unavailable records first.
    records = sorted(enumerate(rows), key=lambda item: item[1].get("status") == "unchanged")

    def sample(row: dict, role: str) -> dict | None:
        record = row.get(role)
        if not isinstance(record, dict):
            return None
        return {
            key: record.get(key)
            for key in ("prompt", "output", "score", "explanation", "status", "error", "truncated")
        }

    return {
        "total_tensor_rows": len(tensors),
        "changed_tensor_rows": len(changed),
        "tensors": [
            {
                "source_ref": f"/tensors/{i}",
                "name": r["name"],
                "changed_count": r["changed_count"],
                "normalized_l2": r.get("normalized_l2"),
                "status": r.get("status"),
            }
            for i, r in changed[:limit]
        ],
        "total_evaluation_rows": len(rows),
        "records": [
            {
                "source_ref": f"/ledger/{i}",
                "unit": r["unit"],
                "baseline": sample(r, "baseline"),
                "candidate": sample(r, "candidate"),
                "score_delta": r.get("delta"),
                "oriented_effect": r.get("effect"),
                "status": r.get("status"),
                "baseline_source_ref": _ref(r, "baseline"),
                "candidate_source_ref": _ref(r, "candidate"),
            }
            for i, r in records[:limit]
        ],
    }


def link_study(
    manifest: Path, *, expected_manifest_sha256: str | None = None, limit: int = 10
) -> dict:
    """Verify current files against a frozen binding; withhold joint observations on mismatches."""
    if limit < 1:
        raise ValueError("limit must be positive")
    frozen, manifest_digest = _read(manifest)
    _schema(frozen, MANIFEST_SCHEMA)
    if expected_manifest_sha256 is not None and expected_manifest_sha256 != manifest_digest:
        raise ValueError("Manifest bytes differ from the independently expected SHA-256")
    expected = frozen.get("comparison_specification_sha256")
    if (
        not _sha(expected)
        or specification_digest(_object(frozen, "comparison_specification")) != expected
    ):
        raise ValueError("Frozen specification digest mismatch")
    issues = []
    inputs = {}
    artifacts = _object(frozen, "artifacts")
    for kind in ("structural", "behavioural"):
        entry = _object(artifacts, kind)
        location = entry.get("location")
        if not isinstance(location, str) or not location:
            raise ValueError(f"Missing {kind} artifact location")
        path = manifest.parent / location
        try:
            data, digest = _read(path)
            if digest != entry.get("sha256"):
                issues.append(f"{kind}: report bytes differ from the frozen SHA-256")
            else:
                inputs[kind] = data
        except (ValueError, OSError) as exc:
            issues.append(f"{kind}: unavailable ({exc})")
    spec = frozen["comparison_specification"]
    if not issues:
        current, issues = _evaluate(inputs["structural"], inputs["behavioural"])
        if specification_digest(current) != expected:
            issues.append("Current comparison specification differs from the frozen specification")
    result = {
        "schema_version": LINK_SCHEMA,
        "producer_version": __version__,
        "execution_id": str(uuid.uuid4()),
        "manifest_execution_id": frozen.get("execution_id"),
        "manifest_sha256": manifest_digest,
        "comparison_specification_sha256": expected,
        "arms": spec["arms"],
        "artifacts": artifacts,
        "structural_weight_bindings": _object(frozen, "structural_weight_bindings"),
        "evaluation_logs": _object(frozen, "evaluation_logs"),
        "binding_status": "mismatch" if issues else "matched",
        "issues": issues,
        "availability": "withheld" if issues else "available",
        "observations": None,
    }
    if not issues:
        diff, ledger = inputs["structural"], inputs["behavioural"]
        result.update(
            {
                "observations": _excerpt(diff, ledger, limit),
                "behavioural_compatibility": ledger.get("compatibility"),
                "behavioural_statistics_status": _object(ledger, "statistics").get("status"),
                "structural_coverage": diff.get("coverage"),
                "structural_status": diff.get("status"),
            }
        )
    return result


def render_link(report: dict, manifest: Path, html: Path) -> str:
    from finetunecheck.report.generator import ReportGenerator

    paths = {"Manifest": manifest}
    paths.update(
        {
            kind.capitalize() + " JSON": manifest.parent / entry["location"]
            for kind, entry in report["artifacts"].items()
        }
    )
    links = {
        label: quote(os.path.relpath(path.resolve(), html.resolve().parent), safe="/")
        for label, path in paths.items()
    }
    return (
        ReportGenerator()
        .env.get_template("study.html.j2")
        .render(r=report, roles=ROLES, links=links)
    )


@app.command("record")
def record_command(
    structural: Path, behavioural: Path, manifest: Path = typer.Option(..., "--manifest")
):
    """Record report byte digests and the ordered comparison specification."""
    try:
        result = record_study(structural, behavioural, manifest)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{result['binding_status']}  {manifest}")


@app.command("link")
def link_command(
    manifest: Path,
    json_out: Path = typer.Option(..., "--json-out"),
    html_out: Path = typer.Option(..., "--html-out"),
    expected_manifest_sha256: str | None = None,
    limit: int = 10,
):
    """Check a recorded comparison and write a linked view of matching evidence."""
    try:
        report = link_study(
            manifest, expected_manifest_sha256=expected_manifest_sha256, limit=limit
        )
        _outputs(
            [json_out, html_out],
            [manifest, *[manifest.parent / v["location"] for v in report["artifacts"].values()]],
        )
        page = render_link(report, manifest, html_out)
        report["manifest_location"] = os.path.relpath(manifest.resolve(), json_out.resolve().parent)
        _json_file(json_out, report)
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(page, encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['binding_status']}  {html_out}")
    if report["binding_status"] != "matched":
        raise typer.Exit(1)


@app.command("bundle")
def bundle_command(manifest: Path, output: Path = typer.Option(..., "--output", "-o")) -> None:
    """Create a self-contained manifest from an existing study with local native logs."""
    from finetunecheck.bundle import BUNDLE_SCHEMA, LOG_SCHEMA

    frozen, _ = _read(manifest)
    _schema(frozen, MANIFEST_SCHEMA)
    linked = link_study(manifest)
    if linked["binding_status"] != "matched":
        raise typer.BadParameter(str(linked["issues"]))
    inputs = [
        (
            "structural",
            manifest.parent / frozen["artifacts"]["structural"]["location"],
            DIFF_SCHEMA,
        ),
        (
            "behavioural",
            manifest.parent / frozen["artifacts"]["behavioural"]["location"],
            LEDGER_SCHEMA,
        ),
    ]
    for role in ROLES:
        inputs.append(
            (
                role + "_log",
                Path(frozen["evaluation_logs"][role]["location_as_recorded"]),
                LOG_SCHEMA,
            )
        )
    _outputs([output], [manifest, *[p for _, p, _ in inputs]])
    entries = []
    for role, path, schema in inputs:
        if not path.resolve().is_relative_to(output.resolve().parent):
            raise typer.BadParameter(
                "Place all artifacts inside the bundle directory before recording"
            )
        _, sha = _read(path)
        expected = (
            frozen["artifacts"][role]["sha256"]
            if role in frozen["artifacts"]
            else frozen["evaluation_logs"][role.removesuffix("_log")]["sha256"]
        )
        if sha != expected:
            raise typer.BadParameter(f"{role} source differs from the study")
        entries.append(
            dict(
                role=role,
                location=str(path.resolve().relative_to(output.resolve().parent)),
                sha256=sha,
                schema_version=schema,
            )
        )
    _json_file(
        output,
        dict(
            schema_version=BUNDLE_SCHEMA,
            specification=frozen["comparison_specification"],
            specification_sha256=frozen["comparison_specification_sha256"],
            artifacts=entries,
        ),
    )
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    typer.echo(digest)


@app.command("verify-bundle")
def verify_bundle_command(manifest: Path, expected_sha256: str = typer.Option(...)) -> None:
    """Verify a bundle against an independently recorded manifest digest."""
    result = verify_bundle(manifest, expected_sha256)
    typer.echo(json.dumps(result, indent=2))
    if result["status"] != "verified":
        raise typer.Exit(1)
