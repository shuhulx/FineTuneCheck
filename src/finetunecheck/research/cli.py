"""CLI for explicitly experimental offline research workflows."""

import html
import json
from pathlib import Path

import typer

from finetunecheck.research.intervention import intervention
from finetunecheck.research.transfer import transfer
from finetunecheck.study import _outputs

app = typer.Typer(
    help="Experimental offline analysis of monitor transfer and matched interventions."
)


def _run(analyze, manifest, output, report):
    try:
        # Exclusive creation prevents overwriting indirect source evidence.
        _outputs([p for p in (output, report) if p], [manifest])
        if output.exists() or (report and report.exists()):
            raise ValueError("Choose new output locations")
        result = analyze(manifest)
        raw = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if "conditions" in result:
            summary = [
                f"{c['id']}: {c['intended']} reference samples" for c in result["conditions"]
            ]
            for c in result["conditions"]:
                for regime, r in c["regimes"].items():
                    summary.append(f"{c['id']} / {regime}: {r['metrics']['counts']}")
        else:
            summary = [
                f"Availability: {result['availability']}",
                f"Coverage: {result['coverage']}",
                f"Mean paired effect: {(result['statistics'] or {}).get('mean_effect')}",
                *result["limitations"],
            ]
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as f:
            f.write(raw + "\n")
        if report:
            report.parent.mkdir(parents=True, exist_ok=True)
            with report.open("x", encoding="utf-8") as f:
                f.write(
                    "<!doctype html><meta charset=utf-8><meta name=viewport "
                    'content="width=device-width, initial-scale=1"><title>Research evidence</title>'
                    "<style>body{max-width:65rem;margin:2rem auto;padding:0 1rem;"
                    "font:1rem/1.5 system-ui;overflow-wrap:anywhere}pre{white-space:pre-wrap}</style><h1>"
                    + html.escape(result["schema_version"])
                    + "</h1><ul>"
                    + "".join("<li>" + html.escape(line) + "</li>" for line in summary)
                    + "</ul><p>"
                    + html.escape(result["interpretation"])
                    + "</p><details><summary>Underlying evidence</summary><pre>"
                    + html.escape(raw)
                    + "</pre></details>"
                )
    except (TypeError, KeyError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo("\n".join(summary))


@app.command("transfer")
def transfer_command(
    manifest: Path,
    output: Path = typer.Option(..., "--output", "-o"),
    report: Path | None = typer.Option(None),
) -> None:
    """Compare fixed and independently selected operating points across checkpoint conditions."""
    _run(transfer, manifest, output, report)


@app.command("intervention")
def intervention_command(
    manifest: Path,
    output: Path = typer.Option(..., "--output", "-o"),
    report: Path | None = typer.Option(None),
) -> None:
    """Compare matched intervention/control outcomes and verify geometry bindings."""
    _run(intervention, manifest, output, report)
