"""CLI for explicitly experimental offline research workflows."""

import html
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import typer

from finetunecheck.research.intervention import intervention
from finetunecheck.research.transfer import transfer
from finetunecheck.study import _outputs

app = typer.Typer(
    help="Experimental offline analysis of monitor transfer and matched interventions."
)


def _publish(files: dict[Path, str]) -> None:
    """Stage every requested file before exclusively linking its complete contents."""
    with ExitStack() as cleanup:
        staged = {}
        for target, contents in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target.parent, delete=False
            ) as f:
                temporary = Path(f.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                f.write(contents)
            staged[target] = temporary
        published = []
        try:
            for target, temporary in staged.items():
                os.link(temporary, target)
                published.append(target)
        except BaseException:
            for target in published:
                if target.exists() and target.samefile(staged[target]):
                    target.unlink()
            raise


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
        files = {output: raw + "\n"}
        if report:
            files[report] = (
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
        _publish(files)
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
