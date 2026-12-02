"""FineTuneCheck CLI — evaluate fine-tuning outcomes from the command line."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

import typer
from rich.console import Console

from finetunecheck.monitor import app as monitor_app
from finetunecheck.reliability import app as reliability_app
from finetunecheck.research.cli import app as research_app
from finetunecheck.study import app as study_app


def _version_callback(value: bool) -> None:
    if value:
        from finetunecheck._version import __version__

        typer.echo(f"finetunecheck {__version__}")
        raise typer.Exit()


app = typer.Typer(
    name="ftcheck",
    help="FineTuneCheck -- Evaluate fine-tuning outcomes with forgetting detection.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
app.add_typer(monitor_app, name="monitor")
app.add_typer(reliability_app, name="reliability")
app.add_typer(study_app, name="study")
app.add_typer(research_app, name="research")
console = Console()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """FineTuneCheck -- Evaluate fine-tuning outcomes with forgetting detection."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


DeviceChoice = Literal["auto", "cpu", "cuda", "mps"]
OutputFormat = Literal["html", "json", "csv", "markdown"]


def _resolve_device(device: str) -> DeviceChoice:
    if device not in {"auto", "cpu", "cuda", "mps"}:
        raise typer.BadParameter("device must be one of: auto, cpu, cuda, mps")
    return cast(DeviceChoice, device)


def _resolve_output_format(output_format: str) -> OutputFormat:
    if output_format not in {"html", "json", "csv", "markdown"}:
        raise typer.BadParameter("format must be one of: html, json, csv, markdown")
    return cast(OutputFormat, output_format)


def _generate_report(results, output: str, fmt: str) -> str:
    """Write report in the requested format and return the path."""
    if fmt == "html":
        from finetunecheck.report.generator import ReportGenerator

        return ReportGenerator().generate(results, output)
    elif fmt == "json":
        from finetunecheck.report.exporters import JSONExporter

        return JSONExporter.export(results, output)
    elif fmt == "csv":
        from finetunecheck.report.exporters import CSVExporter

        return CSVExporter.export(results, output)
    elif fmt == "markdown":
        from finetunecheck.report.exporters import MarkdownExporter

        return MarkdownExporter.export(results, output)
    else:
        console.print(f"[red]Unknown format: {fmt}[/red]")
        raise typer.Exit(1)


def _print_results(results) -> None:
    """Pretty-print results to the terminal using rich."""
    from finetunecheck.utils.formatting import (
        print_category_scores,
        print_concerns,
        print_recommendations,
        print_verdict,
    )

    console.print()
    print_verdict(results.verdict, results.roi_score, results.summary)
    console.print()
    print_category_scores(results.base_scores, results.ft_scores)

    if results.forgetting:
        f = results.forgetting
        console.print()
        console.print(f"[bold]Forgetting pattern:[/bold] {f.pattern.value}")
        bwt = f"{f.backward_transfer:+.3f}" if f.backward_transfer is not None else "unavailable"
        console.print(f"[bold]Backward transfer:[/bold] {bwt}")
        if f.most_affected:
            console.print(f"[bold]Most affected:[/bold] [red]{', '.join(f.most_affected)}[/red]")
        if f.resilient:
            console.print(f"[bold]Resilient:[/bold] [green]{', '.join(f.resilient)}[/green]")

    print_concerns(results.concerns)
    print_recommendations(results.recommendations)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def run(
    base_model: str = typer.Argument(..., help="Base model path or HuggingFace ID"),
    finetuned_model: str = typer.Argument(..., help="Fine-tuned model path or HuggingFace ID"),
    target_task: str | None = typer.Option(None, "--target-task", "-t", help="Target task name"),
    target: list[str] | None = typer.Option(
        None, "--target", help="Target probe category; repeat for multiple targets"
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        "-p",
        help="Evaluation profile (e.g. code, chat, safety)",
    ),
    num_samples: int = typer.Option(100, "--num-samples", "-n", help="Samples per probe"),
    deep: bool = typer.Option(False, "--deep", help="Enable deep analysis (CKA, spectral, etc.)"),
    deep_samples: int = typer.Option(
        50,
        "--deep-samples",
        min=1,
        help="Experimental deep-analysis text count (bundled corpus: 50)",
    ),
    report: str | None = typer.Option(None, "--report", "-r", help="Output report path"),
    output_format: str = typer.Option(
        "html", "--format", "-f", help="Report format: html, json, csv, markdown"
    ),
    device: str = typer.Option("auto", "--device", help="Device: auto, cpu, cuda, mps"),
    judge: str = typer.Option(
        "auto",
        "--judge",
        help="Dedicated judge: openai:<model>, anthropic:<model>, or local:<model>",
    ),
    exit_code: bool = typer.Option(
        False,
        "--exit-code",
        help="Return non-zero for POOR, HARMFUL, or INSUFFICIENT_EVIDENCE",
    ),
    cache: bool = typer.Option(True, "--cache/--no-cache", help="Cache baseline results"),
) -> None:
    """Compare a fine-tuned model with its base model."""
    if num_samples <= 0:
        console.print("[red]Error: --num-samples must be greater than 0.[/red]")
        raise typer.Exit(1)

    from finetunecheck.config import EvalConfig
    from finetunecheck.eval.runner import EvalRunner
    from finetunecheck.models import Verdict

    config = EvalConfig(
        base_model=base_model,
        finetuned_model=finetuned_model,
        target_tasks=target or ([target_task] if target_task else []),
        num_samples=num_samples,
        deep_analysis=deep,
        deep_analysis_samples=deep_samples,
        device=_resolve_device(device),
        judge_model=judge,
        cache_baseline=cache,
        output_format=_resolve_output_format(output_format),
    )

    if profile:
        from finetunecheck.profiles.loader import ProfileLoader

        config = ProfileLoader.apply_to_config(profile, config)

    with console.status("[bold cyan]Running evaluation...[/bold cyan]", spinner="dots"):
        runner = EvalRunner(config)
        try:
            results = runner.run()
        except (ImportError, OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    _print_results(results)

    if report:
        path = _generate_report(results, report, output_format)
        console.print(f"\n[bold green]Report saved:[/bold green] {path}")

    if exit_code and results.verdict in (
        Verdict.POOR,
        Verdict.HARMFUL,
        Verdict.INSUFFICIENT_EVIDENCE,
    ):
        raise typer.Exit(1)


@app.command()
def quick(
    base_model: str = typer.Argument(..., help="Base model path or HuggingFace ID"),
    finetuned_model: str = typer.Argument(..., help="Fine-tuned model path or HuggingFace ID"),
    report: str | None = typer.Option(None, "--report", "-r", help="Output report path"),
    device: str = typer.Option("auto", "--device", help="Device: auto, cpu, cuda, mps"),
) -> None:
    """Offline deterministic smoke evaluation on four lightweight categories."""
    from finetunecheck.config import QuickConfig
    from finetunecheck.eval.runner import EvalRunner

    config = QuickConfig(
        base_model=base_model,
        finetuned_model=finetuned_model,
        device=_resolve_device(device),
    )

    with console.status("[bold cyan]Running quick evaluation...[/bold cyan]", spinner="dots"):
        runner = EvalRunner(config)
        try:
            results = runner.run()
        except (ImportError, OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    _print_results(results)

    if report:
        path = _generate_report(results, report, "html")
        console.print(f"\n[bold green]Report saved:[/bold green] {path}")


@app.command()
def compare(
    base_model: str = typer.Argument(..., help="Base model path or HuggingFace ID"),
    finetuned_models: list[str] = typer.Argument(
        ..., help="Fine-tuned model paths (space-separated)"
    ),
    target_task: str | None = typer.Option(None, "--target-task", "-t", help="Target task name"),
    target: list[str] | None = typer.Option(
        None, "--target", help="Target probe category; repeat for multiple targets"
    ),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Evaluation profile"),
    judge: str = typer.Option(
        "auto",
        "--judge",
        help="Dedicated judge: openai:<model>, anthropic:<model>, or local:<model>",
    ),
    report: str | None = typer.Option(None, "--report", "-r", help="Output report path"),
    device: str = typer.Option("auto", "--device", help="Device"),
    num_samples: int = typer.Option(100, "--num-samples", "-n", help="Samples per probe"),
) -> None:
    """Compare multiple fine-tuning runs against the same base model."""
    if num_samples <= 0:
        console.print("[red]Error: --num-samples must be greater than 0.[/red]")
        raise typer.Exit(1)

    from finetunecheck.compare.multi_run import MultiRunComparator
    from finetunecheck.config import EvalConfig

    ft_map = {f"run_{i}": path for i, path in enumerate(finetuned_models)}

    config = EvalConfig(
        base_model=base_model,
        finetuned_model="placeholder",  # overridden per run
        target_tasks=target or ([target_task] if target_task else []),
        num_samples=num_samples,
        device=_resolve_device(device),
        judge_model=judge,
    )
    if profile:
        from finetunecheck.profiles.loader import ProfileLoader

        config = ProfileLoader.apply_to_config(profile, config)

    with console.status(f"[bold cyan]Comparing {len(ft_map)} runs...[/bold cyan]", spinner="dots"):
        comparator = MultiRunComparator()
        try:
            result = comparator.compare(base_model, ft_map, config)
        except (ImportError, OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    # Print results for each run
    for name, res in result.runs.items():
        console.print(f"\n[bold]--- {name}: {res.finetuned_model} ---[/bold]")
        _print_results(res)

    # Print comparison summary
    console.rule("[bold]Comparison Summary[/bold]")
    console.print(f"[bold]Best overall (ROI):[/bold]      {result.best_run}")
    console.print(f"[bold]Best target perf:[/bold]        {result.best_target_perf}")
    console.print(f"[bold]Least forgetting:[/bold]        {result.least_forgetting}")
    console.print(f"[bold]Pareto frontier:[/bold]         {', '.join(result.pareto_frontier)}")
    console.print()
    console.print(f"[italic]{result.recommendation}[/italic]")

    if report:
        from finetunecheck.report.generator import ReportGenerator

        path = ReportGenerator().generate_comparison(result, report)
        console.print(f"\n[bold green]Report saved:[/bold green] {path}")


@app.command(name="serve")
def serve(
    stdio: bool = typer.Option(True, "--stdio", help="Use stdio transport (default)"),
) -> None:
    """Start MCP server for AI assistant integration."""
    import asyncio

    try:
        from finetunecheck.mcp.server import main as mcp_main
    except ModuleNotFoundError as exc:
        if exc.name == "mcp":
            raise typer.BadParameter('MCP requires: pip install "finetunecheck[mcp]"') from exc
        raise

    asyncio.run(mcp_main())


@app.command(name="list-profiles")
def list_profiles() -> None:
    """List available evaluation profiles."""
    from rich.table import Table

    from finetunecheck.profiles.loader import ProfileLoader

    names = ProfileLoader.list()

    if not names:
        console.print("[yellow]No profiles found.[/yellow]")
        return

    table = Table(title="Available Profiles", show_lines=True)
    table.add_column("Profile", style="bold cyan", min_width=15)
    table.add_column("Description", min_width=50)

    for name in names:
        profile = ProfileLoader.get(name)
        table.add_row(name, profile.description)

    console.print(table)


@app.command(name="list-probes")
def list_probes() -> None:
    """List available probe sets."""
    from rich.table import Table

    from finetunecheck.probes.registry import ProbeRegistry

    names = ProbeRegistry.list()

    if not names:
        console.print("[yellow]No probe sets found.[/yellow]")
        console.print(
            "Built-in probes will be available once JSON files are placed in probes/builtin/."
        )
        return

    table = Table(title="Available Probe Sets", show_lines=True)
    table.add_column("Name", style="bold cyan")
    table.add_column("Category")
    table.add_column("Judge")
    table.add_column("Samples", justify="right")

    for name in names:
        probe = ProbeRegistry.get(name)
        table.add_row(
            probe.name,
            probe.category or "-",
            probe.judge_type.value,
            str(len(probe.samples)),
        )

    console.print(table)


@app.command("compare-saved")
def compare_saved_cmd(
    baseline: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    candidate: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    spec: Path = typer.Option(
        ..., exists=True, dir_okay=False, help="Comparison specification JSON."
    ),
    json_out: Path = typer.Option(..., help="Write the versioned evidence ledger here."),
    html_out: Path = typer.Option(..., help="Write the self-contained HTML report here."),
) -> None:
    """Compare saved evaluations offline using declared roles, scorer and pairing rules."""
    from finetunecheck.saved import compare_saved
    from finetunecheck.saved.readers import read_bytes, read_json
    from finetunecheck.saved.report import write_report

    try:
        if any(
            p.resolve() == spec.resolve() or (p.exists() and p.samefile(spec))
            for p in (json_out, html_out)
        ):
            raise ValueError("Output paths must differ from the input specification.")
        result = compare_saved(baseline, candidate, read_json(read_bytes(spec)))
        write_report(result, json_out, html_out)
    except (ValueError, OSError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"{result['statistics']['status']} · {result['coverage']['scored_pairs']} scored pairs"
    )
    typer.echo(f"JSON {json_out}\nHTML {html_out}")


@app.command("trajectory")
def trajectory_cmd(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    json_out: Path = typer.Option(...),
    html_out: Path = typer.Option(...),
) -> None:
    """Compare adjacent and initial-to-current checkpoints on a common evaluation roster."""
    from finetunecheck.saved import compare_trajectory
    from finetunecheck.saved.readers import read_bytes, read_json
    from finetunecheck.saved.report import write_outputs

    try:
        result = compare_trajectory(read_json(read_bytes(manifest)), base_dir=manifest.parent)
        inputs = [manifest, *(arm["source_path"] for arm in result["checkpoints"])]
        write_outputs(result, json_out, html_out, inputs, "trajectory.html.j2")
    except (ValueError, OSError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(result['checkpoints'])} checkpoints; {len(result['contrasts'])} contrasts")


@app.command()
def version() -> None:
    """Print version."""
    from finetunecheck._version import __version__

    typer.echo(f"finetunecheck {__version__}")


def main() -> None:
    """Entry point for the CLI."""
    app()


@app.command("policy")
def policy_cmd(
    policy: Path, comparisons: list[Path], output: Path = typer.Option(..., "--output", "-o")
) -> None:
    """Apply a research regression policy to saved paired comparisons."""
    from finetunecheck.bundle import _read
    from finetunecheck.policy import evaluate_policy
    from finetunecheck.study import _json_file, _outputs

    try:
        _outputs([output], [policy, *comparisons])
        pol, pol_hash = _read(policy)
        sources = [_read(p) for p in comparisons]
        result = evaluate_policy(pol, [doc for doc, _ in sources])
        result.update(policy_sha256=pol_hash, comparison_sha256=[sha for _, sha in sources])
        _json_file(output, result)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{result['status']} · {result['observed_regressions']} observed regressions")
    raise typer.Exit(result["exit_code"])


@app.command("rescore")
def rescore_cmd(
    ledger: Path, rubric: Path, output: Path = typer.Option(..., "--output", "-o")
) -> None:
    """Apply a versioned deterministic rubric to existing responses."""
    import json

    from finetunecheck.bundle import _read
    from finetunecheck.rescore import rescore
    from finetunecheck.study import _outputs

    try:
        result = rescore(ledger, _read(rubric)[0])
        sources = [Path(a["source_path"]) for a in result["comparison"]["arms"].values()]
        _outputs([output], [ledger, rubric, *sources])
        encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Rescored {result['comparison']['coverage']['scored_pairs']} pairs · {output}")


@app.command("demo")
def demo_cmd(directory: Path) -> None:
    """Create and review a synthetic response pair in a new directory."""
    from finetunecheck.demo import run_demo

    try:
        run_demo(directory)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        "Synthetic policy: violated before rubric correction; satisfied after. See before.json and after.json."
    )


if __name__ == "__main__":
    main()
