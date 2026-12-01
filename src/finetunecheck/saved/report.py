"""File outputs for saved comparisons. Jinja escapes every imported string."""

from __future__ import annotations

import json
from pathlib import Path

from finetunecheck.report.generator import ReportGenerator


def write_report(result: dict, json_out: str | Path, html_out: str | Path) -> None:
    """Write evidence and a self-contained HTML ledger without overwriting inputs."""
    sources = [arm["source_path"] for arm in result["arms"].values()]
    write_outputs(result, json_out, html_out, sources, "saved.html.j2")


def write_outputs(
    result: dict, json_out: str | Path, html_out: str | Path, inputs: list, template: str
) -> None:
    json_path, html_path = Path(json_out), Path(html_out)
    sources = {Path(path).resolve() for path in inputs}
    targets = [json_path.resolve(), html_path.resolve()]
    if len(set(targets)) != 2 or sources.intersection(targets):
        raise ValueError("Choose distinct JSON and HTML output paths outside the input files.")
    for path in (json_path, html_path):
        if path.exists() and any(path.samefile(source) for source in sources):
            raise ValueError("Output aliases an input file.")
    if json_path.exists() and html_path.exists() and json_path.samefile(html_path):
        raise ValueError("Outputs refer to the same file.")
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    html = ReportGenerator().env.get_template(template).render(r=result)
    for path, contents in ((json_path, encoded + "\n"), (html_path, html)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
