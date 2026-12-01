"""Rescore saved textual responses against recorded targets without generation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Literal

from pydantic import Field

from finetunecheck.bundle import _read, specification_digest
from finetunecheck.models import StrictModel
from finetunecheck.saved.compare import _paired_row, _statistics
from finetunecheck.saved.schema import ComparisonSpec


class Rubric(StrictModel):
    schema_version: Literal["ftcheck.rubric/v1"]
    scorer: str = Field(min_length=1)
    version: str = Field(min_length=1)
    rule: Literal["exact_text", "strip_casefold_text"]


def rescore(path: Path, rubric: Rubric | dict) -> dict:
    rubric = Rubric.model_validate(rubric)
    old, sha = _read(path)
    if old.get("schema_version") != "finetunecheck.saved-comparison.v1":
        raise ValueError("Expected a saved paired evaluation ledger")
    c = deepcopy(old)
    judge = rubric.model_dump(mode="json")
    scorer = f"{rubric.scorer}@{rubric.version}#{specification_digest(judge)}"
    c["scorer"] = scorer
    c["spec"].update(
        scorer=scorer, score_range=[0.0, 1.0], direction="higher", margin=0.0, missing_scenarios=[]
    )
    for role in ("baseline", "candidate"):
        c["arms"][role]["settings"]["judge"] = judge
        c["spec"]["arms"][role]["protocol"]["judge"] = judge
    spec = ComparisonSpec.model_validate(c["spec"])
    comp = c["compatibility"]
    comp["differences"].pop("judge", None)
    comp["conflicts"] = [k for k in comp["conflicts"] if k != "judge"]
    comp["missing_protocol"] = [k for k in comp["missing_protocol"] if k != "judge"]
    comp["status"] = (
        "incompatible"
        if comp["conflicts"]
        else "unknown"
        if comp["missing_protocol"]
        else "compatible"
    )
    ledger = []
    for index, row in enumerate(c["ledger"]):
        unit = {**row["unit"], "scorer": scorer}
        for role in ("baseline", "candidate"):
            item = row[role]
            if item is None:
                continue
            item["original_assessment"] = dict(
                status=item["status"],
                score=item["score"],
                scorer=item["scorer"],
                judge_provenance=item.get("judge_provenance"),
                explanation=item.get("explanation"),
                error=item.get("error"),
            )
            item.update(
                unit=unit,
                scorer=scorer,
                judge_provenance=judge,
                score=None,
                status="unscored",
                error=None,
                explanation=None,
            )
            text, target = item.get("output"), item.get("target")
            if (
                not isinstance(target, str)
                or not isinstance(text, str)
                or not text
                or item["original_assessment"]["status"] not in ("measured", "unknown_scorer")
            ):
                item["error"] = (
                    "Unusable response, missing text reference, or previously failed observation."
                )
            else:
                if rubric.rule == "strip_casefold_text":
                    text, target = text.strip().casefold(), target.strip().casefold()
                item.update(score=float(text == target), status="measured", explanation=rubric.rule)
            item["original_ledger_ref"] = f"/ledger/{index}/{role}"
        ledger.append(
            _paired_row(
                unit,
                row["baseline"],
                row["candidate"],
                row["planned"],
                row["declared_cluster_id"],
                spec,
            )
        )
    c["ledger"] = ledger
    c["coverage"].update(
        scored_pairs=sum(r["effect"] is not None for r in ledger),
        unscored_pairs=sum(r["status"] == "unscored" for r in ledger),
        conflicts=sum(r["status"] == "conflict" for r in ledger),
    )
    run_errors = [
        r for r, v in c["arms"].items() if v["category_status"] not in ("MEASURED", "success")
    ]
    c["statistics"] = _statistics(
        ledger, spec, comp["status"], c["coverage"]["intended"] is not None, run_errors
    )
    from finetunecheck._version import __version__

    c["producer_version"] = __version__
    return dict(
        schema_version="ftcheck.rescore/v1",
        producer_version=__version__,
        source_sha256=sha,
        rubric=judge,
        rubric_sha256=specification_digest(judge),
        original_scorer=old["scorer"],
        comparison=c,
    )
