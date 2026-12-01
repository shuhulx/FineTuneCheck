"""Small synthetic saved-response example for an installed core wheel."""

from pathlib import Path

from finetunecheck.models import CategoryScore, EvalResults, JudgeVerdict
from finetunecheck.policy import evaluate_policy
from finetunecheck.rescore import rescore
from finetunecheck.saved import compare_saved
from finetunecheck.saved.report import write_outputs
from finetunecheck.study import _json_file


def run_demo(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=False)

    def scores(outputs):
        verdicts = [
            JudgeVerdict(
                sample_id=str(i),
                score=float(x == "yes"),
                judge_type="strict",
                model_output=x,
                details={"prompt": f"Synthetic yes item {i}", "reference": "yes"},
            )
            for i, x in enumerate(outputs)
        ]
        return {
            "demo": CategoryScore(
                category="demo",
                mean_score=sum(v.score or 0.0 for v in verdicts) / len(verdicts),
                num_samples=len(verdicts),
                sample_verdicts=verdicts,
                probe_digest="synthetic-v1",
                provenance={"probe_version": "1"},
            )
        }

    raw = EvalResults(
        base_model="synthetic/base",
        finetuned_model="synthetic/candidate",
        base_scores=scores(["yes", "yes"]),
        ft_scores=scores(["YES", "yes"]),
        judge_provenance={"scorer": "strict", "version": "1"},
        provenance={
            "selected_samples": {"demo": ["0", "1"]},
            "generation": {"mode": "fixture"},
            "scoring_rules": "strict",
            "inference_backend": "synthetic",
        },
    )
    source = directory / "native.json"
    _json_file(source, raw.model_dump(mode="json"))
    comparison = compare_saved(source, source, {"task": "demo"})
    # The demo ships its native log beside the report. Store that portable location,
    # while checking output aliases against the file actually read.
    for arm in comparison["arms"].values():
        arm["source_path"] = source.name
    ledger = directory / "comparison.json"
    write_outputs(comparison, ledger, directory / "comparison.html", [source], "saved.html.j2")
    rubric = {
        "schema_version": "ftcheck.rubric/v1",
        "scorer": "text",
        "version": "2",
        "rule": "strip_casefold_text",
    }
    policy = {
        "schema_version": "ftcheck.policy/v1",
        "required_categories": ["demo"],
        "max_regressions": 0,
        "min_coverage": 1.0,
    }
    revised = rescore(ledger, rubric)
    for name, doc in (
        ("rubric", rubric),
        ("policy", policy),
        ("rescored", revised),
        ("before", evaluate_policy(policy, [comparison])),
        ("after", evaluate_policy(policy, [revised])),
    ):
        _json_file(directory / (name + ".json"), doc)
