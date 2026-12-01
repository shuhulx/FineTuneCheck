"""Create a labelled synthetic EvalResults fixture for the offline comparison CLI."""

import json
import sys
from pathlib import Path

from finetunecheck.eval.scorer import Scorer
from finetunecheck.models import EvalResults, JudgeVerdict


def create_native(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    ids = ["gain", "loss", "judge-error", "truncated", "missing"]
    roster = {"synthetic-task": ids}
    arms = []
    for label, values in [
        ("baseline", [0.0, 1.0, 0.0, 1.0, 1.0]),
        ("candidate", [1.0, 0.0, None, 1.0]),
    ]:
        verdicts = [
            JudgeVerdict(
                sample_id=sample,
                score=score,
                status="ERROR" if score is None else "MEASURED",
                judge_type="fixture-scorer",
                explanation="Synthetic recorded fixture score" if score is not None else "",
                error="synthetic judge error" if score is None else None,
                model_output=f"Synthetic {label} output for {sample}",
                details={
                    "prompt": f"Synthetic prompt {sample}",
                    "truncated": sample == "truncated",
                },
            )
            for sample, score in zip(ids, values)
        ]
        category = Scorer.compute_category_scores(verdicts, "synthetic-task")
        category.probe_digest = "fixture-dataset-v1"
        category.provenance = {"probe_version": "1"}
        arms.append({"synthetic-task": category})
    result = EvalResults(
        base_model="synthetic/base",
        finetuned_model="synthetic/candidate",
        base_scores=arms[0],
        ft_scores=arms[1],
        judge_provenance={"scorer": "fixture-scorer", "version": "1"},
        provenance={
            "selected_samples": roster,
            "generation": {"mode": "fixture"},
            "scoring_rules": {"fixture": "v1"},
            "inference_backend": "synthetic",
        },
    )
    (directory / "native.json").write_text(result.model_dump_json(indent=2) + "\n")
    spec = {
        "purpose": "system",
        "task": "synthetic-task",
        "scorer": "fixture-scorer",
        "direction": "higher",
        "score_range": [0, 1],
        "available_pairs": True,
    }
    (directory / "native-spec.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    create_native(Path(sys.argv[1]))
