"""Serialize small synthetic Inspect logs with Inspect's public writer (no model calls)."""

import json
import sys
from pathlib import Path

from inspect_ai.log import EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.log._log import EvalConfig, EvalDataset, EvalError, EvalScorer
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Score


def create_inspect(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for arm in ("baseline", "candidate"):
        spec = EvalSpec(
            created="2026-01-01T00:00:00Z",
            task="synthetic-inspect",
            task_version="fixture-1",
            eval_id="synthetic-" + arm,
            task_id="synthetic-task",
            run_id="offline-fixture",
            dataset=EvalDataset(name="synthetic-items", samples=2, sample_ids=["one", "two"]),
            metadata={"dataset_version": "fixture-1", "template": "plain", "tokenizer": "fixture"},
            model="mockllm/" + arm,
            packages={"inspect_ai": "0.3.292"},
            config=EvalConfig(epochs=2),
            scorers=[
                EvalScorer(name="correct", options={"rubric": "fixture-1"}),
                EvalScorer(name="other"),
            ],
        )
        samples = []
        for epoch in (1, 2):
            for item in ("one", "two"):
                failed = arm == "candidate" and item == "one" and epoch == 2
                completion = f"Synthetic {arm} output for {item} in epoch {epoch}"
                samples.append(
                    EvalSample(
                        id=item,
                        epoch=epoch,
                        input=f"Synthetic item {item}",
                        target="synthetic reference",
                        output=ModelOutput.from_content(
                            spec.model,
                            completion,
                            stop_reason="max_tokens" if item == "two" and epoch == 1 else "stop",
                        ),
                        scores=None
                        if failed
                        else {
                            "correct": Score(
                                value="C" if (arm == "baseline") == (item == "one") else "I",
                                explanation="synthetic explanation",
                            ),
                            "other": Score(value=True),
                        },
                        error=EvalError(
                            message="synthetic sample failure", traceback="", traceback_ansi=""
                        )
                        if failed
                        else None,
                    )
                )
        log = EvalLog(eval=spec, samples=samples, status="success", total_samples=4)
        write_eval_log(log, str(directory / f"{arm}.json"), format="json")
        if arm == "candidate":
            write_eval_log(log, str(directory / "candidate.eval"), format="eval")
    comparison = {
        "task": "synthetic-inspect",
        "scorer": "correct",
        "score_range": [0, 1],
        "available_pairs": True,
        "arms": {"baseline": {"format": "inspect"}, "candidate": {"format": "inspect"}},
    }
    (directory / "inspect-spec.json").write_text(json.dumps(comparison, indent=2) + "\n")


if __name__ == "__main__":
    create_inspect(Path(sys.argv[1]))
