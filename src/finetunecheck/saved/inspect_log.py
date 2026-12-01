"""Read scalar sample scores through the pinned Inspect log API (no task loading)."""

from __future__ import annotations

import io
import math
import zipfile
from importlib.metadata import version
from typing import Any

from finetunecheck.saved.readers import Source
from finetunecheck.saved.schema import Observation


def _score(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, str) and value in ("C", "I"):
        return float(value == "C")
    return None


def read_inspect(data: bytes, suffix: str, task: str | None, scorer: str | None) -> Source:
    try:
        from inspect_ai.log import read_eval_log
    except ImportError as exc:
        raise ImportError(
            "Inspect import requires Python 3.11+ and finetunecheck[inspect]."
        ) from exc
    if version("inspect-ai") != "0.3.292":
        raise ValueError("Install finetunecheck[inspect] for the tested Inspect 0.3.292 reader.")
    if suffix not in (".eval", ".json"):
        raise ValueError("Supported Inspect log suffixes are .eval and .json.")
    try:
        if suffix == ".eval":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if sum(item.file_size for item in archive.infolist()) > 64 * 1024 * 1024:
                    raise ValueError(
                        "Expanded Inspect archive exceeds the supported 64 MiB subset."
                    )
        # Hash and parse the same bytes. Only the public data reader is invoked.
        log = read_eval_log(
            io.BytesIO(data),
            format="eval" if suffix == ".eval" else "json",
            resolve_attachments="core",
        )
    except Exception as exc:
        raise ValueError(f"Cannot read local Inspect v2 sample log: {exc}") from exc
    if log.version != 2:
        raise ValueError(f"Unsupported Inspect log version {log.version}. Expected v2.")
    if not log.samples:
        raise ValueError(
            "Aggregate-only or empty Inspect log. Export full sample-level records (log_samples=True)."
        )
    run = log.eval
    if task is not None and run.task != task:
        raise ValueError(f"Requested task {task!r} differs from Inspect task {run.task!r}.")
    defs = {
        definition.name: definition.model_dump(mode="json") for definition in (run.scorers or [])
    }
    if len(defs) != len(run.scorers or []):
        raise ValueError("Duplicate Inspect scorer definitions are ambiguous.")
    choices = set(defs) | {k for sample in log.samples for k in (sample.scores or {})}
    if scorer is None and len(choices) != 1:
        raise ValueError(
            f"Select one Inspect scorer explicitly. Available scorers: {sorted(choices)}"
        )
    scorer = scorer or next(iter(choices))
    if choices and scorer not in choices:
        raise ValueError(f"Inspect scorer {scorer!r} unavailable. Available: {sorted(choices)}")
    metadata = run.metadata or {}
    settings = dict(
        model=run.model,
        task=run.task,
        task_version=str(run.task_version) if "task_version" in run.model_fields_set else None,
        dataset=run.dataset.name or run.dataset.location,
        dataset_version=metadata.get("dataset_version"),
        tokenizer=metadata.get("tokenizer"),
        template=metadata.get("template"),
        generation={
            "model_config": run.model_generate_config.model_dump(mode="json", exclude_none=True),
            "plan_config": log.plan.config.model_dump(mode="json", exclude_none=True),
        }
        if run.model_generate_config is not None
        else None,
        judge=defs.get(scorer),
        evaluation={
            "plan": log.plan.model_dump(mode="json", exclude_none=True),
            "task_args": run.task_args,
            "config": run.config.model_dump(mode="json", exclude_none=True),
            "solver": run.solver,
            "solver_args": run.solver_args,
            "model_args": run.model_args,
            "scoring_revision": run.revision.model_dump(mode="json") if run.revision else None,
            "model_roles": run.model_dump(
                mode="json", include={"model_roles"}, exclude_none=True
            ).get("model_roles", {}),
        },
    )
    records = []
    for i, sample in enumerate(log.samples):
        record = (sample.scores or {}).get(scorer)
        value = _score(record.value) if record is not None else None
        error = sample.error.message if sample.error else None
        status = "measured"
        if sample.error is not None or sample.invalidation:
            status = "error" if sample.error is not None else "invalidated"
        elif record is None:
            status = "unscored"
        elif value is None:
            status = "unsupported_score"
        stop_reasons = [choice.stop_reason for choice in sample.output.choices]
        truncation = None if not stop_reasons or "unknown" in stop_reasons else False
        if sample.limit or any(reason in {"max_tokens", "model_length"} for reason in stop_reasons):
            truncation = True
        raw = sample.model_dump(
            mode="json",
            include={
                "id",
                "epoch",
                "input",
                "target",
                "choices",
                "scores",
                "output",
                "uuid",
                "metadata",
                "error",
                "invalidation",
                "limit",
            },
        )
        prompt = raw["input"]
        if isinstance(prompt, list):
            # Message IDs are per-run display identifiers; role/content defines the prompt.
            prompt = [{k: v for k, v in msg.items() if k != "id"} for msg in prompt]
        records.append(
            dict(
                unit=Observation(
                    sample_id=sample.id,
                    epoch=sample.epoch,
                    condition=sample.metadata.get("condition", ""),
                    cluster_id=sample.metadata.get("cluster_id"),
                ),
                scorer=scorer,
                score=value,
                status=status,
                error=error,
                prompt=prompt,
                target=raw["target"],
                choices=raw["choices"],
                output=sample.output.completion if sample.output.choices else None,
                explanation=record.explanation if record is not None else None,
                truncated=truncation,
                source_ref=f"/samples/{i}",
                evidence=raw,
            )
        )
    roster = None
    if (
        run.dataset.sample_ids is not None
        and run.config.limit is None
        and run.config.sample_id is None
        and not run.shards
        and all(not record["unit"].condition for record in records)
    ):
        epochs = run.config.epochs or 1
        if epochs < 1 or epochs * len(run.dataset.sample_ids) > 1_000_000:
            raise ValueError(
                "Inspect roster is outside the supported range (1 to 1,000,000 observations)."
            )
        roster = [
            Observation(sample_id=sid, epoch=epoch)
            for sid in run.dataset.sample_ids
            for epoch in range(1, epochs + 1)
        ]
    return Source(
        settings,
        records,
        roster,
        {
            "source_arm": "single",
            "producer_version": run.packages.get("inspect_ai") or run.packages.get("inspect-ai"),
            "reader_version": "0.3.292",
            "category_status": log.status,
            "category_error": log.error.message if log.error else None,
            "dataset": run.dataset.model_dump(mode="json", exclude_none=True),
            "model_args": run.model_args,
            "reported_expected_count": log.total_samples,
            "eval_id": run.eval_id,
            "scorer_definitions": defs,
        },
        choices,
    )
