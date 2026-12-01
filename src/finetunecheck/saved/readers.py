"""Data-only loading. No execution, model inference or rescoring."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finetunecheck.models import EvalResults
from finetunecheck.saved.schema import Arm, Observation


@dataclass
class Source:
    settings: dict[str, Any]
    records: list[dict[str, Any]]
    roster: list[Observation] | None
    metadata: dict[str, Any]
    scorers: set[str]


def read_bytes(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("This in-memory reader supports local files up to 64 MiB.")
    return data


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Ambiguous duplicate JSON field: {key!r}")
        result[key] = value
    return result


def read_json(data: bytes):
    return json.loads(data, object_pairs_hook=_unique)


def _pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def read_native(data: bytes, side: str, task: str | None) -> Source:
    raw = read_json(data)
    if not isinstance(raw, dict) or raw.get("result_schema_version") != "2.0.0":
        raise ValueError("Expected native EvalResults JSON with result_schema_version 2.0.0.")
    result = EvalResults.model_validate(raw)
    scores = result.base_scores if side == "base" else result.ft_scores
    if task is None and len(scores) != 1:
        raise ValueError(
            f"Select one task in the comparison spec. Available tasks: {sorted(scores)}"
        )
    task = task or next(iter(scores))
    if task not in scores or scores[task].category != task:
        raise ValueError(f"Task {task!r} missing or mislabelled in {side}_scores.")
    cat = scores[task]
    if not cat.sample_verdicts and (cat.mean_score is not None or cat.sample_scores):
        raise ValueError("Aggregate-only category. Export sample_verdicts with stable sample IDs.")
    prefix = f"/{side}_scores/{_pointer(task)}"
    probe = cat.provenance.get("probe_provenance") or {}
    settings = dict(
        model=result.base_model if side == "base" else result.finetuned_model,
        task=task,
        task_version=cat.provenance.get("probe_version"),
        dataset=probe.get("dataset") or task,
        dataset_version=cat.probe_digest,
        tokenizer=None,
        template=None,
        generation=result.provenance.get("generation"),
        judge=result.judge_provenance or None,
        evaluation={
            "scoring_rules": result.provenance.get("scoring_rules"),
            "backend": result.provenance.get("inference_backend"),
        }
        if result.provenance.get("scoring_rules") and result.provenance.get("inference_backend")
        else None,
    )
    records = []
    regressions = result.forgetting.regressions if result.forgetting else []
    prompts = {(r.category, r.sample_id): r.prompt for r in regressions}
    for i, verdict in enumerate(cat.sample_verdicts):
        details = verdict.details
        unit = Observation(
            sample_id=verdict.sample_id,
            epoch=details.get("epoch", 1),
            condition=details.get("condition", ""),
            cluster_id=details.get("cluster_id"),
        )
        records.append(
            dict(
                unit=unit,
                scorer=verdict.judge_type or None,
                judge_provenance=verdict.provenance,
                score=verdict.score,
                status=verdict.status.value.lower(),
                error=verdict.error,
                prompt=details.get("prompt", prompts.get((task, verdict.sample_id))),
                target=details.get("reference"),
                output=verdict.model_output,
                explanation=verdict.explanation,
                truncated=details.get("truncated"),
                source_ref=f"{prefix}/sample_verdicts/{i}",
                evidence=verdict.model_dump(mode="json"),
            )
        )
    # CategoryScore.selected_sample_ids often repeats the observed verdict IDs.
    # The runner's separately recorded selection is the intended prefix.
    selected = result.provenance.get("selected_samples", {}).get(task)
    roster = None
    if isinstance(selected, list) and all(
        r["unit"].epoch == 1 and not r["unit"].condition for r in records
    ):
        roster = [Observation(sample_id=value) for value in selected]
    return Source(
        settings,
        records,
        roster,
        {
            "source_arm": side,
            "producer_version": raw.get("package_version"),
            "category_status": cat.status.value,
            "category_error": cat.error,
            "reported_expected_count": cat.expected_samples,
            "category_provenance": cat.provenance,
        },
        {r["scorer"] for r in records if r["scorer"]},
    )


def load_source(path: Path, arm: Arm, role: str, task: str | None, scorer: str | None) -> Source:
    data = read_bytes(path)
    if arm.format == "inspect":
        if arm.source_arm:
            raise ValueError("Inspect logs have one arm. Omit source_arm.")
        from finetunecheck.saved.inspect_log import read_inspect

        source = read_inspect(data, path.suffix, task, scorer)
    else:
        source = read_native(data, arm.source_arm or ("base" if role == "baseline" else "ft"), task)
    declared = arm.protocol.model_dump(exclude_none=True)
    for key, value in declared.items():
        if source.settings.get(key) is not None and source.settings[key] != value:
            raise ValueError(f"{role} protocol declaration conflicts with logged {key}")
        source.settings[key] = value
    source.metadata.update(
        role=role,
        format=arm.format,
        source_path=str(path.resolve()),
        source_sha256=hashlib.sha256(data).hexdigest(),
        weight_content_sha256=arm.weight_content_sha256,
        settings=source.settings,
        declared_settings=sorted(declared),
    )
    return source
