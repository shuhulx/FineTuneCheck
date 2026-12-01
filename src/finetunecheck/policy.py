"""Finite-roster research CI policy for versioned saved-comparison reports."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from finetunecheck.models import StrictModel
from finetunecheck.saved.compare import _statistics
from finetunecheck.saved.schema import ComparisonSpec

EXIT_CODES = {"satisfied": 0, "violated": 1, "insufficient_evidence": 3, "incompatible": 4}


class RegressionPolicy(StrictModel):
    schema_version: Literal["ftcheck.policy/v1"]
    required_categories: list[str] = Field(min_length=1)
    max_regressions: int = Field(ge=0, strict=True)
    min_coverage: float = Field(gt=0, le=1)
    require_compatible: bool = True
    missing: Literal["allow", "violate", "insufficient"] = "insufficient"
    failure: Literal["allow", "violate", "insufficient"] = "insufficient"
    noninferiority_margin: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def category_names(self):
        if any(not c.strip() for c in self.required_categories) or len(
            set(self.required_categories)
        ) != len(self.required_categories):
            raise ValueError("Supply distinct nonempty category names")
        return self


def evaluate_policy(policy: RegressionPolicy | dict, comparisons: list[dict]) -> dict:
    policy = RegressionPolicy.model_validate(policy)
    issues = {key: [] for key in EXIT_CODES if key != "satisfied"}
    found = {}
    bindings = set()
    for c in comparisons:
        if c.get("schema_version") == "ftcheck.rescore/v1":
            c = c["comparison"]
        if c.get("schema_version") != "finetunecheck.saved-comparison.v1":
            raise ValueError("Expected a saved paired comparison")
        category = c["arms"]["baseline"]["settings"]["task"]
        if category in found or category not in policy.required_categories:
            raise ValueError(f"Duplicate or unexpected category: {category}")
        bindings.add(
            tuple(
                (c["arms"][role].get("weight_content_sha256"), c["arms"][role]["settings"]["model"])
                for role in ("baseline", "candidate")
            )
        )
        found[category] = c
    if len(bindings) > 1:
        issues["incompatible"].append("Required categories describe different ordered model pairs")
    counts = {}
    total = 0
    for category in policy.required_categories:
        if category not in found:
            issues["insufficient_evidence"].append(f"{category}: missing required report")
            continue
        c = found[category]
        comp = c["compatibility"]["status"]
        if comp == "incompatible" or (comp != "compatible" and policy.require_compatible):
            issues["incompatible" if comp == "incompatible" else "insufficient_evidence"].append(
                f"{category}: conditions {comp}"
            )
            continue
        for role, arm in c["arms"].items():
            state = arm.get("category_status")
            if state not in {"MEASURED", "success"}:
                if state not in {
                    "ERROR",
                    "error",
                    "cancelled",
                    "started",
                    "NOT_RUN",
                    "INSUFFICIENT_EVIDENCE",
                }:
                    issues["insufficient_evidence"].append(
                        f"{category}: {role} has an unknown run state {state!r}"
                    )
                elif policy.failure != "allow":
                    issues[
                        "violated" if policy.failure == "violate" else "insufficient_evidence"
                    ].append(f"{category}: {role} run state {state}")
        rows = c["ledger"]
        from finetunecheck.bundle import specification_digest

        if len({specification_digest(r["unit"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate evaluation units in the evidence ledger")
        for r in rows:
            if r["status"] in {"improvement", "regression", "unchanged"}:
                left, right = r["baseline"], r["candidate"]
                if not all(v and v["status"] == "measured" for v in (left, right)):
                    raise ValueError("Claimed measurement is missing its paired scores")
                effect = (right["score"] - left["score"]) * (
                    1 if c["spec"]["direction"] == "higher" else -1
                )
                if r["effect"] != effect or r["status"] != (
                    "improvement" if effect > 0 else "regression" if effect < 0 else "unchanged"
                ):
                    raise ValueError("Claimed paired effect differs from underlying measurements")
            elif r["status"] not in {"unscored", "missing", "conflict"} or r["effect"] is not None:
                raise ValueError("Unrecognised or inconsistent ledger status")
        if any(r["status"] == "conflict" or r["planned"] is False for r in rows):
            issues["incompatible"].append(f"{category}: conflicting records")
            continue
        planned = c["coverage"]["intended"]
        if not planned or len(rows) != planned or any(r["planned"] is not True for r in rows):
            issues["insufficient_evidence"].append(f"{category}: full intended roster unavailable")
            continue
        n = sum(r["effect"] is not None for r in rows)
        reg = sum(r["effect"] is not None and r["effect"] < 0 for r in rows)
        total += reg
        counts[category] = dict(planned=planned, scored=n, regressions=reg, coverage=n / planned)
        if n / planned < policy.min_coverage:
            issues["insufficient_evidence"].append(f"{category}: coverage below minimum")
        for status, rule in (("missing", policy.missing), ("unscored", policy.failure)):
            if rule != "allow" and any(r["status"] == status for r in rows):
                issues["violated" if rule == "violate" else "insufficient_evidence"].append(
                    f"{category}: {status} records"
                )
        if policy.noninferiority_margin is not None:
            spec = ComparisonSpec.model_validate(c["spec"])
            if policy.noninferiority_margin > spec.score_range[1] - spec.score_range[0]:
                raise ValueError("Noninferiority margin exceeds score range")
            # Require simultaneous directional evidence over all required categories.
            alpha = (1 - spec.confidence) / len(policy.required_categories)
            adj = spec.model_copy(update={"confidence": 1 - alpha})
            run_errors = [
                role
                for role, a in c["arms"].items()
                if a["category_status"] not in ("MEASURED", "success")
            ]
            stats = _statistics(rows, adj, comp, True, run_errors)
            interval = stats["interval"]
            counts[category].update(interval=interval, adjusted_confidence=adj.confidence)
            if interval is None or interval[0] < -policy.noninferiority_margin:
                key = (
                    "violated"
                    if interval and interval[1] < -policy.noninferiority_margin
                    else "insufficient_evidence"
                )
                issues[key].append(f"{category}: noninferiority criterion unresolved or violated")
    if total > policy.max_regressions:
        issues["violated"].append("Observed regressions exceed the policy maximum")
    status = next(
        (k for k in ("incompatible", "violated", "insufficient_evidence") if issues[k]), "satisfied"
    )
    return dict(
        schema_version="ftcheck.policy-result/v1",
        status=status,
        exit_code=EXIT_CODES[status],
        categories=counts,
        observed_regressions=total,
        policy=policy.model_dump(mode="json"),
        issues=issues,
    )
