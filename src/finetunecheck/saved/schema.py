"""Contracts for a local, single-task, single-metric paired analysis."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, StrictInt, StrictStr, model_validator

from finetunecheck.models import StrictModel


class Observation(StrictModel):
    sample_id: StrictStr | StrictInt
    epoch: int = Field(default=1, ge=1, strict=True)
    condition: str = ""
    cluster_id: StrictStr | StrictInt | None = None


class Protocol(StrictModel):
    """Caller-supplied evidence for settings absent from the log."""

    dataset: str | None = None
    dataset_version: str | None = None
    tokenizer: str | None = None
    template: str | None = None
    generation: dict[str, Any] | None = None
    judge: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None


class Arm(StrictModel):
    format: Literal["native", "inspect"] = "native"
    source_arm: Literal["base", "ft"] | None = None
    weight_content_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    protocol: Protocol = Field(default_factory=Protocol)


class Arms(StrictModel):
    baseline: Arm = Field(default_factory=Arm)
    candidate: Arm = Field(default_factory=Arm)


class MissingScenario(StrictModel):
    """Conditional score ranges for the unobserved outcomes in each arm."""

    name: str = Field(min_length=1)
    baseline: tuple[float, float]
    candidate: tuple[float, float]


class ComparisonSpec(StrictModel):
    purpose: Literal["weights", "system"] = "system"
    task: str | None = None
    scorer: str | None = None
    direction: Literal["higher", "lower"] = "higher"
    score_range: tuple[float, float] = (0.0, 1.0)
    confidence: float = Field(default=0.95, gt=0, lt=1)
    margin: float = Field(default=0.0, ge=0)
    assume_independent: bool = False
    available_pairs: bool = False
    independent_unit: Literal["sample", "cluster"] = "sample"
    missing_scenarios: list[MissingScenario] = Field(default_factory=list, max_length=32)
    roster: list[Observation] | None = None
    arms: Arms = Field(default_factory=Arms)

    @model_validator(mode="after")
    def validate_scale(self):
        width = self.score_range[1] - self.score_range[0]
        if not math.isfinite(width * 2) or width <= 0 or self.margin > width:
            raise ValueError("Use finite increasing score bounds and a margin within their span.")
        if (
            any(arm.format == "inspect" for arm in (self.arms.baseline, self.arms.candidate))
            and "score_range" not in self.model_fields_set
        ):
            raise ValueError("Declare score_range explicitly for the selected Inspect scorer.")
        names = [scenario.name for scenario in self.missing_scenarios]
        if len(names) != len(set(names)) or "unrestricted" in names:
            raise ValueError("Use unique scenario names; unrestricted is reserved.")
        for scenario in self.missing_scenarios:
            for low, high in (scenario.baseline, scenario.candidate):
                if not self.score_range[0] <= low <= high <= self.score_range[1]:
                    raise ValueError("Missing-outcome ranges must be ordered within score_range.")
        if self.roster == []:
            raise ValueError("An explicit roster must have at least one observation.")
        return self
