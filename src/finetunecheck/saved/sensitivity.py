"""Sharp finite-roster effect bounds under explicit restrictions on unobserved scores."""

from collections import Counter
from statistics import mean

from finetunecheck.saved.schema import ComparisonSpec


def missing_sensitivity(
    rows: list[dict], spec: ComparisonSpec, roster_known: bool, compatible: bool
) -> dict:
    scenarios = [("unrestricted", spec.score_range, spec.score_range)]
    scenarios.extend((x.name, x.baseline, x.candidate) for x in spec.missing_scenarios)
    states = {
        (False, False): "both_measured",
        (True, False): "baseline_missing",
        (False, True): "candidate_missing",
        (True, True): "both_missing",
    }
    patterns: Counter[str] = Counter(dict.fromkeys(states.values(), 0))
    units: dict[str | int | None, list[tuple[float | None, float | None]]] = {}
    for row in rows:
        a, b = (row[side] for side in ("baseline", "candidate"))
        a = a["score"] if a and a["status"] == "measured" else None
        b = b["score"] if b and b["status"] == "measured" else None
        patterns[states[a is None, b is None]] += 1
        units.setdefault(row["cluster_id"], []).append((a, b))
    reasons = []
    if not rows or not roster_known:
        reasons.append("The complete intended roster is unavailable.")
    if not compatible or any(row["status"] == "conflict" for row in rows):
        reasons.append("Protocol, roster or record conflicts prevent a common effect analysis.")
    if None in units:
        reasons.append("Some independent-unit identities are missing.")
    results = []
    for name, baseline, candidate in scenarios:
        bounds = None
        conclusion = "unavailable"
        if not reasons:
            lower, upper = [], []
            for pairs in units.values():
                lows, highs = [], []
                for a, b in pairs:
                    al, ah = baseline if a is None else (a, a)
                    bl, bh = candidate if b is None else (b, b)
                    lows.append(bl - ah)
                    highs.append(bh - al)
                # Average within each declared unit first.
                lower.append(mean(lows))
                upper.append(mean(highs))
            lo, hi = mean(lower), mean(upper)
            if spec.direction == "lower":
                lo, hi = -hi, -lo
            bounds = [lo, hi]
            if lo > spec.margin:
                conclusion = "improvement_for_all_completions"
            elif hi < -spec.margin:
                conclusion = "regression_for_all_completions"
            elif lo >= -spec.margin and hi <= spec.margin:
                conclusion = "within_margin_for_all_completions"
            else:
                conclusion = "depends_on_missing_outcomes"
        results.append(
            dict(
                name=name,
                baseline_range=list(baseline),
                candidate_range=list(candidate),
                effect_bounds=bounds,
                finite_roster_conclusion=conclusion,
            )
        )
    return {"missingness_counts": dict(patterns), "scenarios": results, "limitations": reasons}
