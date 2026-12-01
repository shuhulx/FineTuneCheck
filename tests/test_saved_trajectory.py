"""Independent finite-population checks and sequential controls for saved comparisons."""

import itertools
import json
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest
from typer.testing import CliRunner

from finetunecheck.cli import app
from finetunecheck.saved import compare_saved, compare_trajectory
from finetunecheck.saved.schema import ComparisonSpec
from finetunecheck.saved.sensitivity import missing_sensitivity

FIXTURES = Path(__file__).parents[1] / "examples" / "saved" / "fixtures"


def test_sensitivity_matches_exhaustive_assignments_with_unequal_clusters():
    # One cluster has three rows, the other has one. All four missingness
    # patterns are present; brute-force endpoints give an independent oracle.
    data = [("A", None, 1), ("A", 1, None), ("A", None, None), ("B", 0, 1)]

    def record(x):
        return {"score": x, "status": "measured"} if x is not None else None

    rows = [
        dict(
            cluster_id=g,
            baseline=record(a),
            candidate=record(b),
            status="missing" if a is None or b is None else "improvement",
        )
        for g, a, b in data
    ]
    for direction in ("higher", "lower"):
        spec = ComparisonSpec(
            direction=direction,
            independent_unit="cluster",
            missing_scenarios=[
                {"name": "restricted", "baseline": [0, 0.25], "candidate": [0.75, 1]}
            ],
        )
        result = missing_sensitivity(rows, spec, True, True)
        assert set(result["missingness_counts"].values()) == {1}
        for scenario in result["scenarios"]:
            possible = []
            for assignment in itertools.product(
                scenario["baseline_range"],
                scenario["candidate_range"],
                scenario["baseline_range"],
                scenario["candidate_range"],
            ):
                fills = iter(assignment)
                diffs = defaultdict(list)
                for group, a, b in data:
                    left = Fraction(next(fills) if a is None else a)
                    right = Fraction(next(fills) if b is None else b)
                    diffs[group].append((right - left) * (1 if direction == "higher" else -1))
                possible.append(sum(sum(v) / len(v) for v in diffs.values()) / len(diffs))
            assert scenario["effect_bounds"] == pytest.approx(
                [float(min(possible)), float(max(possible))]
            )
        assert result["scenarios"][1]["finite_roster_conclusion"] == (
            "improvement_for_all_completions"
            if direction == "higher"
            else "regression_for_all_completions"
        )
    assert missing_sensitivity(rows, spec, False, True)["scenarios"][0]["effect_bounds"] is None
    assert missing_sensitivity(rows, spec, True, False)["scenarios"][0]["effect_bounds"] is None
    with pytest.raises(ValueError, match="within score_range"):
        ComparisonSpec.model_validate(
            {"missing_scenarios": [{"name": "bad", "baseline": [0, 2], "candidate": [0, 1]}]}
        )


def test_trajectory_checks_same_protocol_roster_and_prompts(tmp_path):
    manifest = json.loads((FIXTURES / "trajectory.json").read_text())
    r = compare_trajectory(manifest, FIXTURES)
    a, b, c = r["contrasts"]
    assert [x["relations"] for x in (a, b, c)] == [
        ["adjacent", "from_initial"],
        ["adjacent"],
        ["from_initial"],
    ]
    assert a["status"] == b["status"] == "incomplete"
    assert a["finite_roster_sensitivity"]["scenarios"][0]["effect_bounds"] == pytest.approx(
        [-0.2, 0.2]
    )
    assert c["mean_effect"] == 0
    assert all(x["baseline"]["source_ref"] for x in c["records"])
    for checkpoint in manifest["checkpoints"]:
        checkpoint["path"] = str(FIXTURES / "native.json")
    middle = manifest["checkpoints"][1]
    middle["arm"]["protocol"]["template"] = "changed"
    rr = compare_trajectory(manifest)
    assert [x["status"] for x in rr["contrasts"]] == [
        "conditions_unverified",
        "conditions_unverified",
        "measured",
    ]
    assert rr["contrasts"][0]["finite_roster_sensitivity"] is None
    middle["arm"]["protocol"]["template"] = "plain"
    artifact = json.loads((FIXTURES / "native.json").read_text())
    artifact["ft_scores"]["synthetic-task"]["sample_verdicts"][0]["details"]["prompt"] = "changed"
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(artifact))
    middle["path"] = str(path)
    assert compare_trajectory(manifest)["contrasts"][0]["coverage"]["conflicts"] == 1
    # A fixed sample ID with a dropped reference cannot establish equal scoring conditions.
    original = json.loads((FIXTURES / "native.json").read_text())
    original["ft_scores"]["synthetic-task"]["sample_verdicts"][0]["details"]["reference"] = "A"
    path.write_text(json.dumps(original))
    assert "Targets or choices" in compare_trajectory(manifest)["contrasts"][0]["reasons"][0]
    middle["id"] = manifest["checkpoints"][0]["id"]
    with pytest.raises(ValueError, match="unique"):
        compare_trajectory(manifest)


def test_cli_and_missing_assumptions(tmp_path):
    path = FIXTURES / "trajectory.json"
    runner = CliRunner()
    args = [
        "trajectory",
        str(path),
        "--json-out",
        str(tmp_path / "evidence.json"),
        "--html-out",
        str(tmp_path / "report.html"),
    ]
    assert runner.invoke(app, args).exit_code == 0
    assert "Checkpoint evaluation trajectory" in (tmp_path / "report.html").read_text()
    result = json.loads((tmp_path / "evidence.json").read_text())
    assert [x["id"] for x in result["checkpoints"]] == [
        "baseline",
        "candidate",
        "baseline-copy-control",
    ]
    manifest = json.loads(path.read_text())
    for key in ("roster", "scorer"):
        invalid = deepcopy(manifest)
        del invalid["comparison"][key]
        with pytest.raises(ValueError, match="roster"):
            compare_trajectory(invalid, FIXTURES)
    comparison = compare_saved(
        FIXTURES / "native.json",
        FIXTURES / "native.json",
        json.loads((FIXTURES / "sensitivity.json").read_text()),
    )
    assert comparison["statistics"]["missing_sensitivity"]["scenarios"][1][
        "effect_bounds"
    ] == pytest.approx([-0.2, -0.1])
