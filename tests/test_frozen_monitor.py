"""Analytic and adversarial cases for frozen empirical monitor operating points."""

import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from finetunecheck.monitor import app, calibrate, evaluate, write_report

FIXTURES = Path(__file__).resolve().parents[1] / "examples" / "frozen_monitor"


def scores(role):
    return json.loads((FIXTURES / f"{role}.json").read_text())


def save(path, value):
    path.write_text(json.dumps(value))
    return path


def freeze(tmp_path, data=None, target=0.25):
    fitted = calibrate(
        save(tmp_path / "cal.json", data or scores("calibration")), target_fpr=target
    )
    artifact = tmp_path / "rule.json"
    artifact.write_text(fitted.model_dump_json())
    return fitted, artifact


def test_freeze_and_measure_shift_with_denominators(tmp_path):
    fitted, artifact = freeze(tmp_path)
    before = artifact.read_bytes()
    validation = scores("heldout")
    validation["sampling_design"] = "independent_units"
    result = evaluate(artifact, save(tmp_path / "held.json", validation))
    assert fitted.threshold == 0
    assert fitted.counts.model_dump() == dict(tp=3, fp=1, tn=3, fn=1)
    assert result.counts.model_dump() == dict(tp=2, fp=3, tn=1, fn=1)
    assert result.fpr.estimate == 3 / 4
    assert result.tpr.estimate == 2 / 3
    assert result.precision.estimate == 2 / 5
    assert result.tpr.interval_95 == pytest.approx((max(0, 2 / 3 - math.sqrt(math.log(40) / 6)), 1))
    report = tmp_path / "held.html"
    write_report(result, report)
    visible_summary, provenance = report.read_text().split("<details>", 1)
    assert "1/4 (25.00%)" in visible_summary and "3/4 (75.00%)" in visible_summary
    assert result.heldout_split_id in provenance
    assert artifact.read_bytes() == before


@settings(max_examples=45, deadline=None)
@given(
    negatives=st.lists(st.integers(-3, 3), min_size=1, max_size=15),
    target=st.sampled_from([0, 0.25, 0.5, 0.75, 1.0]),
    direction=st.sampled_from(["lower", "higher"]),
)
def test_rank_rule_matches_exhaustive_threshold_search(negatives, target, direction):
    from tempfile import TemporaryDirectory

    cal = scores("calibration")
    cal["contract"]["direction"] = direction
    cal["records"] = [
        {"label": 0, "score": s, "sample_id": str(i), "cluster_id": str(i)}
        for i, s in enumerate(negatives)
    ]
    with TemporaryDirectory() as tmp:
        fit, _ = freeze(Path(tmp), cal, target)

    # Independent oracle: all distinct partitions of the real line induced by observed scores.
    def decisions(threshold):
        return sum(s > threshold if direction == "higher" else s < threshold for s in negatives)

    admissible = [
        decisions(t)
        for t in [min(negatives) - 1, *negatives, max(negatives) + 1]
        if decisions(t) / len(negatives) <= target
    ]
    assert fit.counts.fp == max(admissible)
    if fit.threshold is not None:
        # Check order optimality too: among observed boundaries satisfying the constraint,
        # this is the least restrictive cutoff.
        allowed = [x for x in negatives if decisions(x) / len(negatives) <= target]
        assert fit.threshold == (min(allowed) if direction == "higher" else max(allowed))
    else:
        assert target == 1 and fit.decision == "flag_all"


def test_disjointness_contract_and_artifact_integrity(tmp_path):
    fit, artifact = freeze(tmp_path)
    for key in ["sample_id", "cluster_id"]:
        data = scores("heldout")
        data["records"][0][key] = scores("calibration")["records"][0][key]
        with pytest.raises(ValueError, match="overlap"):
            evaluate(artifact, save(tmp_path / "held.json", data))
    data = scores("heldout")
    data["split_id"] = fit.spec.split_id
    with pytest.raises(ValueError, match="distinct"):
        evaluate(artifact, save(tmp_path / "held.json", data))
    for key, value in [
        ("monitor_version", "changed"),
        ("score_transform", "now sigmoid"),
        ("positive_label", "new definition"),
        ("direction", "lower"),
        ("id_namespace", "changed"),
        ("cluster_definition", "another grouping"),
    ]:
        data = scores("heldout")
        data["contract"][key] = value
        with pytest.raises(ValueError, match=key):
            evaluate(artifact, save(tmp_path / "held.json", data))
    broken = fit.model_dump(mode="json")
    broken["threshold"] = 9.9
    save(artifact, broken)
    with pytest.raises(ValueError, match="digest mismatch"):
        evaluate(artifact, FIXTURES / "heldout.json")


def test_sparse_classes_empty_predictions_and_dependence(tmp_path):
    fit, artifact = freeze(tmp_path)
    data = scores("heldout")
    data["sampling_design"] = "independent_units"
    data["records"] = [r for r in data["records"] if r["label"] == 0]
    for r in data["records"]:
        r["score"] = fit.threshold
    result = evaluate(artifact, save(tmp_path / "held.json", data))
    assert result.tpr.denominator == result.precision.denominator == 0
    assert result.tpr.estimate is result.precision.interval_95 is None
    report = tmp_path / "held.html"
    write_report(result, report)
    html = report.read_text()
    for name in ("True positive rate", "Precision"):
        assert f"<th>{name}</th><td>0 / 0</td><td>undefined</td><td>unavailable</td>" in html
    assert result.fpr.interval_95[0] == 0 < result.fpr.interval_95[1]
    data["records"][1]["cluster_id"] = data["records"][0]["cluster_id"]
    result = evaluate(artifact, save(tmp_path / "held.json", data))
    assert result.uncertainty_method == "descriptive_only"
    assert result.fpr.interval_95 is None and result.n_clusters == result.n_samples - 1
    data = scores("calibration")
    data["records"] = [r for r in data["records"] if r["label"] == 1]
    with pytest.raises(ValueError, match="negative"):
        calibrate(save(tmp_path / "cal.json", data), target_fpr=0)


def test_rejects_wrong_inputs_instead_of_coercing(tmp_path):
    with pytest.raises(ValueError, match="calibration split"):
        calibrate(FIXTURES / "heldout.json", target_fpr=0.25)
    for field, value in [
        ("score", True),
        ("score", "0.5"),
        ("score", float("nan")),
        ("score", 2**53 + 1),
        ("score", 2**1024 - 1),
        ("label", True),
        ("label", 2),
        ("label", None),
    ]:
        data = scores("calibration")
        data["records"][0][field] = value
        with pytest.raises(ValueError):
            freeze(tmp_path, data)
    data = scores("calibration")
    ambiguous = tmp_path / "ambiguous.json"
    ambiguous.write_text(json.dumps(data).replace('"label": 0', '"label": 0, "label": 1', 1))
    with pytest.raises(ValueError, match="duplicate JSON"):
        calibrate(ambiguous, target_fpr=0.2)
    data["records"].append(data["records"][0])
    with pytest.raises(ValueError, match="duplicate"):
        freeze(tmp_path, data)


def test_cli_round_trip_escapes_html_and_protects_sources(tmp_path):
    runner = CliRunner()
    data = scores("calibration")
    data["label_provenance"] = "<img src=x onerror=alert(1)>"
    data_path = save(tmp_path / "cal.json", data)
    original = data_path.read_bytes()
    artifact = tmp_path / "threshold.json"
    report = tmp_path / "cal.html"
    for args in [
        [
            "calibrate",
            str(data_path),
            "--target-fpr",
            "0.25",
            "--output",
            str(artifact),
            "--report",
            str(report),
        ],
    ]:
        assert runner.invoke(app, args).exit_code == 0
    html = report.read_text()
    assert "&lt;img" in html and "<img" not in html
    assert (
        runner.invoke(
            app,
            [
                "evaluate",
                str(artifact),
                str(FIXTURES / "heldout.json"),
                "--output",
                str(tmp_path / "result.json"),
            ],
        ).exit_code
        == 0
    )
    alias = tmp_path / "symlink"
    alias.symlink_to(data_path)
    assert (
        runner.invoke(
            app, ["calibrate", str(data_path), "--target-fpr", "0.3", "--output", str(alias)]
        ).exit_code
        != 0
    )
    assert data_path.read_bytes() == original
