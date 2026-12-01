"""Full-roster alignment, eligibility and conditional cluster estimates."""

import json
import math
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from finetunecheck.monitor import calibrate
from finetunecheck.reliability import (
    ReferenceRow,
    _comparison,
    app,
    assess_judge,
    compare_decisions,
    compare_monitors,
)

FIXTURES = Path(__file__).resolve().parents[1] / "examples"
HERE = FIXTURES / "reliability"


def read(name):
    return json.loads((HERE / f"{name}.json").read_text())


def save(path, payload):
    path.write_text(json.dumps(payload))
    return path


def test_offline_judge_abstentions_and_subgroup_absence():
    result = assess_judge(HERE / "judge.json", HERE / "reference.json")
    counts = result["overall"]["counts"]
    assert counts == dict(tp=1, fp=1, tn=2, fn=1, abstain_positive=1, abstain_negative=1)
    rates = result["overall"]["rates"]
    assert rates["coverage"]["micro_estimate"] == 5 / 7
    assert rates["accuracy"]["micro_estimate"] == 3 / 5
    assert [r["sample_id"] for r in result["disagreements"]] == [
        f"heldout-{i}" for i in (2, 3, 5, 6)
    ]
    missing = next(s for s in result["subgroups"] if s["value"] is None)
    assert missing["n_samples"] == 1
    assert missing["rates"]["precision"]["micro_estimate"] is None


def test_pair_uses_reference_for_alignment_and_handles_unequal_clusters(tmp_path):
    ref = read("reference")
    ref["sampling_design"] = "independent_clusters"
    ref["cluster_definition"] = "clusters A and B"
    for i, row in enumerate(ref["records"]):
        row["cluster_id"] = "A" if i in (0, 4, 5) else "B"
    a = read("left")
    a["records"].reverse()
    result = compare_decisions(
        save(tmp_path / "a", a), HERE / "right.json", save(tmp_path / "r", ref)
    )
    delta = result["overall"]["right_minus_left"]
    assert delta["fpr"]["micro_estimate"] == -1 / 4
    # A's lone negative changes 0->1; B's three negatives change by -1,0,-1.
    assert delta["fpr"]["uncertainty"]["estimate"] == pytest.approx((1 - 2 / 3) / 2)
    assert delta["fpr"]["uncertainty"]["n"] == 2
    assert delta["precision"]["micro_estimate"] == pytest.approx(1 / 3 - 2 / 5)
    assert len(result["disagreements"]) == 4
    assert all(s["left"]["rates"]["fpr"]["uncertainty"] is None for s in result["subgroups"])
    ref["sampling_design"] = "independent_units"
    with pytest.raises(ValueError, match="distinct cluster"):
        compare_decisions(HERE / "left.json", HERE / "right.json", save(tmp_path / "r", ref))


@given(
    st.lists(
        st.tuples(st.integers(0, 1), st.integers(0, 1), st.integers(0, 1)), min_size=1, max_size=60
    )
)
def test_paired_rates_against_direct_sums(samples):
    rows = [
        ReferenceRow(sample_id=str(i), cluster_id=str(i), label=y)
        for i, (y, _, _) in enumerate(samples)
    ]
    left = {str(i): a for i, (_, a, _) in enumerate(samples)}
    right = {str(i): b for i, (_, _, b) in enumerate(samples)}
    result = _comparison(rows, left, right, "independent_units")
    for label, key in ((0, "fpr"), (1, "tpr")):
        changes = [b - a for y, a, b in samples if y == label]
        d = result["right_minus_left"][key]
        if changes:
            expected = sum(changes) / len(changes)
            assert d["micro_estimate"] == expected
            radius = math.sqrt(2 * math.log(40) / len(changes))
            assert d["uncertainty"]["interval_95"] == pytest.approx(
                [max(-1, expected - radius), min(1, expected + radius)]
            )
        else:
            assert d["micro_estimate"] is None
    for side, index in (("left", 1), ("right", 2)):
        predictions = [s[0] for s in samples if s[index]]
        assert result[side]["rates"]["precision"]["micro_estimate"] == (
            sum(predictions) / len(predictions) if predictions else None
        )


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda d: d["records"].pop(), "roster"),
        (lambda d: d["records"].append(d["records"][0]), "duplicate"),
        (lambda d: d.update(positive_label="opposite"), "positive_label"),
        (lambda d: d.update(split_id="other"), "split_id"),
        (lambda d: d["records"][0].update(decision=None), "complete"),
        (lambda d: d["records"][0].update(decision=True), "integer"),
    ],
)
def test_incompatible_or_incomplete_input_fails(tmp_path, change, match):
    data = read("right")
    change(data)
    with pytest.raises(ValueError, match=match):
        compare_decisions(HERE / "left.json", save(tmp_path / "b", data), HERE / "reference.json")


def test_frozen_comparison_validates_both_rules_and_external_reference(tmp_path):
    fixtures = FIXTURES / "frozen_monitor"
    cal = fixtures / "calibration.json"
    held = fixtures / "heldout.json"
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(calibrate(cal, target_fpr=0.25).model_dump_json())
    b.write_text(calibrate(cal, target_fpr=0).model_dump_json())
    result = compare_monitors(a, held, b, held, HERE / "reference.json")
    assert result["left_source"]["rule"]["threshold"] == 0
    assert result["right_source"]["rule"]["threshold"] == 1
    assert result["overall"]["right_minus_left"]["tpr"]["micro_estimate"] == -1 / 3
    ref = read("reference")
    ref["records"][1]["label"] = 1
    with pytest.raises(ValueError, match="label or cluster"):
        compare_monitors(a, held, b, held, save(tmp_path / "ref", ref))
    altered = json.loads(held.read_text())
    altered["condition"] = {}
    with pytest.raises(ValueError, match="condition"):
        compare_monitors(a, held, b, save(tmp_path / "altered", altered), HERE / "reference.json")


def test_cli_rejects_hardlink_to_input(tmp_path):
    ref = save(tmp_path / "ref", read("reference"))
    out = tmp_path / "out"
    out.hardlink_to(ref)
    result = CliRunner().invoke(app, ["judge", str(HERE / "judge.json"), str(ref), "-o", str(out)])
    assert result.exit_code != 0
    assert json.loads(ref.read_bytes()) == read("reference")
