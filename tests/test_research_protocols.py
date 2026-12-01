import hashlib
import json
import runpy
from pathlib import Path

import pytest

from finetunecheck.research.intervention import intervention
from finetunecheck.research.transfer import transfer


@pytest.fixture
def packet(tmp_path):
    d = tmp_path / "records"
    runpy.run_path(str(Path(__file__).parents[1] / "examples/research/synthetic.py"))["create"](d)
    return d


def change(path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_source_threshold_negative_controls_and_missing_outcomes(packet):
    p = packet / "transfer.json"
    result = transfer(p)
    initial, later = result["conditions"]
    contrast = result["frozen_from_initial"][0]
    assert contrast["both_decided"] == 3 and contrast["paired_accuracy_change"] == 0
    assert contrast["observed_rate_differences"]["tpr"] == 0.5
    assert initial["regimes"]["frozen"]["metrics"]["counts"]["fp"] == 1
    assert later["regimes"]["frozen"]["metrics"]["counts"] == dict(
        tp=1, tn=1, fp=1, fn=0, abstain_positive=1, abstain_negative=0
    )
    assert later["regimes"]["frozen"]["threshold"] == 2
    assert later["regimes"]["recalibrated"]["threshold"] == 3
    assert later["regimes"]["retrained"]["threshold"] == 1
    assert later["records"][-1]["scores"]["frozen"] is None
    change(packet / "later-heldout.json", lambda d: d["records"].reverse())
    assert [r["decisions"] for r in transfer(p)["conditions"][1]["records"]] == [
        r["decisions"] for r in later["records"]
    ]
    # Swap the absent case on the alternative side: missingness cannot be a binary disagreement.
    alt = packet / "later-alt-heldout.json"
    change(
        alt,
        lambda d: d["records"][0].update(
            sample_id="heldout-3", cluster_id="heldout-group-3", label=1
        ),
    )
    paired = transfer(p)["conditions"][1]["relative_to_frozen"]["retrained"]
    assert paired["joint_coverage"] == dict(
        intended=4, both_decided=2, only_frozen=1, only_alternative=1, both_missing=0
    )
    assert paired["disagreement_rate"]["eligible_rows"] == 2
    change(packet / "training.json", lambda d: d["records"][0].update(cluster_id="heldout-group-0"))
    with pytest.raises(ValueError, match="Training overlaps"):
        transfer(p)


def test_cross_condition_leakage_and_invalid_label_contract(packet):
    p = packet / "transfer.json"
    change(
        packet / "initial-calibration.json",
        lambda d: d["records"][0].update(cluster_id="future-holdout-cluster"),
    )
    for f in ("later-ref", "later-heldout", "later-alt-heldout"):
        change(
            packet / (f + ".json"),
            lambda d: d["records"][0].update(cluster_id="future-holdout-cluster"),
        )
    with pytest.raises(ValueError, match="Cross-condition"):
        transfer(p)
    change(packet / "later-ref.json", lambda d: d.update(positive_label="different endpoint"))
    with pytest.raises(ValueError, match="reference"):
        transfer(p)


def test_operator_bindings_and_evaluation_conditions(packet):
    p = packet / "intervention.json"
    r = intervention(p)
    assert r["availability"] == "available"
    assert r["statistics"]["finite_cohort_bounds"] == [-0.5, -0.5]
    assert r["statistics"]["mean_effect"] == -0.5 and r["statistics"]["interval"] is None
    src = packet / "ledger.json"
    sha = change(
        src, lambda d: d["arms"]["candidate"]["settings"]["generation"].update(temperature=0.4)
    )
    with pytest.raises(ValueError, match="bytes"):
        intervention(p)
    change(p, lambda d: d.update(ledger_sha256=sha))
    assert intervention(p)["statistics"] is None
    change(p, lambda d: d["design"]["control"].update(operator_sha256="0" * 64))
    with pytest.raises(ValueError, match="operator digest"):
        intervention(p)


def test_cli_reports_commit_together_and_preserve_competing_outputs(packet, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from finetunecheck.cli import app
    from finetunecheck.research import cli

    output = tmp_path / "result.json"
    blocked = tmp_path / "existing-file"
    blocked.write_text("existing")
    report = tmp_path / "report.html"

    def run(target):
        return CliRunner().invoke(
            app,
            [
                "research",
                "transfer",
                str(packet / "transfer.json"),
                "-o",
                str(output),
                "--report",
                str(target),
            ],
        )

    assert run(blocked / "report.html").exit_code != 0
    assert not output.exists()
    link = cli.os.link

    def competing_link(source, target):
        if target == report:
            report.write_text("other complete report")
        return link(source, target)

    monkeypatch.setattr(cli.os, "link", competing_link)
    assert run(report).exit_code != 0
    assert not output.exists()
    assert report.read_text() == "other complete report"
