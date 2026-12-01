"""Independently exercise compound keys, cluster weighting, and source-preserving reports."""

import json
import math
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from finetunecheck.cli import app
from finetunecheck.saved import compare_saved
from finetunecheck.saved.report import write_report

FIXTURE = Path(__file__).parents[1] / "examples" / "saved" / "fixtures" / "native.json"


def write(path, value):
    path.write_text(json.dumps(value))
    return path


def fixture(tmp_path, values=None):
    r = json.loads(FIXTURE.read_text())
    source = r["base_scores"]["synthetic-task"]
    if values is not None:
        for side, which in [("base_scores", 0), ("ft_scores", 1)]:
            category = r[side]["synthetic-task"]
            records = []
            for i, pair in enumerate(values):
                record = {
                    **source["sample_verdicts"][0],
                    "sample_id": str(i),
                    "score": pair[which],
                    "details": {"prompt": f"Q{i}"},
                }
                records.append(record)
            category.update(
                status="MEASURED",
                mean_score=sum(p[which] for p in values) / len(values),
                error=None,
                sample_scores=[p[which] for p in values],
                expected_samples=len(values),
                num_samples=len(values),
                sample_verdicts=records,
                selected_sample_ids=[x["sample_id"] for x in records],
            )
        r["provenance"]["selected_samples"]["synthetic-task"] = [str(i) for i in range(len(values))]
    return SimpleNamespace(data=r, path=write(tmp_path / "records.json", r))


def test_native_offline_roundtrip_missing_and_raw(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Network use during saved comparison")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    f = fixture(tmp_path)
    c = compare_saved(f.path, f.path, {})
    assert c["coverage"] == dict(
        intended=5,
        baseline_observed=5,
        candidate_observed=4,
        matched=4,
        scored_pairs=3,
        missing_baseline=0,
        missing_candidate=1,
        unscored_pairs=1,
        conflicts=0,
    )
    assert c["statistics"]["mean_effect"] is None
    assert c["statistics"]["interval"] is None
    assert c["statistics"]["finite_cohort_bounds"] == pytest.approx([-0.2, 0.2])
    ledger = {row["unit"]["sample_id"]: row for row in c["ledger"]}
    assert ledger["gain"]["status"] == "improvement"
    assert ledger["loss"]["status"] == "regression"
    error = ledger["judge-error"]["candidate"]
    assert error["score"] is None and error["error"] == "synthetic judge error"
    assert error["evidence"] == f.data["ft_scores"]["synthetic-task"]["sample_verdicts"][2]
    assert ledger["truncated"]["candidate"]["truncated"] is True
    assert ledger["missing"]["candidate"] is None
    f.data["ft_scores"]["synthetic-task"]["sample_verdicts"].reverse()
    reordered = compare_saved(
        f.path,
        write(tmp_path / "reordered.json", f.data),
        {"direction": "lower", "available_pairs": True},
    )
    assert [(x["unit"], x["delta"]) for x in c["ledger"]] == [
        (x["unit"], x["delta"]) for x in reordered["ledger"]
    ]
    assert reordered["statistics"]["mean_effect"] == 0
    assert next(x for x in reordered["ledger"] if x["unit"]["sample_id"] == "loss")["effect"] == 1


def test_bounded_interval_and_protocol(tmp_path):
    f = fixture(tmp_path, [(0.0, 1.0)] * 8)
    assert compare_saved(f.path, f.path, {"assume_independent": True})["statistics"][
        "interval"
    ] == pytest.approx([1 - math.sqrt(math.log(40) / 4), 1])
    a = {"protocol": {"tokenizer": "v1", "template": "plain"}}
    b = {"protocol": {"tokenizer": "v1", "template": "chat"}}
    spec = {"assume_independent": True, "arms": {"baseline": a, "candidate": b}}
    assert compare_saved(f.path, f.path, spec)["compatibility"]["status"] == "compatible"
    result = compare_saved(f.path, f.path, {**spec, "purpose": "weights"})
    assert result["compatibility"]["conflicts"] == ["template"]
    assert result["statistics"]["interval"] is None
    assert (
        compare_saved(f.path, f.path, {"purpose": "weights"})["compatibility"]["status"]
        == "unknown"
    )


def test_cluster_means_and_replicates(tmp_path):
    f = fixture(tmp_path, [(0.0, 1.0), (1.0, 0.0), (1.0, 0.0)])
    for side in ("base_scores", "ft_scores"):
        records = f.data[side]["synthetic-task"]["sample_verdicts"]
        for i, r in enumerate(records):
            r["details"]["cluster_id"] = "g" if i else "h"
        extra = {**records[0], "details": {**records[0]["details"], "epoch": 2}}
        records.append(extra)
    path = write(f.path, f.data)
    roster = [{"sample_id": str(i), "cluster_id": "g" if i else "h"} for i in range(3)]
    roster.append({**roster[0], "epoch": 2})
    opts = {"assume_independent": True, "roster": roster}
    c = compare_saved(path, path, {**opts, "independent_unit": "cluster"})
    assert c["statistics"]["mean_effect"] == 0 and c["statistics"]["scored_units"] == 2
    assert c["coverage"]["scored_pairs"] == 4
    assert compare_saved(path, path, opts)["statistics"]["interval"] is None
    records[0]["details"]["epoch"] = 2
    with pytest.raises(ValueError, match="duplicate observation"):
        compare_saved(path, write(tmp_path / "duplicates.json", f.data), opts)


def test_different_tasks_or_versions_and_conflicting_prompts(tmp_path):
    f = fixture(tmp_path, [(0.0, 1.0), (0.0, 1.0)])
    ft = f.data["ft_scores"]["synthetic-task"]
    ft["sample_verdicts"][0]["details"]["prompt"] = "different prompt"
    result = compare_saved(f.path, write(tmp_path / "v.json", f.data), {})
    assert result["coverage"]["conflicts"] == 1 and result["ledger"][0]["effect"] is None
    ft["provenance"]["probe_version"] = "2"
    assert compare_saved(f.path, write(tmp_path / "v.json", f.data), {})["coverage"]["matched"] == 0
    f.data["ft_scores"] = {"different-task": ft}
    ft["category"] = "different-task"
    assert compare_saved(f.path, write(tmp_path / "v.json", f.data), {})["coverage"]["matched"] == 0


def test_unknown_roster_scorer_and_aggregate_only(tmp_path):
    f = fixture(tmp_path, [(0.0, 1.0), (0.0, 1.0)])
    del f.data["provenance"]["selected_samples"]
    f.data["ft_scores"]["synthetic-task"]["sample_verdicts"][0]["judge_type"] = ""
    path = write(f.path, f.data)
    c = compare_saved(path, path, {"assume_independent": True, "scorer": "fixture-scorer"})
    assert c["coverage"]["intended"] is None and c["statistics"]["interval"] is None
    assert c["coverage"]["unscored_pairs"] == 1
    f.data["ft_scores"]["synthetic-task"]["sample_verdicts"] = []
    with pytest.raises(ValueError, match="Aggregate-only"):
        compare_saved(path, write(tmp_path / "agg.json", f.data), {})


def test_readable_output_is_escaped_and_inputs_are_read_only(tmp_path):
    f = fixture(tmp_path)
    f.data["base_scores"]["synthetic-task"]["sample_verdicts"][0]["model_output"] = (
        "<script>alert(1)</script>"
    )
    path = write(f.path, f.data)
    original = path.read_bytes()
    js, html = tmp_path / "ledger.json", tmp_path / "report.html"
    args = [
        "compare-saved",
        str(path),
        str(path),
        "--spec",
        str(write(tmp_path / "spec.json", {})),
        "--json-out",
        str(js),
        "--html-out",
        str(html),
    ]
    assert CliRunner().invoke(app, args).exit_code == 0
    assert "<script>alert" not in html.read_text() and "&lt;script&gt;alert" in html.read_text()
    assert json.loads(js.read_text())["coverage"]["scored_pairs"] == 3
    with pytest.raises(ValueError, match="distinct"):
        write_report(json.loads(js.read_text()), path, html)
    assert path.read_bytes() == original
