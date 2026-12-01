import hashlib
import json

import pytest
from typer.testing import CliRunner

from finetunecheck.study import app, link_study, record_study, render_link, specification_digest


def dump(path, doc):
    path.write_text(json.dumps(doc, allow_nan=False))


@pytest.fixture
def reports(tmp_path):
    digests = {
        role: hashlib.sha256(role.encode()).hexdigest() for role in ("baseline", "candidate")
    }
    diff = {
        "schema_version": "mergelens.precise.v1",
        "producer_version": "test",
        "status": "complete",
        **{role: {"role": role, "weight_content_sha256": value} for role, value in digests.items()},
        "tensors": [
            {"name": "<weight>", "status": "ok", "changed_count": 1, "normalized_l2": 1e-19}
        ],
        "coverage": {"union_tensors": 1},
    }
    ledger = {
        "schema_version": "finetunecheck.saved-comparison.v1",
        "producer_version": "test",
        "spec": {
            "purpose": "system",
            "arms": {role: {"weight_content_sha256": value} for role, value in digests.items()},
        },
        "arms": {
            role: {
                "role": role,
                "weight_content_sha256": value,
                "source_sha256": "1" * 64,
                "source_path": "old/observations.json",
                "source_arm": "ft",
                "format": "native",
                "settings": {"model": "/temporary/model", "generation": {"max_tokens": 12}},
            }
            for role, value in digests.items()
        },
        "ledger": [
            {
                "unit": {"sample_id": "<s>"},
                "status": "regression",
                "delta": -1,
                "effect": -1,
                "baseline": {"source_ref": "/before"},
                "candidate": {"source_ref": "/after"},
            }
        ],
        "compatibility": {"status": "unknown"},
        "statistics": {"status": "insufficient_evidence"},
    }
    paths = [tmp_path / name for name in ("diff.json", "ledger.json", "manifest.json")]
    dump(paths[0], diff)
    dump(paths[1], ledger)
    return (*paths, diff, ledger)


def test_roles_and_sources_survive_rendering(reports):
    d, b, m, *_ = reports
    frozen = record_study(d, b, m)
    report = link_study(m)
    assert report["binding_status"] == "matched"
    assert report["behavioural_statistics_status"] == "insufficient_evidence"
    assert report["observations"]["records"][0]["candidate_source_ref"] == "/after"
    assert report["execution_id"] != frozen["execution_id"]
    page = render_link(report, m, m.parent / "nested" / "linked.html")
    assert 'href="../ledger.json"' in page and "&lt;s&gt;" in page and "&lt;weight&gt;" in page
    assert "<weight>" not in page


def test_protocol_digest_ignores_locations_and_outputs_but_binds_settings(reports):
    d, b, m, _, ledger = reports
    original = record_study(d, b, m)
    ledger["arms"]["baseline"]["settings"]["model"] = "/relocated/weights"
    ledger["ledger"][0]["delta"] = 0
    dump(b, ledger)
    second = record_study(d, b, m)
    assert second["comparison_specification_sha256"] == original["comparison_specification_sha256"]
    assert (
        second["artifacts"]["behavioural"]["sha256"]
        != original["artifacts"]["behavioural"]["sha256"]
    )
    assert second["execution_id"] != original["execution_id"]
    ledger["arms"]["baseline"]["settings"]["generation"]["max_tokens"] = 24
    dump(b, ledger)
    assert (
        record_study(d, b, m)["comparison_specification_sha256"]
        != original["comparison_specification_sha256"]
    )
    assert specification_digest({"a": 2, "b": 1}) == specification_digest({"b": 1, "a": 2})


@pytest.mark.parametrize("failure", ["missing", "different", "swapped", "role"])
def test_inconsistent_bindings_do_not_produce_joint_observations(reports, failure):
    d, b, m, diff, _ = reports
    if failure == "missing":
        diff["candidate"]["weight_content_sha256"] = None
    elif failure == "different":
        diff["candidate"]["weight_content_sha256"] = "a" * 64
    elif failure == "swapped":
        for arm in ("baseline", "candidate"):
            diff[arm]["weight_content_sha256"] = hashlib.sha256(
                ("candidate" if arm == "baseline" else "baseline").encode()
            ).hexdigest()
    else:
        diff["baseline"]["role"] = "candidate"
    dump(d, diff)
    record_study(d, b, m)
    result = link_study(m)
    assert result["issues"] and result["observations"] is None


def test_changed_report_cannot_be_relinked_under_frozen_digest(reports):
    d, b, m, _, ledger = reports
    record_study(d, b, m)
    expected = hashlib.sha256(m.read_bytes()).hexdigest()
    report = link_study(m, expected_manifest_sha256=expected)
    assert report["binding_status"] == "matched"
    ledger["spec"]["purpose"] = "weights"
    dump(b, ledger)
    assert "frozen SHA-256" in link_study(m)["issues"][0]
    m.write_bytes(m.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Manifest bytes"):
        link_study(m, expected_manifest_sha256=expected)


def test_aliasing_inputs_and_path_valued_protocols_fail_closed(reports, tmp_path):
    d, b, _, _, ledger = reports
    with pytest.raises(ValueError, match="distinct"):
        record_study(d, b, b)
    ledger["arms"]["candidate"]["settings"]["tokenizer"] = str(tmp_path / "different-tokenizer")
    dump(b, ledger)
    with pytest.raises(ValueError, match="local path"):
        record_study(d, b, b.with_name("out.json"))


def test_cli_writes_mismatch_report_for_unavailable_source(reports):
    d, b, m, *_ = reports
    cli = CliRunner()
    assert cli.invoke(app, ["record", str(d), str(b), "--manifest", str(m)]).exit_code == 0
    b.unlink()
    result = cli.invoke(
        app,
        [
            "link",
            str(m),
            "--json-out",
            str(m.with_suffix(".link.json")),
            "--html-out",
            str(m.with_suffix(".html")),
        ],
    )
    assert result.exit_code == 1
    assert json.loads(m.with_suffix(".link.json").read_text())["availability"] == "withheld"
