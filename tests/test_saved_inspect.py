"""Data-only import of public-writer fixtures, with recorded failures and repeated epochs."""

import json
import socket
from pathlib import Path

import pytest

from finetunecheck.saved import compare_saved

pytest.importorskip(
    "inspect_ai.log", reason="Install the inspect extra on Python 3.11+ for log integration tests."
)

FIXTURES = Path(__file__).parents[1] / "examples" / "saved" / "fixtures"


def test_inspect_reader_preserves_scalars_epochs_failures_and_raw_outputs(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network access during local log analysis")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    opts = json.loads((FIXTURES / "inspect-spec.json").read_text())
    a = FIXTURES / "baseline.json"
    b = FIXTURES / "candidate.eval"
    original = b.read_bytes()
    r = compare_saved(a, b, opts)
    assert b.read_bytes() == original
    assert r["arms"]["candidate"]["producer_version"] == "0.3.292"
    assert r["coverage"]["matched"] == 4 and r["coverage"]["unscored_pairs"] == 1
    assert r["statistics"]["scored_units"] == 2 and r["statistics"]["mean_effect"] == 0
    records = {(row["unit"]["sample_id"], row["unit"]["epoch"]): row for row in r["ledger"]}
    assert records[("one", 2)]["candidate"]["error"] == "synthetic sample failure"
    assert records[("two", 1)]["candidate"]["truncated"] is True
    assert records[("one", 1)]["baseline"]["evidence"]["scores"]["other"]["value"] is True
    assert records[("one", 1)]["baseline"]["explanation"] == "synthetic explanation"
    assert compare_saved(a, b, {**opts, "scorer": "other"})["statistics"]["mean_effect"] == 0
    with pytest.raises(ValueError, match="scorer explicitly"):
        compare_saved(a, b, {**opts, "scorer": None})
    assert r["statistics"]["interval"] is None


def test_inspect_aggregate_only_and_non_scalar(tmp_path):
    opts = json.loads((FIXTURES / "inspect-spec.json").read_text())
    artifact = json.loads((FIXTURES / "baseline.json").read_text())
    path = tmp_path / "log.json"
    artifact["samples"][0]["scores"]["correct"]["value"] = {"dimension": 0.5}
    path.write_text(json.dumps(artifact))
    r = compare_saved(path, path, opts)
    assert any(row["candidate"]["status"] == "unsupported_score" for row in r["ledger"])
    del artifact["samples"]
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="Aggregate-only"):
        compare_saved(path, path, opts)
