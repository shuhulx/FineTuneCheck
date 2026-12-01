"""Portable verification without distributing case-level training or evaluation records."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest


def test_study_anchor_roles_and_missing_source_scopes(tmp_path):
    script = Path(__file__).parents[1] / "examples" / "linked_study" / "verify_pythia.py"
    study = runpy.run_path(str(script))
    paths = study["layout"]()
    assert len(paths) == 71
    spec = study["SPEC"]
    manifest = {
        "schema_version": "pythia70m.study/v1",
        "specification": spec,
        "specification_sha256": study["canonical"](spec),
        "artifacts": {p: {"schema": s, "sha256": "0" * 64} for p, s in paths.items()},
    }
    path = tmp_path / "manifest.json"

    def seal():
        path.write_text(json.dumps(manifest))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    anchor = seal()
    result = study["verify"](tmp_path, anchor)
    assert result["status"] == "partial"
    assert all(section["status"] == "missing" for section in result["sections"].values())
    manifest["specification"] = {**spec, "endpoint": ["step3000", "step1000"]}
    manifest["specification_sha256"] = study["canonical"](manifest["specification"])
    altered = seal()
    with pytest.raises(ValueError, match="trust anchor"):
        study["verify"](tmp_path, anchor)
    with pytest.raises(ValueError, match="specification"):
        study["verify"](tmp_path, altered)
