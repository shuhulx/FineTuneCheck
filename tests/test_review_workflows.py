import hashlib
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from finetunecheck.bundle import verify_bundle
from finetunecheck.cli import app
from finetunecheck.demo import run_demo
from finetunecheck.policy import evaluate_policy
from finetunecheck.rescore import rescore


def test_cli_demo_retains_source_identity_after_relocation(tmp_path):
    original = tmp_path / "private-workspace" / "paired-evaluation"
    result = CliRunner().invoke(app, ["demo", str(original)])
    assert result.exit_code == 0, result.output
    moved = tmp_path / "public-demo"
    original.rename(moved)
    for artifact in moved.iterdir():
        assert b"private-workspace" not in artifact.read_bytes(), artifact.name
    ledger = moved / "comparison.json"
    rescored = json.loads((moved / "rescored.json").read_bytes())
    assert rescored["source_sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    for comparison in (json.loads(ledger.read_bytes()), rescored["comparison"]):
        for arm in comparison["arms"].values():
            assert arm["source_path"] == "native.json"
            source = moved / arm["source_path"]
            assert hashlib.sha256(source.read_bytes()).hexdigest() == arm["source_sha256"]


def test_policy_and_rescoring_preserve_responses(tmp_path):
    d = tmp_path / "demo"
    run_demo(d)
    load = lambda key: json.loads((d / (key + ".json")).read_text())  # noqa: E731
    original, policy, rubric = map(load, ("comparison", "policy", "rubric"))
    failed = load("rescored")
    failed["comparison"]["arms"]["candidate"]["category_status"] = "ERROR"
    assert evaluate_policy({**policy, "failure": "violate"}, [failed])["status"] == "violated"
    assert evaluate_policy(policy, [failed])["status"] == "insufficient_evidence"
    assert load("before")["exit_code"] == 1 and load("after")["exit_code"] == 0
    assert (
        evaluate_policy(
            {**policy, "max_regressions": 1, "noninferiority_margin": 0.25}, [original]
        )["status"]
        == "insufficient_evidence"
    )
    r = load("rescored")
    assert r["source_sha256"] == hashlib.sha256((d / "comparison.json").read_bytes()).hexdigest()
    for old, new in zip(original["ledger"], r["comparison"]["ledger"], strict=True):
        for side in ("baseline", "candidate"):
            assert new[side]["output"] == old[side]["output"]
            assert new[side]["source_ref"] == old[side]["source_ref"]
            assert new[side]["original_assessment"]["score"] == old[side]["score"]
    assert r["comparison"]["ledger"][0]["effect"] == 0 and original["ledger"][0]["effect"] == -1
    original["ledger"][0]["candidate"]["target"] = None
    p = d / "incomplete.json"
    p.write_text(json.dumps(original))
    assert rescore(p, rubric)["comparison"]["coverage"]["unscored_pairs"] == 1
    original["ledger"][0]["effect"] = 0
    with pytest.raises(ValueError, match="paired effect"):
        evaluate_policy(policy, [original])
    runner = CliRunner()
    assert (
        runner.invoke(
            app,
            [
                "policy",
                str(d / "policy.json"),
                str(d / "comparison.json"),
                "-o",
                str(d / "expected.json"),
            ],
        ).exit_code
        == 1
    )
    assert (
        runner.invoke(
            app,
            [
                "rescore",
                str(d / "comparison.json"),
                str(d / "rubric.json"),
                "-o",
                str(d / "native.json"),
            ],
        ).exit_code
        != 0
    )
    original["compatibility"]["status"] = "incompatible"
    assert evaluate_policy(policy, [original])["exit_code"] == 4


def test_bundle_trust_roles_missing_schema_and_traversal(tmp_path):
    o = tmp_path / "bundle"
    shutil.copytree(Path(__file__).parents[1] / "examples/bundle", o)
    p = o / "manifest.json"
    digest = (o / "expected.sha256").read_text().strip()
    assert verify_bundle(p, digest)["status"] == "verified"
    assert verify_bundle(p, "0" * 64)["status"] == "invalid"

    def modified(doc):
        data = json.dumps(doc).encode()
        p.write_bytes(data)
        return verify_bundle(p, hashlib.sha256(data).hexdigest())

    base = json.loads(p.read_text())
    from copy import deepcopy

    d = deepcopy(base)
    d["artifacts"][0]["location"] = "../other.json"
    assert "escapes" in modified(d)["issues"][0]
    d = deepcopy(base)
    d["artifacts"][0]["role"] = "behavioural"
    assert "required role" in modified(d)["issues"][0]
    d = deepcopy(base)
    d["artifacts"][1]["schema_version"] = "unknown"
    assert "schema mismatch" in modified(d)["issues"][0]
    (o / "native.json").unlink()
    assert "unavailable" in modified(base)["issues"][0]


def test_model_cka_rejects_tokenizer_misalignment():
    from types import SimpleNamespace

    import torch

    from finetunecheck.deep_analysis.representation import CKAAnalyzer

    def model(ids):
        return SimpleNamespace(
            device="cpu",
            tokenizer=lambda *a, **k: {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
            get_hidden_states=lambda *a, **k: {0: ids[:, :, None].float()},
        )

    a = torch.tensor([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="Token IDs"):
        CKAAnalyzer().analyze(model(a), model(a.flip(0)), ["A", "B"])
