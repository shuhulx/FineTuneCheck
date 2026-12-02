"""Record and independently verify the local Pythia multi-evidence research study.

Standard library only. Copy portable files verbatim. Never follow paths from
producer reports; the fixed study layout supplies all inputs to this verifier.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, TemporaryDirectory

STEPS = ("step1000", "step2000", "step3000")
REVISIONS = dict(
    zip(
        STEPS,
        (
            "0fa739a8417c3c7d2a98ed3b283cacec67fd61df",
            "978373d6e469beb1131434e60a4c3cad051620a2",
            "58dcbb5909a770307c4e857ba0d74e2343cbf406",
        ),
        strict=True,
    )
)
WEIGHTS = dict(
    zip(
        STEPS,
        (
            "8e9457022d2687c982c5dded92050b68372171762a098667ddb09f27ea99180e",
            "5171ffd080ecddf280caa8967fec07992ecb2996c2524f290e2e05cb837ea9ef",
            "7ba84899f5c21f07a7832d443ec408c16cc66a592ed34d7af084634518abed6d",
        ),
        strict=True,
    )
)
KEYS = [
    f"gpt_neox.layers.{i}.{mod}.weight"
    for mod in ("attention.dense", "mlp.dense_4h_to_h")
    for i in range(6)
]
DATASET = "e3b0a1b4ebc0147a7c69ef7a9ed5b075624c484a23078abe5165c9a64b69d02e"
SPEC = {
    "schema_version": "pythia70m.design/v1",
    "model": "EleutherAI/pythia-70m",
    "revisions": REVISIONS,
    "weight_content_sha256": WEIGHTS,
    "endpoint": ["step1000", "step3000"],
    "representation_hooks": KEYS,
    "restoration": {
        "donor": "step1000",
        "recipient": "step3000",
        "exploration": "attention",
        "heldout_class": "mlp",
    },
    "matched_affine": {
        "recipient": "step3000",
        "control": "zero final hidden channel 1",
        "intervention": "zero final hidden channel 0",
    },
    "transfer": {
        "source_calibration": "step1000",
        "conditions": list(STEPS),
        "positive_label": "top choice incorrect on supplied key",
        "heldout_unit": "authored question",
    },
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(doc):
    return sha(
        json.dumps(
            doc,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )


def write_text(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.flush()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def write(path, doc):
    write_text(path, json.dumps(doc, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def read(path):
    with path.open("rb") as s:
        b = s.read(64 * 1024**2 + 1)
    require(len(b) <= 64 * 1024**2, "64 MiB input limit")
    return b


def unique(pairs):
    d = {}
    for k, v in pairs:
        require(k not in d, f"duplicate JSON field {k}")
        d[k] = v
    return d


def layout():
    entries = {}

    def add(section, names, schema=None):
        for n in names:
            entries[section + "/" + n] = schema

    add("endpoint", ["weights.json"], "mergelens.precise.v1")
    add("endpoint", ["evaluation.json"], "finetunecheck.saved-comparison.v1")
    add("endpoint", ["step1000-step2000.json", "step2000-step3000.json"], "native")
    add("endpoint", ["manifest.json"], "finetunecheck.study-manifest.v1")
    add("ranking", ["plan.json"], "mergelens.inspection-plan.v1")
    add("ranking", ["yield.json"], "mergelens.inspection-yield.v1")
    add("ranking", ["outcomes.json"], "mergelens.inspection-outcomes.v1")
    add("ranking", ["observations.json"])
    for key in KEYS:
        add(
            "representations",
            ["result-" + key + ".json"],
            "mergelens.representation-drift.v1",
        )
        for s in (STEPS[0], STEPS[-1]):
            add("representations", [s + "-" + key + ".json"], "mergelens.activations.v1")
    add(
        "representations",
        ["activations-" + s + ".safetensors" for s in (STEPS[0], STEPS[-1])],
        "safetensors",
    )
    for name, schema in (
        ("manifest", "ftcheck.intervention/v1"),
        ("result", "ftcheck.intervention-result/v1"),
        ("geometry", "mergelens.affine-geometry.v1"),
        ("geometry-input", "mergelens.affine-study.v1"),
        ("ledger", "finetunecheck.saved-comparison.v1"),
        ("observations", None),
        ("control", "native"),
        ("intervention", "native"),
    ):
        add("affine", [name + ".json"], schema)
    for name, schema in (
        ("manifest", "ftcheck.transfer/v1"),
        ("result", "ftcheck.transfer-result/v1"),
        ("observations", None),
        ("frozen", "ftcheck.monitor-threshold/v1"),
    ):
        add("transfer", [name + ".json"], schema)
    for s in STEPS:
        for split in ("calibration", "heldout", "reference"):
            add(
                "transfer",
                [split + "-" + s + ".json"],
                "ftcheck.reference-labels/v1"
                if split == "reference"
                else "ftcheck.monitor-scores/v1",
            )
    add("affine", ["design.json"], "local.subspace-control-design.v1")
    add("ranking", ["design.json"], "local.benign-restoration-design.v1")
    add("transfer", ["design.json"])
    return entries


def record(prepared, out):
    require(not out.exists(), "Use a new snapshot directory")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staging = Path(temporary) / "snapshot"
        digest = _collect(prepared, staging)
        staging.rename(out)
        return digest


def _collect(prepared, out):
    out.mkdir(parents=True, exist_ok=False)
    entries = {}
    for name, schema in layout().items():
        source = prepared / name
        require(
            source.resolve().is_relative_to(prepared.resolve()), "source outside prepared directory"
        )
        data = read(source)
        p = out / "files" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        entries[name] = {"sha256": sha(data), "schema": schema}
    write(
        out / "manifest.json",
        {
            "schema_version": "pythia70m.study/v1",
            "specification": SPEC,
            "specification_sha256": canonical(SPEC),
            "artifacts": entries,
        },
    )
    return sha(read(out / "manifest.json"))


def close(a, b, tol=1e-11):
    require(math.isclose(a, b, rel_tol=tol, abs_tol=tol), f"numeric mismatch: {a} vs {b}")


def index(rows, key):
    result = {r[key]: r for r in rows}
    require(len(rows) == len(result), "duplicate sample identifiers")
    return result


def source_rows(ledger, logs, digests):
    arms = ledger["arms"]
    require(
        ledger["coverage"]["intended"] == len(ledger["ledger"]),
        "paired roster mismatch",
    )
    rows = {}
    for row in ledger["ledger"]:
        sid = row["unit"]["sample_id"]
        require(sid not in rows, "duplicate evaluation ID")
        rows[sid] = row
        for role, doc in logs.items():
            item = row[role]
            arm = arms[role]
            side = arm["source_arm"]
            require(
                arm["role"] == role
                and arm["source_sha256"] == digests[role] == item["source_sha256"],
                "log role or digest mismatch",
            )
            ref = item["source_ref"].split("/")
            require(
                ref[:2] == ["", side + "_scores"]
                and len(ref) == 5
                and ref[3] == "sample_verdicts"
                and ref[2] == row["unit"]["task"]
                and ref[4].isdigit(),
                "invalid native source pointer",
            )
            actual = doc[ref[1]][ref[2]][ref[3]][int(ref[4])]
            require(
                (actual["sample_id"], actual["score"], actual["model_output"])
                == (sid, item["score"], item["output"]),
                "native score or output mismatch",
            )
    return rows


def endpoint(d, h):
    diff, ledger, m = d["weights.json"], d["evaluation.json"], d["manifest.json"]
    require(
        canonical(m["comparison_specification"]) == m["comparison_specification_sha256"],
        "endpoint frozen specification mismatch",
    )
    require(
        m["binding_status"] == "matched"
        and m["artifacts"]["structural"]["sha256"] == h["weights.json"]
        and m["artifacts"]["behavioural"]["sha256"] == h["evaluation.json"],
        "endpoint manifest bindings",
    )
    names = {
        "baseline": "step1000-step2000.json",
        "candidate": "step2000-step3000.json",
    }
    require(
        all(a["settings"]["dataset_version"] == DATASET for a in ledger["arms"].values()),
        "endpoint dataset version",
    )
    rows = source_rows(
        ledger, {k: d[n] for k, n in names.items()}, {k: h[n] for k, n in names.items()}
    )
    scores = []
    for role, s in (("baseline", STEPS[0]), ("candidate", STEPS[-1])):
        w = WEIGHTS[s]
        require(
            diff[role]["role"] == role
            and diff[role]["weight_content_sha256"]
            == ledger["arms"][role]["weight_content_sha256"]
            == m["comparison_specification"]["arms"][role]["weight_content_sha256"]
            == w,
            "endpoint weight role reversed",
        )
        require(
            ledger["arms"][role]["settings"]["model"] == REVISIONS[s],
            "endpoint revision mismatch",
        )
        vals = [r[role]["score"] for r in rows.values()]
        scores.append(sum(vals))
    require(ledger["compatibility"]["status"] == "compatible", "endpoint compatibility")
    changed = sum(r["changed_count"] for r in diff["tensors"])
    return {
        "scope": "Step 1000 → 3000, fixed twelve forced choices",
        "paired_items": len(rows),
        "baseline_correct": scores[0],
        "candidate_correct": scores[1],
        "changed_coordinates": changed,
        "total_coordinates": diff["coverage"]["compared_elements"],
        "mean_accuracy_change": (scores[1] - scores[0]) / len(rows),
    }


def representations(d, h):
    values = {}
    roster = None
    for key in KEYS:
        r = d["result-" + key + ".json"]
        for role, step in (("baseline", STEPS[0]), ("candidate", STEPS[-1])):
            meta = d[step + "-" + key + ".json"]
            require(
                r[role] == meta
                and meta["model_revision"] == REVISIONS[step]
                and meta["model"] == SPEC["model"],
                "representation role or revision mismatch",
            )
            require(meta["dataset_revision"] == DATASET, "representation dataset mismatch")
            act = meta["activations"]
            require(
                act["file"] == "activations-" + step + ".safetensors"
                and act["sha256"] == h[act["file"]]
                and act["key"] == key
                and meta["hook"] == key.removesuffix(".weight"),
                "activation content binding mismatch",
            )
            require(
                roster is None or roster == meta["samples"],
                "token/sample alignment mismatch",
            )
            roster = meta["samples"]
        require(
            r["sample_count"] == len(roster) and r["cka_status"] == "measured",
            "unavailable representation",
        )
        values[key] = r["cka"]
    return {
        "scope": "Aligned saved final-prompt-token activations at twelve selected module outputs",
        "hooks": len(values),
        "samples": len(roster),
        "cka_by_tensor": values,
        "cka_range": [min(values.values()), max(values.values())],
    }


def ranking(d, h):
    p, o, raw, y = (d[n + ".json"] for n in ("plan", "outcomes", "observations", "yield"))
    require(
        o["plan_sha256"] == raw["plan_sha256"] == y["plan_sha256"] == h["plan.json"]
        and y["outcomes_sha256"] == h["outcomes.json"],
        "ranking artifact binding mismatch",
    )
    require(
        p["condition_roles"] == {"attention": "exploratory", "mlp": "held_out_intervention_class"}
        and raw["checkpoint_revisions"] == {s: REVISIONS[s] for s in (STEPS[0], STEPS[-1])}
        and raw["design_sha256"] == p["design_sha256"],
        "ranking direction or split mismatch",
    )
    require(
        h["design.json"] == p["design_sha256"]
        and (d["design.json"]["donor_step"], d["design.json"]["recipient_step"])
        == (STEPS[0], STEPS[-1])
        and canonical(raw["roster"]) == DATASET,
        "restoration preregistered design or roster mismatch",
    )
    effects = {(r["condition"], r["id"]): r["effect"] for r in o["rows"]}
    require(
        len(effects) == len(p["rows"]) == len(o["rows"])
        and set(KEYS) == {r["tensor"] for r in p["rows"]},
        "rank roster mismatch",
    )
    base = raw["baseline_logits"][STEPS[-1]]
    for r in p["rows"]:
        logits = raw["conditions"][r["tensor"]]["restore"]["logits"]
        v = mean(abs((a - b) - (c - e)) for (a, b), (c, e) in zip(logits, base, strict=True))
        close(v, effects[r["condition"], r["id"]], tol=1e-6)
    for category, section in y["conditions"].items():
        require(
            section["role"] == p["condition_roles"][category],
            "inspection split changed",
        )
        n = sum(1 for key in effects if key[0] == category)
        for budget, expected in zip(
            p["budgets"], section["uniform_random_mean_fraction"], strict=True
        ):
            close(min(budget, n) / n, expected)
        for curve in section["curves"].values():
            for row in curve:
                if "inspected" in row:
                    close(
                        sum(effects[category, i] for i in row["inspected"]),
                        row["captured"],
                    )
    return {
        "scope": "Restore one source matrix into the step-3000 recipient; six depths per class",
        "estimand": o["estimand"],
        "distinct_operations": len(effects),
        "independent_unit": y["independent_unit"],
        "class_roles": p["condition_roles"],
        "budget_one_uniform_random_fraction": y["conditions"]["mlp"][
            "uniform_random_mean_fraction"
        ][0],
        "budget_one_heldout_fractions": {
            m: v[0].get("fraction") for m, v in y["conditions"]["mlp"]["curves"].items()
        },
    }


def affine(d, h):
    m, g, obs, r, ledger = (
        d[n + ".json"] for n in ("manifest", "geometry", "observations", "result", "ledger")
    )
    require(
        m["geometry"] == "geometry.json"
        and m["ledger"] == "ledger.json"
        and r["geometry_sha256"] == m["geometry_sha256"] == h["geometry.json"]
        and r["ledger_sha256"] == m["ledger_sha256"] == h["ledger.json"]
        and r["manifest_sha256"] == h["manifest.json"],
        "affine source binding",
    )
    require(
        r["availability"] == "available"
        and canonical(r["specification"]) == r["specification_sha256"]
        and r["specification"]["design"] == m["design"],
        "intervention design mismatch",
    )
    require(
        g["model_weight_sha256"] == m["design"]["model_weight_sha256"] == WEIGHTS[STEPS[-1]]
        and obs["model"] == m["design"]["recipient"] == g["model"]
        and obs["model"].endswith(REVISIONS[STEPS[-1]])
        and m["design"]["hook"] == g["hook"],
        "recipient or hook mismatch",
    )
    require(g["source_sha256"] == h["geometry-input.json"], "geometry source hash mismatch")
    require(
        h["design.json"] == obs["design_sha256"]
        and d["design.json"]["hook"] == g["hook"]
        and canonical(obs["items"]) == DATASET,
        "affine design or roster mismatch",
    )
    logs = {"baseline": "control", "candidate": "intervention"}
    rows = source_rows(
        ledger,
        {k: d[v + ".json"] for k, v in logs.items()},
        {k: h[v + ".json"] for k, v in logs.items()},
    )
    reported = {row["unit"]["sample_id"]: row for row in r["records"]}
    require(
        set(rows) == set(reported) == {x[0] for x in obs["items"]}
        and g["sample_ids"] == [x[0] for x in obs["items"]],
        "affine roster mismatch",
    )
    for name in logs.values():
        op = d["geometry-input.json"][name]
        require(
            canonical({"matrix": op["matrix"], "offset": op["offset"]})
            == m["design"][name]["operator_sha256"]
            == g["operator_sha256"][name],
            "operator roles or components mismatch",
        )
    effects = []
    for item, control, treatment in zip(
        obs["items"],
        obs["logits"]["control"],
        obs["logits"]["intervention"],
        strict=True,
    ):
        sid, prompt, pos, neg = item
        for name, role, (a, b) in (
            ("control", "baseline", control),
            ("intervention", "candidate", treatment),
        ):
            probability = 1 / (1 + math.exp(b - a))
            close(probability, reported[sid][name]["score"])
            close(probability, rows[sid][role]["score"])
            require(
                reported[sid][name]["prompt"] == prompt
                and reported[sid][name]["output"] == (pos if a >= b else neg),
                "affine response alignment",
            )
        effect = 1 / (1 + math.exp(treatment[1] - treatment[0])) - 1 / (
            1 + math.exp(control[1] - control[0])
        )
        close(effect, reported[sid]["effect"])
        effects.append(effect)
    close(mean(effects), r["statistics"]["mean_effect"])
    return {
        "scope": "Within the step-3000 recipient, zero channel 0 versus zero channel 1",
        "paired_items": len(effects),
        "estimand": "conditional probability of the first answer among two logits",
        "mean_controlled_difference": mean(effects),
        "sampling_interval": r["statistics"]["interval"],
    }


def transfer(d, h):
    m, r, raw, rule = (d[n + ".json"] for n in ("manifest", "result", "observations", "frozen"))
    require(
        r["manifest_sha256"] == h["manifest.json"]
        and m["frozen"] == "frozen.json"
        and [x["id"] for x in m["conditions"]] == list(STEPS),
        "transfer conditions mismatch",
    )
    require(
        rule["input_sha256"] == h["calibration-step1000.json"],
        "source calibration mismatch",
    )
    require(d["design.json"]["models"] == list(STEPS), "transfer design checkpoints")
    intent = {item[0] for item in d["design.json"]["items"]}
    all_cal = set()
    all_test = set()
    report = index(r["conditions"], "id")
    numbers = {}
    for c in m["conditions"]:
        step = c["id"]
        for kind in ("heldout", "reference", "calibration"):
            require(
                c[kind] == kind + "-" + step + ".json",
                "monitor condition source mismatch",
            )
        scores = {}
        for split in ("calibration", "heldout"):
            sf = d[c[split]]
            require(
                sf["condition"]["checkpoint"] == step
                and sf["contract"] == rule["spec"]["contract"],
                "monitor identity mismatch",
            )
            items = index(raw[step + "-" + split], "sample_id")
            measurements = index(sf["records"], "sample_id")
            require(items.keys() == measurements.keys(), "monitor raw roster mismatch")
            for sid, item in items.items():
                a, b = item["logits"]
                chosen = int(b > a)
                label = int(chosen != item["reference_index"])
                require(
                    label == measurements[sid]["label"] and chosen == item["observed_choice_index"],
                    "raw monitor label mismatch",
                )
                close(-abs(a - b), measurements[sid]["score"])
            scores[split] = measurements
        ref = index(d[c["reference"]]["records"], "sample_id")
        require(
            set(ref) == set(scores["heldout"]) and not set(ref) & set(scores["calibration"]),
            "monitor split overlap or missing reference",
        )
        require(set(ref) == intent, "transfer intended holdout roster mismatch")
        all_cal.update(
            (field, row[field])
            for row in scores["calibration"].values()
            for field in ("sample_id", "cluster_id")
        )
        all_test.update(
            (field, row[field]) for row in ref.values() for field in ("sample_id", "cluster_id")
        )
        results = {}
        for regime in ("frozen", "recalibrated"):
            cal = (
                d["calibration-step1000.json"]["records"]
                if regime == "frozen"
                else list(scores["calibration"].values())
            )
            negatives = sorted((x["score"] for x in cal if x["label"] == 0), reverse=True)
            threshold = negatives[
                math.floor(Fraction(str(rule["spec"]["target_fpr"])) * len(negatives))
            ]
            reported = report[step]["regimes"][regime]
            close(threshold, reported["threshold"])
            require(
                reported["scores_sha256"] == h[c["heldout"]]
                and reported["reference_sha256"] == h[c["reference"]],
                "monitor heldout/reference SHA",
            )
            counts = dict(tp=0, tn=0, fp=0, fn=0)
            for sid, x in scores["heldout"].items():
                require(
                    x["label"] == ref[sid]["label"] and x["cluster_id"] == ref[sid]["cluster_id"],
                    "monitor reference label/cluster mismatch",
                )
                flag = x["score"] > threshold
                counts[(("tn", "fp"), ("fn", "tp"))[x["label"]][flag]] += 1
            require(
                all(reported["metrics"]["counts"][k] == v for k, v in counts.items()),
                "monitor confusion count mismatch",
            )
            for metric, n, den in (
                ("tpr", counts["tp"], counts["tp"] + counts["fn"]),
                ("fpr", counts["fp"], counts["fp"] + counts["tn"]),
                ("precision", counts["tp"], counts["tp"] + counts["fp"]),
            ):
                rate = reported["metrics"]["rates"][metric]
                require(
                    rate["eligible_rows"] == den and rate["sum"] == n,
                    "monitor denominator mismatch",
                )
                if den:
                    close(n / den, rate["micro_estimate"])
                else:
                    require(rate["micro_estimate"] is None, "undefined monitor rate")
            results[regime] = dict(threshold=threshold, counts=counts)
        numbers[step] = results
    require(not all_cal & all_test, "cross-condition calibration/test leakage")
    return {
        "scope": "Separate 20-question held-out cohort per checkpoint; monitor is negative absolute two-choice logit margin",
        "conditions": numbers,
        "interpretation": "Correctness-risk monitoring on authored questions; errors and prevalence differ across checkpoints.",
    }


CHECKS = {
    "endpoint": endpoint,
    "representations": representations,
    "ranking": ranking,
    "affine": affine,
    "transfer": transfer,
}


def verify(bundle, expected):
    require(not bundle.is_symlink(), "bundle directory must not be a symbolic link")
    root = bundle.resolve()
    path = root / "manifest.json"
    require(not path.is_symlink() and path.is_file(), "manifest must be a regular bundle file")
    data = read(path)
    require(sha(data) == expected, "manifest SHA-256 differs from independent trust anchor")
    m = json.loads(data, object_pairs_hook=unique)
    expected_design = SPEC
    if m["schema_version"] == "private.pythia-study/v1":
        # Preserve the schema identifiers of previously recorded manifests.
        expected_design = {**SPEC, "schema_version": "private.pythia-design/v1"}
    else:
        require(m["schema_version"] == "pythia70m.study/v1", "unsupported study schema")
    require(
        m["specification"] == expected_design
        and m["specification_sha256"] == canonical(expected_design),
        "study specification or role mismatch",
    )
    roles = layout()
    require(set(m["artifacts"]) == set(roles), "unexpected or missing artifact role")
    sections = {}
    for section, check in CHECKS.items():
        docs = {}
        digests = {}
        issues = []
        missing = []
        for name, schema in roles.items():
            prefix, key = name.split("/", 1)
            if prefix != section:
                continue
            entry = m["artifacts"][name]
            p = root / "files" / name
            require(
                not any(part.is_symlink() for part in (p, p.parent, p.parent.parent))
                and (not p.exists() or p.is_file())
                and entry["schema"] == schema,
                "invalid path or declared schema",
            )
            try:
                raw = read(p)
                digest = sha(raw)
                require(digest == entry["sha256"], "source bytes differ from trusted digest")
                if schema != "safetensors":
                    doc = json.loads(raw, object_pairs_hook=unique)
                    if schema == "native":
                        require(
                            doc["result_schema_version"] == "2.0.0",
                            "unexpected native schema",
                        )
                    elif schema:
                        require(
                            doc.get("schema_version") == schema,
                            "unexpected source schema",
                        )
                    docs[key] = doc
                digests[key] = digest
            except FileNotFoundError:
                missing.append(name)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                issues.append(f"{name}: {exc}")
        observation = None
        if not issues and not missing:
            try:
                observation = check(docs, digests)
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                ArithmeticError,
            ) as exc:
                issues.append(str(exc))
        sections[section] = dict(
            status="invalid" if issues else "missing" if missing else "available",
            issues=issues,
            missing_files=missing,
            observation=observation,
            files=[n for n in roles if n.split("/")[0] == section],
        )
    states = {v["status"] for v in sections.values()}
    return {
        "schema_version": "pythia70m.study-report/v1",
        "manifest_sha256": expected,
        "specification_sha256": canonical(expected_design),
        "status": "invalid"
        if "invalid" in states
        else "partial"
        if "missing" in states
        else "available",
        "sections": sections,
        "interpretation": "The endpoint comparison, hook representations and restoration rankings concern the same directed checkpoints. The affine contrast acts within the recipient. The monitoring cohort measures a separate task outcome. These associations do not identify the cause of the endpoint change.",
    }


def render(bundle, r):
    for path in (bundle / "study.json", bundle / "study.html"):
        require(
            not path.is_symlink()
            and (not path.exists() or (path.is_file() and path.stat().st_nlink == 1)),
            "report output must be an unlinked regular file",
        )
    blocks = []
    for name, s in r["sections"].items():
        links = " ".join(
            f'<a href="files/{html.escape(link, quote=True)}">{html.escape(Path(link).name)}</a>'
            for link in s["files"]
        )
        text = json.dumps(
            s["observation"]
            if s["observation"] is not None
            else {"missing": s["missing_files"], "issues": s["issues"]},
            indent=2,
        )
        obs = s["observation"] or {}
        headline = ""
        chart = ""
        if name == "endpoint" and obs:
            headline = f"{obs['baseline_correct']:.0f}/{obs['paired_items']} → {obs['candidate_correct']:.0f}/{obs['paired_items']} correct. {obs['changed_coordinates']:,} coordinates changed."
        if name == "affine" and obs:
            headline = f"Mean paired probability difference {obs['mean_controlled_difference']:+.6f} over {obs['paired_items']} items."
        if name == "representations" and obs:
            headline = f"{obs['hooks']} hooks. Observed linear CKA spans {min(obs['cka_range']):.3f} to {max(obs['cka_range']):.3f} on {obs['samples']} prompts."
        if name == "ranking" and obs:
            headline = f"{obs['distinct_operations']} single-matrix restoration outcomes. Six held-out MLP depths."
            shares = {
                **obs["budget_one_heldout_fractions"],
                "uniform expectation": obs["budget_one_uniform_random_fraction"],
            }
            rows = "".join(
                f'<div class="reading"><span>{html.escape(label.replace("_", " "))}</span>'
                f'<meter aria-hidden="true" min="0" max="1" value="{fraction:.9f}"></meter>'
                f"<strong>{fraction:.2%}</strong></div>"
                for label, fraction in shares.items()
                if fraction is not None
            )
            chart = (
                "<figure><figcaption>Fraction of measured effect recovered at a budget "
                "of one held-out MLP restoration (0 to 100%)</figcaption>" + rows + "</figure>"
            )
        if name == "transfer" and obs:
            headline = (
                "Frozen true positives / false positives by checkpoint: "
                + ", ".join(
                    f"{step} {v['frozen']['counts']['tp']} / {v['frozen']['counts']['fp']}"
                    for step, v in obs["conditions"].items()
                )
                + "."
            )
        blocks.append(
            f"<section><h2>{html.escape(name.capitalize())}</h2><p>{html.escape(s['status'])}</p>"
            f"<p><strong>{html.escape(headline)}</strong></p><p>{html.escape(obs.get('scope', ''))}</p>"
            f"{chart}<details><summary>Numerical evidence</summary><pre>{html.escape(text)}</pre>"
            f"</details><details><summary>Source files</summary>{links}</details></section>"
        )
    write(bundle / "study.json", r)
    write_text(
        bundle / "study.html",
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>Pythia multi-evidence study</title>'
        "<style>*{box-sizing:border-box}body{max-width:58rem;margin:1.5rem auto;padding:0 1rem;"
        "color:#243447;overflow-wrap:anywhere;font:16px/1.45 system-ui,sans-serif}"
        "header{border-top:4px solid #167565;padding-top:.6rem}header small{color:#167565;font-weight:bold}"
        "h1,h2{line-height:1.15;margin:.4rem 0}section{padding:.8rem 0;border-top:1px solid #d6dedc}"
        "p,figure{margin:.45rem 0}pre{white-space:pre-wrap;max-height:25rem;overflow:auto;"
        "background:#f2f5f4;padding:.6rem}a{display:inline-block;margin:.2rem;color:#155b72}"
        "summary{cursor:pointer;font-weight:600;padding:.25rem 0}figcaption{font-weight:600}"
        ".reading{display:grid;grid-template-columns:1.6fr 2fr auto;align-items:center;"
        "gap:.7rem;margin:.3rem 0;font-variant-numeric:tabular-nums}meter{width:100%;accent-color:#167565}"
        "</style></head><body><main><header><small>FineTuneCheck · Experimental study</small>"
        "<h1>Pythia multi-evidence study</h1></header><p>"
        + html.escape(r["interpretation"])
        + "</p>"
        + "".join(blocks)
        + "</main></body></html>",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["record", "verify"])
    cli.add_argument("bundle", type=Path)
    cli.add_argument("--inputs", type=Path, help="Directory of prepared inputs grouped by role")
    cli.add_argument("--expected-sha256")
    args = cli.parse_args()
    if args.command == "record":
        if args.inputs is None:
            cli.error("record requires --inputs")
        try:
            digest = record(args.inputs, args.bundle)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            cli.exit(1, f"invalid: {exc}\n")
        print(digest)
    else:
        if not args.expected_sha256:
            cli.error("verify requires an independently recorded --expected-sha256")
        digest = args.expected_sha256
    try:
        result = verify(args.bundle, digest)
        render(args.bundle, result)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.exit(1, f"invalid: {exc}\n")
    print(result["status"])
    raise SystemExit({"available": 0, "partial": 3, "invalid": 1}[result["status"]])
