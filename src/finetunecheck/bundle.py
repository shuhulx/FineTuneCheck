"""Independent stdlib verifier for the research-bundle.v1 interchange format."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROLES = ("baseline", "candidate")
DIFF_SCHEMA = "mergelens.precise.v1"
LEDGER_SCHEMA = "finetunecheck.saved-comparison.v1"
_HEX = re.compile(r"[0-9a-f]{64}")


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read(path: Path) -> tuple[dict, str]:
    with path.open("rb") as stream:
        data = stream.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("JSON input exceeds 64 MiB")
    content = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(content, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    # Reject nonstandard numbers, including 1e999, anywhere in an input.
    json.dumps(content, allow_nan=False)
    return content, hashlib.sha256(data).hexdigest()


def specification_digest(spec: dict) -> str:
    """Hash compact UTF-8 Python JSON, sorted keys, finite numbers, no trailing newline."""
    data = json.dumps(
        spec, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _object(doc: dict, key: str) -> dict:
    value = doc.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in field {key!r}")
    return value


def _schema(doc: dict, expected: str) -> None:
    if doc.get("schema_version") != expected:
        raise ValueError(f"Expected schema {expected!r}, got {doc.get('schema_version')!r}")


def _portable(value: Any) -> Any:
    """Reject locations and volatile information in the logical evaluation protocol."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k.lower() in {
                "timestamp",
                "created_at",
                "updated_at",
                "run_id",
                "execution_id",
                "source_path",
                "path",
                "output_path",
                "output_sha256",
                "source_sha256",
                "raw_output",
                "output",
                "outputs",
            } or k.lower().endswith(("_path", "_timestamp")):
                raise ValueError(
                    f"Protocol field {k!r} is operational metadata; supply a portable configuration identifier"
                )
            _portable(v)
    elif isinstance(value, list):
        for v in value:
            _portable(v)
    elif isinstance(value, str) and (
        value.startswith(("/", "./", "../", "~/", "file:", "\\\\"))
        or re.match(r"^[A-Za-z]:[\\/]", value)
    ):
        raise ValueError(
            "A study protocol contains a local path. Use a stable content identifier for that setting."
        )
    return value


def _evaluate(diff: dict, ledger: dict) -> tuple[dict, list[str]]:
    _schema(diff, DIFF_SCHEMA)
    _schema(ledger, LEDGER_SCHEMA)
    source_arms = _object(ledger, "arms")
    policy = _object(ledger, "spec")
    arm_settings = {}
    problems = []
    for role in ROLES:
        declared = _object(source_arms, role)
        if declared.get("role") != role:
            problems.append(f"{role}: behavioural role declaration disagrees with slot")
        if not _sha(declared.get("source_sha256")):
            problems.append(f"{role}: missing saved-log SHA-256")
        structural_arm = _object(diff, role)
        if structural_arm.get("role") != role:
            problems.append(f"{role}: structural role declaration disagrees with slot")
        structural = structural_arm.get("weight_content_sha256")
        behavioural = declared.get("weight_content_sha256")
        if _object(_object(policy, "arms"), role).get("weight_content_sha256") != behavioural:
            problems.append(
                f"{role}: behavioural binding differs from its comparison specification"
            )
        if not _sha(structural) or not _sha(behavioural):
            problems.append(f"{role}: missing or unsupported weight-content identity")
        elif structural != behavioural:
            problems.append(f"{role}: structural and behavioural weight-content identities differ")
        settings = dict(_object(declared, "settings"))
        # A model locator adds no independent identity to the declared tensor binding.
        settings.pop("model", None)
        arm_settings[role] = {
            "role": role,
            "weight_content_sha256": behavioural,
            "settings": settings,
            "format": declared.get("format"),
            "source_arm": declared.get("source_arm"),
        }
    # The effective per-arm settings above include the user's declared overrides.
    analysis = {k: v for k, v in policy.items() if k != "arms"}
    # Selected units are part of the design even when the roster was recovered
    # from the log rather than written in the input spec. Ignore observed outcomes.
    analysis["resolved_scorer"] = ledger.get("scorer")
    analysis["pairing_keys"] = ledger.get("pairing_keys")
    rows = ledger.get("ledger")
    if not isinstance(rows, list):
        raise ValueError("A behavioural report must include a record ledger")
    planned = [
        r["unit"] | {"cluster_id": r.get("cluster_id")} for r in rows if r.get("planned") is True
    ]
    analysis["resolved_roster"] = sorted(planned, key=specification_digest) if planned else None
    spec = _portable(
        {
            "schema_version": "finetunecheck.study-spec.v1",
            "structural_measurement": DIFF_SCHEMA,
            "behavioural_measurement": LEDGER_SCHEMA,
            "arms": arm_settings,
            "analysis": analysis,
        }
    )
    return spec, problems


BUNDLE_SCHEMA = "research-bundle.v1"
LOG_SCHEMA = "finetunecheck.native/2.0.0"


def _check_log(log: dict, ledger: dict, role: str) -> None:
    arm = ledger["arms"][role]
    if arm["format"] != "native" or arm["source_arm"] not in ("base", "ft"):
        raise ValueError("Bundle verification supports native evaluation logs with explicit roles")
    if log.get("result_schema_version") != "2.0.0":
        raise ValueError("Unsupported native evaluation log schema")
    side = arm["source_arm"]
    model_key = "base_model" if side == "base" else "finetuned_model"
    if log.get(model_key) != arm["settings"]["model"]:
        raise ValueError(f"{role} source model differs")
    seen = set()
    for row in ledger["ledger"]:
        record = row[role]
        if record is None:
            continue
        ref = record["source_ref"]
        if not isinstance(ref, str) or ref in seen:
            raise ValueError(f"{role} ambiguous record reference")
        seen.add(ref)
        tokens = ref.split("/")
        if (
            len(tokens) != 5
            or tokens[0]
            or tokens[1] != f"{side}_scores"
            or tokens[3] != "sample_verdicts"
            or not tokens[4].isascii()
            or not tokens[4].isdigit()
        ):
            raise ValueError(f"{role} invalid record reference")
        task = tokens[2].replace("~1", "/").replace("~0", "~")
        source = log[tokens[1]][task][tokens[3]][int(tokens[4])]
        if (
            row["unit"]["task"] != task
            or source["sample_id"] != row["unit"]["sample_id"]
            or source.get("details", {}).get("epoch", 1) != row["unit"]["epoch"]
            or source.get("details", {}).get("condition", "") != row["unit"]["condition"]
            or record["source_sha256"] != arm["source_sha256"]
            or source["score"] != record["score"]
            or source.get("model_output") != record["output"]
        ):
            raise ValueError(f"{role} source record differs at {ref}")
    task = arm["settings"]["task"]
    escaped = task.replace("~", "~0").replace("/", "~1")
    verdicts = log[side + "_scores"][task]["sample_verdicts"]
    expected = {
        f"/{side}_scores/{escaped}/sample_verdicts/{i}"
        for i, v in enumerate(verdicts)
        if (v.get("judge_type") or None) in (None, ledger["scorer"])
    }
    if seen != expected:
        raise ValueError(f"{role} required source records differ from ledger")


def verify_bundle(manifest: Path, expected_sha256: str) -> dict:
    """Verify local bounded JSON bytes and ordered bindings against an external trust anchor."""
    result: dict = {
        "schema_version": "research-bundle-verification.v1",
        "status": "invalid",
        "issues": [],
    }
    try:
        if not _sha(expected_sha256):
            raise ValueError("An independently recorded lowercase manifest SHA-256 is required")
        root = Path(manifest).resolve().parent
        doc, digest = _read(Path(manifest))
        if digest != expected_sha256:
            raise ValueError("Manifest SHA-256 mismatch")
        _schema(doc, BUNDLE_SCHEMA)
        spec = _object(doc, "specification")
        if specification_digest(spec) != doc["specification_sha256"]:
            raise ValueError("Immutable specification digest mismatch")
        entries = doc["artifacts"]
        schemas = {
            "structural": DIFF_SCHEMA,
            "behavioural": LEDGER_SCHEMA,
            "baseline_log": LOG_SCHEMA,
            "candidate_log": LOG_SCHEMA,
        }
        if (
            not isinstance(entries, list)
            or len(entries) != len(schemas)
            or {e["role"] for e in entries} != set(schemas)
        ):
            raise ValueError("Exactly one artifact per required role is required")
        inputs = {}
        digests = {}
        for entry in entries:
            role = entry["role"]
            location = Path(entry["location"])
            path = (root / location).resolve()
            if (
                location.is_absolute()
                or ".." in location.parts
                or not path.is_relative_to(root)
                or path == Path(manifest).resolve()
            ):
                raise ValueError(f"{role} location escapes the bundle or aliases the manifest")
            if entry["schema_version"] != schemas[role]:
                raise ValueError(f"{role} schema mismatch")
            try:
                data, sha = _read(path)
            except (ValueError, OSError) as exc:
                raise ValueError(f"{role} unavailable: {exc}") from exc
            if sha != entry["sha256"]:
                raise ValueError(f"{role} artifact SHA-256 mismatch")
            inputs[role], digests[role] = data, sha
        ledger = inputs["behavioural"]
        derived, problems = _evaluate(inputs["structural"], ledger)
        if problems or specification_digest(derived) != doc["specification_sha256"]:
            raise ValueError(f"Role or comparison specification mismatch: {problems}")
        for role in ROLES:
            if digests[f"{role}_log"] != ledger["arms"][role]["source_sha256"]:
                raise ValueError(f"{role} log digest mismatch")
            _check_log(inputs[f"{role}_log"], ledger, role)
        compatibility = ledger["compatibility"]["status"]
        if compatibility not in ("compatible", "unknown", "incompatible"):
            raise ValueError("Invalid comparison compatibility")
        result.update(
            status="verified",
            compatibility=compatibility,
            manifest_sha256=digest,
            specification_sha256=doc["specification_sha256"],
            artifact_sha256=digests,
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        AttributeError,
    ) as exc:
        result["issues"].append(str(exc))
    return result
