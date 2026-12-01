"""Reanalyse official saved ASVspoof 2021 LFCC-GMM scores without loading audio."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ARCHIVE_SHA256 = "e6eb0889404dc27d568a5a65fd7aeb9cf0538784664f0c3f2996eb9b1ea242b4"
KEYS = "keys/LA/CM/trial_metadata.txt"
SCORES = "keys/LA/CM/LFCC-GMM/score.txt"


def digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("ascii")).digest()


def prepare(archive: Path, output_dir: Path) -> None:
    with archive.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(65536), b""):
            sha.update(block)
    if sha.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected the documented ASVspoof 2021 LA full-key archive digest")
    with tarfile.open(archive, "r:gz") as tar:
        # Read data members in place. No archive contents are executed or extracted to disk.
        metadata = tar.extractfile(KEYS)
        if metadata is None:
            raise ValueError("Missing CM trial metadata")
        eligible = {"calibration": [], "heldout": []}
        for line in metadata:
            speaker, trial, _, _, _, label, _, subset = line.decode("ascii").split()
            if label not in {"bonafide", "spoof"}:
                raise ValueError(f"Unexpected label {label}")
            calibrate = digest(speaker)[0] % 2 == 0
            if (calibrate and subset == "progress") or (not calibrate and subset == "eval"):
                eligible["calibration" if calibrate else "heldout"].append((trial, speaker, label))
        selected = {
            role: sorted(rows, key=lambda row: digest(row[0]))[:128]
            for role, rows in eligible.items()
        }
        needed = {trial for rows in selected.values() for trial, _, _ in rows}
        raw_scores = tar.extractfile(SCORES)
        if raw_scores is None:
            raise ValueError("Missing official LFCC-GMM score file")
        by_id = {}
        for line in raw_scores:
            trial, score = line.decode("ascii").split()
            if trial in needed:
                if trial in by_id:
                    raise ValueError(f"Duplicate trial score {trial}")
                by_id[trial] = float(score)
    output_dir.mkdir(exist_ok=True, parents=True)
    for role, rows in selected.items():
        payload = {
            "schema_version": "ftcheck.monitor-scores/v1",
            "contract": {
                "monitor_id": "ASVspoof 2021 LA LFCC-GMM",
                "monitor_version": f"official LFCC-GMM score release {ARCHIVE_SHA256}",
                "score_transform": "published baseline score without additional normalization",
                "direction": "lower",
                "positive_label": "spoof",
                "negative_label": "bonafide",
                "id_namespace": "ASVspoof 2021 LA CM trials",
                "cluster_definition": "organizer speaker ID (metadata column 1)",
            },
            "label_provenance": f"ASVspoof consortium CM protocol {KEYS}, column 6, archive SHA-256 {ARCHIVE_SHA256}",
            "split_role": role,
            "split_id": f"asvspoof-la-{'progress-even' if role == 'calibration' else 'eval-odd'}-speaker-128",
            "sampling_design": "descriptive",
            "condition": {
                "track": "logical access",
                "organizer_subset": "progress" if role == "calibration" else "eval",
            },
            "records": [
                {
                    "sample_id": trial,
                    "cluster_id": speaker,
                    "score": by_id[trial],
                    "label": int(label == "spoof"),
                }
                for trial, speaker, label in rows
            ],
        }
        (output_dir / f"{role}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output_dir)
