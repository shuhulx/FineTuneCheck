"""Build a tiny synthetic cross-package study using both installed CLIs."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def main(output: Path, mergelens: str, ftcheck: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fixtures = Path(__file__).resolve().parents[1] / "saved" / "fixtures"
    samples = fixtures / "native.json"
    for name, weights in (("base", [1.0, 0.0]), ("candidate", [1.0, 1e-10])):
        save_file(
            {"example.weight": np.array(weights, dtype=np.float64)}, output / f"{name}.safetensors"
        )

    def run(*args):
        subprocess.run(args, cwd=output, check=True)

    run(
        mergelens,
        "compare",
        "base.safetensors",
        "candidate.safetensors",
        "--precise",
        "--chunk-elements",
        "1",
        "--json",
        "weights.json",
        "--report",
        "weights.html",
    )
    diff = json.loads((output / "weights.json").read_text())
    spec = json.loads((fixtures / "native-spec.json").read_text())
    # This synthetic association is part of the fixture's construction.
    spec["arms"] = {
        role: {"weight_content_sha256": diff[role]["weight_content_sha256"]}
        for role in ("baseline", "candidate")
    }
    (output / "study-input.json").write_text(json.dumps(spec, indent=2) + "\n")
    run(
        ftcheck,
        "compare-saved",
        str(samples),
        str(samples),
        "--spec",
        "study-input.json",
        "--json-out",
        "evaluation.json",
        "--html-out",
        "evaluation.html",
    )
    run(
        ftcheck, "study", "record", "weights.json", "evaluation.json", "--manifest", "manifest.json"
    )
    run(
        ftcheck,
        "study",
        "link",
        "manifest.json",
        "--json-out",
        "linked.json",
        "--html-out",
        "linked.html",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mergelens", default="mergelens")
    parser.add_argument("--ftcheck", default="ftcheck")
    args = parser.parse_args()
    main(args.output, args.mergelens, args.ftcheck)
