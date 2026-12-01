"""Reject generated caches and private build files in distribution archives."""

import sys
import tarfile
import zipfile
from pathlib import Path

for archive in Path(sys.argv[1]).iterdir():
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            names = wheel.namelist()
    elif archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as sdist:
            names = sdist.getnames()
    else:
        continue
    for name in names:
        parts = Path(name).parts
        if any(
            p
            in {
                ".hypothesis",
                ".coverage",
                ".pytest_cache",
                ".ruff_cache",
                ".git",
                "__pycache__",
                ".env",
            }
            for p in parts
        ) or name.endswith(".pyc"):
            raise SystemExit(f"Unexpected distribution entry {name}")
