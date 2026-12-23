"""Reject data-bearing paths and non-text files in the tracked public tree."""

import sys
from pathlib import Path

rejected = []
for line in sys.stdin:
    path = Path(line.rstrip("\n"))
    if (
        any(
            p in {"data", "artifacts", ".env", ".venv"} or p.startswith(".env.")
            for p in path.parts
        )
        or path.suffix.lower()
        in {
            ".csv",
            ".zip",
            ".tar",
            ".gz",
            ".sqlite",
            ".sqlite3",
            ".db",
            ".npz",
            ".parquet",
        }
        or path.is_symlink()
    ):
        rejected.append(str(path))
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        rejected.append(str(path))
        continue
    if "\x00" in text:
        rejected.append(str(path))
if rejected:
    raise SystemExit("Non-public or binary tracked paths: " + ", ".join(rejected))
print("Public-tree text and dataset-path guard passed.")
