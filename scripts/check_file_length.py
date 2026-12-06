"""Fail when a tracked Python file is longer than MAX_LINES.

A long file usually hides more than one decision; split it by decision.

Run from the repository root: `uv run python scripts/check_file_length.py`.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LINES = 500


def main() -> int:
    tracked = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    problems = [
        f"{path}: {lines} lines, over the {MAX_LINES}-line limit. "
        "Split it by the decisions it hides."
        for path in tracked
        if (lines := len((ROOT / path).read_text(encoding="utf-8").splitlines()))
        > MAX_LINES
    ]
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
