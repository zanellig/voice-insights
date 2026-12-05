"""Fail when a tracked Python file is longer than `[tool.file-length]` in pyproject.toml allows.

A long file usually hides more than one decision; split it by decision. Files over the limit
today are listed in `allow`, which only shrinks: an entry whose file now fits fails too.

Run from the repository root: `uv run python scripts/check_file_length.py`.
"""

import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    with (ROOT / "pyproject.toml").open("rb") as file:
        pyproject = tomllib.load(file)
    config = cast(dict[str, Any], pyproject["tool"]["file-length"])
    limit = cast(int, config["max-lines"])
    excluded = tuple(cast(list[str], config["exclude"]))
    allowed = cast(dict[str, str], config["allow"])

    tracked = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    lengths = {
        path: len((ROOT / path).read_text(encoding="utf-8").splitlines())
        for path in tracked
        if not path.startswith(excluded)
    }

    problems = [
        f"{path}: {lines} lines, over the {limit}-line limit. Split it by the decisions it "
        "hides, or add it to [tool.file-length] allow in pyproject.toml with a reason."
        for path, lines in sorted(lengths.items())
        if lines > limit and path not in allowed
    ] + [
        f"{path}: listed in [tool.file-length] allow but no longer over {limit} lines; "
        "remove the entry."
        for path in sorted(allowed)
        if lengths.get(path, 0) <= limit
    ]
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
