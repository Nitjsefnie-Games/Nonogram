"""What README.md and CONTRIBUTING.md tell a reader to run, and the recorded baseline."""
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMANDS = [line for name in ("README.md", "CONTRIBUTING.md")
            for block in re.findall(r"```\n(.*?)```", (ROOT / name).read_text(), re.DOTALL)
            for line in block.splitlines()]


def test_the_puzzles_the_documentation_solves_exist():
    named = {word for line in COMMANDS if line.startswith("python solver.py")
             for word in shlex.split(line, comments=True) if word.startswith("nonograms/")}
    assert named and [puzzle for puzzle in sorted(named) if not (ROOT / puzzle).is_file()] == []


def test_the_documented_sum_of_times_runs():
    line = next(line for line in COMMANDS if line.startswith("python scripts/sum_times.py"))
    run = subprocess.run([sys.executable, *shlex.split(line, comments=True)[1:]], cwd=ROOT,
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr


def test_every_puzzle_of_the_baseline_is_in_the_corpus():
    """baseline.py passes over an entry whose puzzle has moved to another folder, and still reports a match."""
    ids = [json.loads(line)["id"] for line in (ROOT / "baseline.jsonl").read_text().splitlines()]
    assert [puzzle for puzzle in ids if not (ROOT / "nonograms" / puzzle).is_file()] == []
