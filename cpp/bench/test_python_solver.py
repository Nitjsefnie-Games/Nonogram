"""The Python solver and its command line."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lines import states_pregen
from picture import Picture, SolveState
from search import solve_real


@pytest.mark.parametrize("solver", [[sys.executable, "solver.py"], ["cpp/solver"]], ids=["python", "cpp"])
def test_an_empty_file_is_not_a_solved_puzzle(tmp_path, solver):
    puzzle = tmp_path / "puzzle"
    puzzle.write_text("")
    run = subprocess.run([*solver, str(puzzle)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode != 0 and "Found" not in run.stdout, run.stdout


def test_progress_is_half_when_the_first_branch_is_done():
    """Two solutions, one in each branch of the only choice."""
    state = SolveState()
    clues = [states_pregen([1]) for _ in range(4)]
    seen = [state.progress for _ in solve_real(clues[:2], clues[2:], Picture(2, 2), state)]
    assert seen == [0.0, 50.0]


def test_help_prints_the_usage():
    run = subprocess.run([sys.executable, "solver.py", "--help"], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.stdout.startswith("Usage:"), run.stderr
