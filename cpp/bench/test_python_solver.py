"""The Python solver and its command line, and what the C++ solver shares of it."""
import os
import re
import signal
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


@pytest.mark.parametrize("solver", [[sys.executable, "solver.py"], ["cpp/solver"]], ids=["python", "cpp"])
@pytest.mark.parametrize("text, error", [
    (None, "No such file or directory"), ("", "Is a directory"), ("1\n1,1\n---\n1\n0\n1\n", "line 2: "),
    ("1\n0\n2 2\n---\n1\n2\n1\n1\n", "row 3 (2 2) does not fit in 4 cells"), ("1\n---\n1\n1\n", "the rows fill 1 cells, the columns 2"),
    ("1\n1\n", "expected row clues, a line '---' and column clues"),
], ids=["missing", "directory", "commas", "misfit", "sums", "no separator"])
def test_an_unusable_puzzle_ends_in_one_line_that_says_why(tmp_path, solver, text, error):
    puzzle = tmp_path / "puzzle"
    if text:
        puzzle.write_text(text)
    elif text is not None:
        puzzle.mkdir()
    run = subprocess.run([*solver, str(puzzle)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 1 and run.stdout == "" and run.stderr.count("\n") == 1
    assert f"{puzzle}: {error}" in run.stderr


def test_progress_is_half_when_the_first_branch_is_done():
    """Two solutions, one in each branch of the only choice."""
    state = SolveState()
    clues = [states_pregen([1]) for _ in range(4)]
    seen = [state.progress for _ in solve_real(clues[:2], clues[2:], Picture(2, 2), state)]
    assert seen == [0.0, 50.0]


@pytest.mark.parametrize("option", ["--help", "-h"])
@pytest.mark.parametrize("solver", [[sys.executable, "solver.py"], ["cpp/solver"]], ids=["python", "cpp"])
def test_help_prints_the_usage(solver, option):
    run = subprocess.run([*solver, option], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 0 and run.stdout.startswith("Usage:"), run.stderr


@pytest.fixture(name="two_ways")
def fixture_two_ways(tmp_path):
    """A 2x2 puzzle with two solutions."""
    puzzle = tmp_path / "puzzle"
    puzzle.write_text("1\n1\n---\n1\n1\n")
    return str(puzzle)


@pytest.mark.parametrize("options, found", [([], 2), (["--max", "1"], 1), (["--print"], 2)])
def test_options_may_stand_before_the_file(two_ways, options, found):
    run = subprocess.run([sys.executable, "solver.py", *options, two_ways], cwd=ROOT, capture_output=True, text=True, check=True)
    assert f"Found {found} solution(s)" in run.stdout
    assert ("#.\n.#" in run.stdout and ".#\n#." in run.stdout) == ("--print" in options)


def test_benchmark_solves_as_often_as_asked(two_ways):
    run = subprocess.run([sys.executable, "solver.py", two_ways, "--benchmark", "--runs", "3"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "Run 3:" in run.stdout and "Run 4:" not in run.stdout and "Solutions: 2\n" in run.stdout


def test_the_first_run_of_a_benchmark_is_a_solve_like_the_others():
    """The kernels are on disk after the first start, so the second only loads them."""
    command = [sys.executable, "solver.py", "nonograms/trivial/1", "--benchmark"]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    run = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    first, *others = [float(seconds) for seconds in re.findall(r"Run \d+: ([\d.]+)s", run.stdout)]
    assert first < 0.05 + 10 * min(others), run.stdout


def test_an_interrupted_count_says_what_it_found():
    with subprocess.Popen([sys.executable, "-u", "solver.py", "nonograms/trivial/35648"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as run:
        seen = ""
        assert run.stdout is not None
        while not seen.endswith("10 ("):
            seen += run.stdout.read(1)
        run.send_signal(signal.SIGINT)
        out, err = run.communicate()
    assert err == "" and run.returncode == 130 and "Found" not in out
    stopped = re.search(r"^Stopped after ([\d,]+) solution\(s\)", out, re.MULTILINE)
    assert stopped is not None and int(stopped[1].replace(",", "")) >= 10


# Runs solver.py and sends it SIGINT at the given call of a function numba's compiled code makes.
INTERRUPTED_IN_NUMBA = """
import runpy, signal, sys
left = int(sys.argv.pop(1))
def watch(frame, event, _):
    global left
    if event == "call" and frame.f_code.co_name == "_numba_unpickle":
        left -= 1
        if left == 0:
            sys.setprofile(None)
            signal.raise_signal(signal.SIGINT)
sys.argv.pop(0)
sys.path.insert(0, ".")
sys.setprofile(watch)
runpy.run_path("solver.py", run_name="__main__")
"""


@pytest.mark.parametrize("options", [[], ["--benchmark"]], ids=["count", "benchmark"])
@pytest.mark.parametrize("call", [1, 50, 5000])
def test_an_interrupt_inside_a_kernel_ends_the_solver_quietly(call, options):
    """The first call is in warm_up()."""
    command = [sys.executable, "-c", INTERRUPTED_IN_NUMBA, str(call), "solver.py", "nonograms/trivial/35648", *options]
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.stderr == "" and run.returncode == 130 and "Found" not in run.stdout
    assert ("Stopped after" in run.stdout) == (call > 1 and not options)


@pytest.mark.parametrize("options", [["--print"], ["--help"]])
def test_a_reader_that_has_seen_enough_ends_the_solver_quietly(two_ways, options):
    """`solver.py puzzle --print | head`"""
    read, write = os.pipe()
    os.close(read)
    run = subprocess.run([sys.executable, "solver.py", two_ways, *options], cwd=ROOT, stdout=write, stderr=subprocess.PIPE, text=True, check=False)
    os.close(write)
    assert run.stderr == ""
