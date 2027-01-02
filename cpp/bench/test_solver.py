"""The solver's CI checks, after `make -C cpp`; CI has no core for run.sh."""
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def passes(*cmd):
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode == 0


def test_gate():
    assert passes(sys.executable, "cpp/bench/harness.py", "gate", "--unshielded")


def test_gate_anytime():
    assert passes(sys.executable, "cpp/bench/harness.py", "gate-anytime", "--unshielded")


def test_count_mode_matches_enumeration():
    assert passes(sys.executable, "cpp/bench/count_test.py", "cpp/solver")


def test_count_with_a_state_table_that_overflows():
    env = {**os.environ, "NONOGRAM_STATE_CACHE_MB": "0"}  # 4096 entries
    for puzzle, count in ("trivial/35648", "2,378,430"), ("hard/30532", "2,241,231,360,000"):  # small counts, and some past 2^31
        run = subprocess.run(["cpp/solver", f"nonograms/{puzzle}"], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        assert f"Found {count} solution" in run.stdout


def test_count_with_a_tuned_order_of_lines():
    """Few states are met again there, so its sweeps swap lines."""
    run = subprocess.run(["cpp/solver", "nonograms/medium/18297"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "Found 3 solution" in run.stdout


def test_count_where_a_sweep_runs_on_before_the_estimates():
    """States are met again there, so the direction that won last gets more than its first nodes."""
    run = subprocess.run(["cpp/solver", "nonograms/hard/23210"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "Found 141,343,572 solution" in run.stdout


def test_the_search_does_not_depend_on_the_line_cache_budget():
    """What a capped count has found is the same with lines solved once or again and again."""
    found = set()
    for budget in "1", "4", "256":
        env = {**os.environ, "NONOGRAM_MAX_NODES": "150000", "NONOGRAM_LINE_CACHE_BUDGET_MB": budget}
        found.add(subprocess.run(["cpp/solver", "nonograms/hard/23210"], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.split("Found ")[1])
    assert len(found) == 1 and not found.pop().startswith("0 ")


def test_count_where_states_recur_elsewhere_on_the_board():
    """Half of the search is saved by counts of the same subproblem on other lines."""
    run = subprocess.run(["cpp/solver", "nonograms/easy_large/36950"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "Found 3,399,038 solution" in run.stdout


def test_count_where_states_are_mirror_images_of_others():
    """The cap ends the count of a board that is its own mirror image unless such states are counted once."""
    env = {**os.environ, "NONOGRAM_MAX_NODES": "60000"}  # takes some 46,000 nodes, or 81,000
    run = subprocess.run(["cpp/solver", "nonograms/easy_medium/8424"], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert "Found 101,738 solution" in run.stdout


def test_count_line_by_line():
    """Small regions of boards too wide for a word, one of 12 million fillings."""
    for puzzle, count in ("easy_large/30713", "14,937"), ("hard/3867", "63,502,007,481"):
        run = subprocess.run(["cpp/solver", f"nonograms/{puzzle}"], cwd=ROOT, capture_output=True, text=True, check=True)
        assert f"Found {count} solution" in run.stdout


def test_node_cap_ends_a_count_line_by_line(tmp_path):
    """Of all 16! orders the first count, begun after 100 nodes of a sweep, is that of the 15! with one cell known."""
    ones = "1\n" * 16
    (tmp_path / "puzzle").write_text(f"{ones}---\n{ones}")

    def found(cap):
        env = {**os.environ, "NONOGRAM_MAX_NODES": cap}
        run = subprocess.run(["cpp/solver", str(tmp_path / "puzzle")], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        return int(re.findall(r"Found ([\d,]+) solution", run.stdout)[0].replace(",", ""))

    assert found("110") < math.factorial(15)
    assert found("100000") == math.factorial(16)


def clues(grid):
    lines = ["".join("x" if full else " " for full in line).split() for line in grid]
    return "\n".join(" ".join(str(len(run)) for run in line) or "0" for line in lines)


def test_parts_that_share_lines_multiply(tmp_path):
    """Nine small puzzles between full lines: each line has choices in three of them."""
    def solve(grid):
        (tmp_path / "puzzle").write_text(f"{clues(grid)}\n---\n{clues(zip(*grid))}\n")
        env = {**os.environ, "NONOGRAM_MAX_NODES": "20000"}  # counted as one region it takes more
        run = subprocess.run(["cpp/solver", str(tmp_path / "puzzle")], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        return int(run.stdout.split("Found ")[1].split()[0].replace(",", ""))

    size, step = 7, 12
    for seed in range(3):
        places = [random.Random(9 * seed + i).sample(range(size), size) for i in range(9)]
        puzzles = [set(enumerate(place)) | {(i % size, min(place[i % size] + 1, size - 1))} for i, place in enumerate(places)]
        board = [[r % step in (8, 9, 10) or c % step in (8, 9, 10) for c in range(3 * step - 5)] for r in range(3 * step - 5)]
        product = 1
        for i, full in enumerate(puzzles):
            product *= solve([[(r, c) in full for c in range(size)] for r in range(size)])
            for r, c in full:
                board[i // 3 * step + r][i % 3 * step + c] = True
        assert solve(board) == product


def test_clue_numbers(tmp_path):
    """A sign, leading zeros and any blank between are read; what is no number is refused."""
    puzzle = tmp_path / "puzzle"
    for line, found in ("+1\t0000000001 ", True), ("1  1", True), ("1a 1", False), ("1 99999999999", False), ("1 +", False):
        puzzle.write_text(f"{line}\n---\n1\n0\n1\n")
        run = subprocess.run(["cpp/solver", str(puzzle)], cwd=ROOT, capture_output=True, text=True, check=False)
        assert ("Found 1 solution" in run.stdout, "invalid integer token" in run.stderr) == (found, not found)


@pytest.mark.parametrize("option, value", [
    ("--max", "1e6"), ("--max", "1,000"), ("--max", ""), ("--max", "99999999999999999999"), ("--max", "-1"), ("--print-every", "1e6"), ("--print-every", "0"),
    ("--threads", "257"), ("--balance", "6,5"), ("--balance", "nan"), ("--estimate", "1e3")])
def test_a_value_is_read_whole_or_refused(option, value):
    run = subprocess.run(["cpp/solver", "nonograms/trivial/1", option, value], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 1 and run.stdout == "" and option in run.stderr and f"'{value}'" in run.stderr


def test_help_names_every_option():
    usage = subprocess.run(["cpp/solver", "--help"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    options = set(re.findall(r'"(--[a-z-]+)"', (ROOT / "cpp/main.cpp").read_text())) - {"--help"}
    assert options and sorted(option for option in options if f"\n  {option} " not in usage) == []


@pytest.mark.parametrize("options, says", [(["--max", "20"], False), ([], True), (["--max", "20", "--print"], True)])
def test_print_every_reports_or_says_why_not(options, says):
    run = subprocess.run(["cpp/solver", "nonograms/trivial/35648", "--print-every", "10", *options], cwd=ROOT, capture_output=True, text=True, check=True)
    assert ("10 (" in run.stdout and "20 (" in run.stdout, "--print-every" in run.stderr) == (not says, says)


@pytest.mark.parametrize("puzzle, options, estimates", [
    ("trivial/1", ["--print"], False), ("trivial/1", ["--max", "2"], False), ("trivial/11399", ["--anytime"], False),
    ("trivial/35648", ["--max", "1"], False), ("trivial/35648", ["--max", "1000"], True)])
def test_only_a_search_cut_short_estimates_the_rest(puzzle, options, estimates):
    run = subprocess.run(["cpp/solver", f"nonograms/{puzzle}", *options], cwd=ROOT, capture_output=True, text=True, check=True)
    assert ("Explored" in run.stdout) == estimates and "inf" not in run.stdout, run.stdout


@pytest.mark.parametrize("puzzle, says", [("1\n---\n1\n", "Found 1 solution"), ("1\n1\n---\n1\n1\n", "Stopped by signal")])
def test_a_count_that_is_complete_is_printed_after_a_stop(tmp_path, puzzle, says):
    """Told to stop before it has read the puzzle, the solver still gets through one without a branch."""
    os.mkfifo(tmp_path / "puzzle")
    with subprocess.Popen(["cpp/solver", str(tmp_path / "puzzle")], cwd=ROOT, stdout=subprocess.PIPE, text=True) as run:
        with open(tmp_path / "puzzle", "w", encoding="ascii") as clue_file:  # opens once the solver does
            run.terminate()
            clue_file.write(puzzle)
        out = run.communicate()[0]
    assert says in out and ("Found" in out) != ("Stopped" in out)


def test_a_count_line_by_line_stops_soon_after_it_is_told_to():
    def cpu_seconds(pid):
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")

    with subprocess.Popen(["cpp/solver", "nonograms/partially_solved/38828"], cwd=ROOT, stdout=subprocess.PIPE, text=True) as run:
        while cpu_seconds(run.pid) < 2:
            time.sleep(0.05)
        run.terminate()
        told = cpu_seconds(run.pid)
        while run.poll() is None and cpu_seconds(run.pid) < told + 2:
            time.sleep(0.05)
        stopped = run.poll() is not None
        run.kill()
        out = run.communicate()[0]
    assert stopped and "Stopped by signal" in out


def test_threads_count_the_same(tmp_path):
    """On threads the tree is another each time. ThreadSanitizer exits with 66 on a race."""
    binary = str(tmp_path / "solver")
    sources = [f"cpp/{name}.cpp" for name in ("main", "lines", "picture", "puzzle_io", "search")]
    assert passes("g++", "-O1", "-fsanitize=thread", "-march=native", "-std=c++17", *sources, "-o", binary)
    for puzzle, count, megabytes in (("trivial/35648", "2,378,430", "0"), ("hard/30532", "2,241,231,360,000", "0"), ("hard/30532", "2,241,231,360,000", "512")):
        env = {**os.environ, "NONOGRAM_STATE_CACHE_MB": megabytes}
        run = subprocess.run([binary, f"nonograms/{puzzle}", "--threads", "4"], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr
        assert f"Found {count} solution" in run.stdout


def test_sweeps_that_take_some_lines_across_first(tmp_path):
    binary = str(tmp_path / "solver-stats")
    sources = [f"cpp/{name}.cpp" for name in ("main", "lines", "picture", "puzzle_io", "search")]
    assert passes("g++", "-O1", "-march=native", "-std=c++17", "-DNONOGRAM_STATS", *sources, "-o", binary)
    for puzzle, count, way in (("trivial/35648", "2,378,430", "0/3/0"), ("trivial/35648", "2,378,430", "2/6/1"),
                               ("hard/30532", "2,241,231,360,000", "1/9/1"), ("hard/30532", "2,241,231,360,000", "3/4/0")):
        env = {**os.environ, "NONOGRAM_SWEEP_WAY": way}
        run = subprocess.run([binary, f"nonograms/{puzzle}"], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        assert f"Found {count} solution" in run.stdout


def test_block_solver(tmp_path):
    binary = str(tmp_path / "blocks_test")
    assert passes("g++", "-O2", "-march=native", "-std=c++17", "cpp/bench/blocks_test.cpp", "-o", binary)
    assert passes(binary)


def test_sweep_odds(tmp_path):
    binary = str(tmp_path / "odds_test")
    assert passes("g++", "-O2", "-std=c++17", "cpp/bench/odds_test.cpp", "-o", binary)
    assert passes(binary)


def test_layer_count(tmp_path):
    binary = str(tmp_path / "layers_test")
    assert passes("g++", "-O2", "-march=native", "-std=c++17", "cpp/bench/layers_test.cpp", "-o", binary)
    assert passes(binary)


def test_probe_order(tmp_path):
    binary = str(tmp_path / "probe_order_test")
    assert passes("g++", "-O2", "-std=c++17", "cpp/bench/probe_order_test.cpp", "-o", binary)
    assert passes(binary)


def test_measure_runs_again_what_perf_did_not_count(tmp_path):
    """The first run comes back as a short one does while others use the counters."""
    perf = tmp_path / "perf"
    perf.write_text(f"""#!/bin/sh
if [ -e {tmp_path}/ran ]; then n=3000000000 c=2000000000; else n=0 c='<not counted>'; fi
touch {tmp_path}/ran
echo 'Found 1 solution(s)'
printf '%s,,%s,1,100.00,,\\n' "$n" instructions:u "$c" cycles:u "$c" cycles:k "$c" cache-misses:u >&2
""")
    perf.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    run = subprocess.run([sys.executable, "cpp/bench/measure.py", "count", "trivial/1", "cpp/solver"],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert "ins     3.00" in run.stdout and "cyc     2.00" in run.stdout, run.stdout + run.stderr


def test_start_order():
    """The functions a run comes to, by first use, and none that it does not, then the variables, those it changes first."""
    run = subprocess.run([sys.executable, "cpp/bench/start_order.py", "cpp/solver", "nonograms/trivial/1", "nonograms/easy_large/36917"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    order = run.stdout.split()
    assert order.index("_start") < order.index("main") < order.index("exit") < order.index("main_arena") < order.index("__pthread_keys")
    assert "abort" not in order


def test_env_knobs():
    assert passes("bash", "cpp/bench/test_env.sh")


def test_shield_and_unshield():
    assert passes("bash", "cpp/bench/test_shield.sh")
