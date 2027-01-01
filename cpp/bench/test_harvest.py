"""The webpbn harvester (categorize.py, webpbn.py), with the network replaced."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import categorize
import webpbn


def export(rows, columns):
    """A webpbn export of a black-and-white puzzle; a clue is a list of counts."""
    def clues(kind, lines):
        return f'<clues type="{kind}">' + "".join(
            "<line>" + "".join(f"<count>{n}</count>" for n in line) + "</line>" for line in lines) + "</clues>"
    return ('<puzzleset><puzzle type="grid" defaultcolor="black">'
            '<color name="white" char=".">fff</color><color name="black" char="X">000</color>'
            + clues("columns", columns) + clues("rows", rows) + "</puzzle></puzzleset>")


def test_a_puzzle_with_blotted_clues_is_not_taken():
    """webpbn exports a clue number it hides as 0."""
    assert webpbn.parse_clues(export([[1], [2]], [[2], [1]])) is not None
    assert webpbn.parse_clues(export([[2], [1, 0], [2, 2], [1, 0], [0, 2]], [[4], [0, 0], [1], [4], [1, 0]])) is None


def test_no_puzzle_of_the_corpus_has_blotted_clues():
    blotted = [str(path.relative_to(ROOT)) for path in sorted((ROOT / "nonograms").glob("*/*"))
               if any("0" in clue.split() and len(clue.split()) > 1
                      for clue in path.read_text().splitlines() if not clue.startswith("#"))]
    assert blotted == []


def answer(status, text):
    response = requests.Response()
    response.status_code = status
    response._content = text.encode()  # pylint: disable=protected-access
    return response


def harvest(monkeypatch, tmp_path, post):
    """Run categorize.py in tmp_path, whose last puzzle found is 100; returns the one recorded after it."""
    monkeypatch.chdir(tmp_path)
    Path("webpbn_progress.txt").write_text("100")
    monkeypatch.setattr(webpbn.requests, "post", post)
    monkeypatch.setattr(sys, "argv", ["categorize.py", "--max-not-found", "3"])
    try:
        categorize.main()
    except SystemExit as stopped:
        assert stopped.code
    return Path("webpbn_progress.txt").read_text()


@pytest.mark.parametrize("failure", ["no connection", "503"])
def test_puzzles_are_not_passed_over_while_webpbn_is_unreachable(monkeypatch, tmp_path, failure):
    def post(*_args, **_kwargs):
        if failure == "503":
            return answer(503, "<html><body>Service Unavailable")
        raise requests.ConnectionError("Name or service not known")
    assert harvest(monkeypatch, tmp_path, post) == "100"


def test_puzzles_published_after_a_harvest_are_asked_for_by_the_next(monkeypatch, tmp_path):
    """The harvest stops after the last puzzle of the site, on ids that will be given to later ones."""
    def post(_url, data, **_kwargs):
        return answer(200, export([[1]], [[1]]) if data["id"] == 101 else "webpbn: puzzle does not exist")
    assert harvest(monkeypatch, tmp_path, post) == "101"


def test_a_slow_puzzle_is_left_at_the_timeout(tmp_path):
    """12! solutions, hours of work for the Python solver."""
    one = [[1]] * 12
    (tmp_path / "webpbn_progress.txt").write_text("100")
    script = (f"import sys; sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'cpp/bench')!r}]\n"
              "import categorize, test_harvest, webpbn\n"
              f"webpbn.requests.post = lambda *a, **k: test_harvest.answer(200, test_harvest.export({one}, {one}))\n"
              "sys.argv = ['categorize.py', '--max-puzzles', '1', '--timeout', '1']\n"
              "categorize.main()\n")
    run = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, timeout=60, capture_output=True, text=True)
    assert "timeout (>1.0s) with solutions" in run.stdout
    assert (tmp_path / "nonograms/partially_solved/101").is_file()


@pytest.mark.parametrize("external", [False, True])
def test_a_rebench_goes_on_after_a_slow_puzzle(monkeypatch, tmp_path, capsys, external):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "new").mkdir()
    slow = tmp_path / "new" / "1"
    slow.write_text("1\n" * 12 + "---\n" + "1\n" * 12)
    (tmp_path / "new" / "2").write_text("1\n---\n1\n")
    solver = tmp_path / "solver"
    solver.write_text("#!/bin/sh\ncase $1 in */1) exec sleep 60;; esac\n"
                      "echo 'Time: 0.1s'; echo 'Found 1 solution(s)'; echo 'Strategy: basic'\n")
    solver.chmod(0o755)
    before = slow.read_text()
    categorize.rebench_folder("new", set(), solver_cmd=str(solver) if external else None, timeout_s=0.5)
    assert "new/1: timeout (>0.5s)" in capsys.readouterr().out
    assert slow.read_text() == before
    assert (tmp_path / "nonograms/trivial/2").is_file()


def test_the_first_puzzle_is_not_timed_with_the_compiler(tmp_path):
    """numba compiles the line kernels at the first puzzle after an install, which takes several seconds."""
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "1").write_text("1\n1\n---\n2\n0\n")
    subprocess.run([sys.executable, str(ROOT / "categorize.py"), "--rebench", "new"],
                   cwd=tmp_path, env={**os.environ, "NUMBA_CACHE_DIR": str(tmp_path / "cache")}, check=True)
    filed, = tmp_path.glob("nonograms/*/1")
    seconds = categorize.previous_solve_time(filed)
    assert seconds is not None and seconds < 1, filed.parent.name
