"""The solver's CI checks, after `make -C cpp`; CI has no core for run.sh."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def passes(*cmd):
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode == 0


def test_gate():
    assert passes(sys.executable, "cpp/bench/harness.py", "gate", "--unshielded")


def test_gate_anytime():
    assert passes(sys.executable, "cpp/bench/harness.py", "gate-anytime", "--unshielded")


def test_count_mode_matches_enumeration():
    assert passes(sys.executable, "cpp/bench/count_test.py", "cpp/solver")


def test_block_solver(tmp_path):
    binary = str(tmp_path / "blocks_test")
    assert passes("g++", "-O2", "-march=native", "-std=c++17", "cpp/bench/blocks_test.cpp", "-o", binary)
    assert passes(binary)


def test_env_knobs():
    assert passes("bash", "cpp/bench/test_env.sh")


def test_shield_and_unshield():
    assert passes("bash", "cpp/bench/test_shield.sh")
