#!/usr/bin/env python3
"""Compare solver binaries by perf's counters.

  bench/measure.py count [--jobs 2] [--cap 200] PUZZLE,... BIN[:ENV=V,...] ...
      instructions and cycles at nice 19, and whether the count is the header's
  bench/measure.py time [--rounds 3] [--cap 60] PUZZLE,... BIN[:ENV=V,...] ...
      interleaved rounds on a core shielded for as long as they run: medians
  bench/measure.py rank [--jobs 2] BIN
      the finished corpus by cycles
  bench/measure.py far [--jobs 2] [--cap 60] BIN [PUZZLE,...]
      the puzzles past it: the count, or the share explored when stopped

PUZZLE is <category>/<name>, BIN a path. Ratios are to the first BIN.
"""
import argparse
import os
import re
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor

BENCH = os.path.dirname(os.path.abspath(__file__))
NONO = os.path.join(BENCH, "..", "..", "nonograms")
UNFINISHED = ("extreme", "insane", "partially_solved", "in_progress")


def run(variant, puzzle, cap, prefix=("nice", "-n", "19")):
    """The solver's output and its counters in units of 10^9."""
    binary, _, knobs = variant.partition(":")
    env = dict(os.environ, NONOGRAM_STATE_CACHE_YIELD="0")
    env.update(knob.split("=", 1) for knob in knobs.split(",") if knob)
    events = ("instructions:u", "cycles:u", "cycles:k", "cache-misses:u")
    cmd = [*prefix, "perf", "stat", "-x,", "-e", ",".join(events),
           "timeout", str(cap), binary, os.path.join(NONO, puzzle)]
    # A short run may end before perf gets the counters that others use as well.
    tries = 10
    while True:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        fields = [line.split(",") for line in r.stderr.splitlines()]
        value = {f[2]: int(f[0]) / 1e9 for f in fields if len(f) > 2 and f[0].isdigit()}
        if len(value) == len(events) and value[events[0]] > 0:
            return r.stdout, [value[e] for e in events]
        tries -= 1
        if tries == 0 or "<not counted>" not in r.stderr:
            raise SystemExit(f"{variant} on {puzzle}: {r.stderr.strip()[-300:]}")


def verdict(puzzle, out):
    found = re.search(r"Found ([\d,]+)", out)
    if not found:
        return "cap"
    with open(os.path.join(NONO, puzzle), encoding="utf-8") as f:
        want = re.search(r"n_solutions=(\d+)", f.read())
    return "ok" if want and found[1].replace(",", "") == want[1] else "BAD"


def count(args):
    first = {}
    pairs = [(p, b) for p in args.puzzles.split(",") for b in args.bins]
    with ThreadPoolExecutor(args.jobs) as pool:
        for (p, b), (out, v) in zip(pairs, pool.map(lambda j: run(j[1], j[0], args.cap), pairs)):
            base = first.setdefault(p, v[0])
            print(f"{p:24s} {b:40s} ins {v[0]:8.2f} {100 * v[0] / base - 100:+6.1f}%  cyc {v[1]:8.2f}  {verdict(p, out)}", flush=True)


def time(args):
    try:
        subprocess.run([os.path.join(BENCH, "shield.sh")], check=True, stdout=subprocess.DEVNULL)
        for p in args.puzzles.split(","):
            rounds = [[run(b, p, args.cap, [os.path.join(BENCH, "run.sh")])[1] for b in args.bins] for _ in range(args.rounds)]
            for i, b in enumerate(args.bins):
                ins, user, kernel, misses = (statistics.median(c) for c in zip(*(r[i] for r in rounds)))
                ratio = statistics.median((r[i][1] + r[i][2]) / (r[0][1] + r[0][2]) for r in rounds)
                print(f"{p:24s} {b:40s} cyc {user + kernel:7.2f} {100 * ratio - 100:+6.1f}%  ins {ins:7.2f}  miss {1000 * misses:6.1f}M", flush=True)
    finally:
        subprocess.run([os.path.join(BENCH, "unshield.sh")], check=False, stdout=subprocess.DEVNULL)


def names(finished):
    return [f"{c}/{n}" for c in sorted(os.listdir(NONO)) if (c not in UNFINISHED) == finished and os.path.isdir(os.path.join(NONO, c))
            for n in sorted(os.listdir(os.path.join(NONO, c)))]


def rank(args):
    puzzles = names(True)
    with ThreadPoolExecutor(args.jobs) as pool:
        counters = dict(zip(puzzles, pool.map(lambda p: run(args.bin, p, args.cap)[1], puzzles)))
    total = sum(v[1] for v in counters.values())
    print(f"{len(puzzles)} puzzles, instructions {sum(v[0] for v in counters.values()):.1f}G, cycles {total:.1f}G")
    for p, v in sorted(counters.items(), key=lambda x: -x[1][1])[:30]:
        print(f"{p:24s} ins {v[0]:7.2f}  cyc {v[1]:7.2f} {100 * v[1] / total:5.1f}%")


def far(args):
    puzzles = args.puzzles.split(",") if args.puzzles else names(False)
    with ThreadPoolExecutor(args.jobs) as pool:
        for p, (out, v) in zip(puzzles, pool.map(lambda p: run(args.bin, p, args.cap), puzzles)):
            end = re.search(r"Found.*|Stopped by signal.*", out)
            print(f"{p:26s} ins {v[0]:7.1f}  cyc {v[1]:7.1f}  {end[0] if end else 'killed'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ap.add_subparsers(required=True)
    for mode, cap in ((count, 200), (time, 60), (rank, 200), (far, 60)):
        sub = modes.add_parser(mode.__name__)
        sub.set_defaults(mode=mode)
        sub.add_argument("--cap", type=int, default=cap, help="seconds for one run")
        if mode is time:
            sub.add_argument("--rounds", type=int, default=3)
        else:
            sub.add_argument("--jobs", type=int, default=2)
        if mode in (count, time):
            sub.add_argument("puzzles")
            sub.add_argument("bins", nargs="+")
        else:
            sub.add_argument("bin")
        if mode is far:
            sub.add_argument("puzzles", nargs="?")
    args = ap.parse_args()
    args.mode(args)


if __name__ == "__main__":
    main()
