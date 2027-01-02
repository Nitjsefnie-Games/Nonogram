import argparse
import os
import signal
import time
import sys
from os import listdir
from os.path import isfile, join

from puzzle_io import load_clues, clues_error
from search import interrupt, solve, warm_up


def solve_folder(loc):
    start = time.time()
    for file in sorted(join(loc, f) for f in listdir(loc) if isfile(join(loc, f))):
        solve_file(file)
    print(f"\nAll from {loc}: {time.time() - start}\n")


def solve_file(location, number=-1):
    rows, cols = load_clues(location)
    error = clues_error(rows, cols)
    if error:
        print(f"Invalid clues: {location}: {error}")
        return -1
    start = time.time()
    i = 0
    for _ in solve(rows, cols):
        i += 1
        print(f"{i}", end=' ')
        if i == number:
            break
    print(f"{location}: {time.time() - start}, found {i} solutions")
    return i


def benchmark(rows, cols, runs=5, max_solutions=None):
    print(f"Benchmarking {runs} runs...")
    times = []
    counts = []
    pic = None
    for i in range(runs):
        start = time.perf_counter()
        count = 0
        for pic in solve(rows, cols):
            count += 1
            if max_solutions is not None and count >= max_solutions:
                break
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        counts.append(count)
        rate = count / elapsed if elapsed > 0 else 0
        print(f"  Run {i + 1}: {elapsed:.4f}s ({count:,} solutions, {rate:,.0f}/s)")

    avg = sum(times) / len(times)
    min_t = min(times)
    max_t = max(times)
    print(f"\nAverage: {avg:.4f}s")
    print(f"Min: {min_t:.4f}s, Max: {max_t:.4f}s")
    if counts and all(c == counts[0] for c in counts):
        print(f"Solutions: {counts[0]:,}")
    else:
        print(f"Solutions per run: {counts}")
    return pic


USAGE = """Usage: python solver.py <puzzle_file> [--benchmark] [--runs N] [--print] [--max N]

Puzzle file format:
  Row clues (one per line, space-separated numbers)
  ---
  Column clues (one per line, space-separated numbers)

Options:
  --benchmark  Run multiple times; reports time, solution count, rate
               (combine with --max N to cap each run)
  --runs N     Number of benchmark runs (default 5)
  --print      Print progress and grid during solving
  --max N      Stop after finding N solutions"""


def main():
    parser = argparse.ArgumentParser(add_help=False, usage=USAGE.partition("\n")[0].removeprefix("Usage: "))
    parser.add_argument("puzzle_file", nargs="?")
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--print", action="store_true", dest="print_progress")
    parser.add_argument("--max", type=int)
    args = parser.parse_args()
    if args.help or args.puzzle_file is None:
        print(USAGE)
        sys.exit(0 if args.help else 1)
    filename, print_progress, max_solutions = args.puzzle_file, args.print_progress, args.max

    try:
        rows, cols = load_clues(filename)
    except OSError as error:
        sys.exit(f"{filename}: {error.strerror}")
    except ValueError as error:
        sys.exit(f"{filename}: {error}")

    invalid = clues_error(rows, cols)
    if invalid:
        sys.exit(f"Invalid clues: {filename}: {invalid}")

    signal.signal(signal.SIGINT, interrupt)
    warm_up()
    if args.benchmark:
        pic = benchmark(rows, cols, args.runs, max_solutions=max_solutions)
    else:
        print(f"Puzzle size: {len(rows)} rows x {len(cols)} cols")
        print("Solving...")

        start = time.perf_counter()
        solution_count = 0
        print_count_threshold = 10
        print_count = 0
        stopped = False
        try:
            for pic in solve(rows, cols, print_progress=print_progress):
                solution_count += 1
                if print_progress:
                    elapsed = time.perf_counter() - start
                    rate = solution_count / elapsed if elapsed > 0 else 0
                    print(f"\n=== Solution {solution_count} found ({rate:,.0f}/s, elapsed {elapsed:.1f}s) ===")
                    print(pic)
                elif solution_count % print_count_threshold == 0:
                    elapsed = time.perf_counter() - start
                    rate = solution_count / elapsed if elapsed > 0 else 0
                    print(f"{solution_count:,} ({rate:,.0f}/s, {elapsed:.1f}s) ", end='', flush=True)
                    print_count_threshold = int(print_count_threshold * 1.1)
                    print_count += 1
                    if print_count == 10:
                        print()
                        print_count = 0
                if max_solutions is not None and solution_count >= max_solutions:
                    break
        except KeyboardInterrupt:
            stopped = True
        print()
        elapsed = time.perf_counter() - start

        print(f"\nTime: {elapsed:.4f}s")
        rate = solution_count / elapsed if elapsed > 0 else 0
        if stopped:
            print(f"Stopped after {solution_count:,} solution(s) ({rate:,.0f}/s), there may be more")
            sys.exit(130)
        print(f"Found {solution_count:,} solution(s) ({rate:,.0f}/s)")


if __name__ == "__main__":
    try:
        try:
            main()
        finally:
            sys.stdout.flush()
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        # The reader has gone; the flush at exit must not fail on the pipe again.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
