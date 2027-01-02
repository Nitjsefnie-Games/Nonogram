# Nonogram

Two solvers of black-and-white nonograms (a.k.a. picross / griddlers), one in
Python and a faster one in C++, plus a harvester that pulls puzzles from
[webpbn.com](https://webpbn.com) and categorizes them by difficulty and the
strategy needed to solve them.

```
$ cpp/solver nonograms/trivial/1 --print
Puzzle size: 10 rows x 5 cols
Solving...

=== Solution 1 found (29,440/s, elapsed 0.0s) ===
.##..
.##.#
..#.#
.###.
#.#..
#.#..
..##.
.#.#.
.#.##
##...
```

Both run forward/backward DP over each line, fall back to two-valued probing
(contradiction search) when local constraint propagation stalls, and finally to
depth-first backtracking. The Python solver's hot path is JIT-compiled with
[numba](https://numba.pydata.org/).

## Layout

```
.
├── lines.py              # line DP kernels (numba) + EMPTY/FULL/UNKNOWN
├── picture.py            # Picture grid, SolveState, SolveStrategy
├── search.py             # solve loop, contradiction probing, backtrack
├── puzzle_io.py          # puzzle-file parser + clue validation
├── webpbn.py             # webpbn.com fetcher (library + CLI)
├── solver.py             # CLI: solve a single puzzle file
├── cpp/                  # the C++ solver, its tests and its benchmarks
├── categorize.py         # CLI: harvest webpbn → solve → categorize
├── webpbn_progress.txt   # ID of the last puzzle `categorize.py` found
└── nonograms/            # categorized puzzle corpus
    ├── trivial/<id>          # strategy stored in `# strategy=...` header
    ├── easy_small/<id>
    ├── easy_medium/<id>
    ├── easy_large/<id>
    ├── medium/<id>
    ├── hard/<id>
    ├── extreme/<id>
    ├── insane/<id>
    └── partially_solved/
```

Module dependencies (top-down, no cycles):

```
categorize.py     solver.py
        │             │
        └─→ search.py ←┘
            │   │
            │   └─→ picture.py ──→ lines.py
            │                         ↑
            └────────────→ puzzle_io.py
        ↓
    webpbn.py
```

Each puzzle file is plain text:

```
# <optional comment, e.g. solve time in seconds>
2
1 1
3
2
---
2
1 1
1 2
1 1
```

Row clues come first, then `---`, then column clues. Empty lines = empty
clue (`0`). Lines starting with `#` are ignored. This one's solution:

```
.##.
#..#
###.
..##
```

## Install

A clone takes about 70 MiB, most of it the puzzles.

The C++ solver needs `make` and g++, and nothing at run time. It is linked
statically: Fedora has the static libraries in packages of their own
(`dnf install gcc-c++ make glibc-static libstdc++-static`).

```
make -C cpp
```

The Python solver and the harvester require Python 3.14+ and about 280 MiB of
packages, here in a virtual environment:

```
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Solve a single puzzle

Without `--print` a solver says only how many solutions there are.

```
cpp/solver nonograms/trivial/1 --print
cpp/solver path/to/puzzle                        # count all solutions
cpp/solver path/to/puzzle --max 1 --print        # stop after the first solution
cpp/solver path/to/puzzle --threads 4            # count a long puzzle on four threads
cpp/solver --help                                # every option
```

```
python solver.py nonograms/trivial/1 --print     # stream progress + grids
python solver.py path/to/puzzle                  # count all solutions
python solver.py path/to/puzzle --max 1          # stop after the first solution
python solver.py path/to/puzzle --benchmark      # time five full solves
python solver.py path/to/puzzle --benchmark --runs 10
```

By default both count **all** solutions, and the time printed is that of the
whole count; `--max N` stops after the Nth solution. In a grid `.` is
empty and `#` filled; the Python solver's `--print` also shows it filling in, with
`?` for unknown.

## Fetch from webpbn

Pull a single black-and-white puzzle by ID:

```
python webpbn.py 1                       # print clues to stdout
python webpbn.py 1 -o nonograms/foo      # save to file
```

## Harvest from webpbn

`categorize.py` walks puzzle IDs on webpbn.com, downloads each one, solves it,
and files it under `nonograms/<difficulty>/<id>`.

```
python categorize.py                       # resume from webpbn_progress.txt
python categorize.py --start 1             # start over
python categorize.py --max-puzzles 100     # cap this run
python categorize.py --max-not-found 50    # stop after N consecutive misses
python categorize.py --timeout 60          # leave a puzzle after 60 s
```

Only black-and-white puzzles are accepted; colored ones and those that hide some
clue numbers are skipped. When webpbn does not answer, the harvest stops, and the
next one asks for the same ID again. A puzzle left at the timeout goes to
`nonograms/partially_solved/` when a solution was found; `--rebench DIR`, which
solves the files under DIR again, leaves it as it was. While a puzzle is being
solved the clues are written to `nonograms/in_progress/<id>` so a crash leaves no
orphaned ID.

### Difficulty categories

Bucketed by wall-clock solve time, falling back to grid area for the fast
puzzles:

| Category       | Rule                                       |
|----------------|--------------------------------------------|
| `insane`       | ≥ 6 h                                      |
| `extreme`      | ≥ 10 min                                   |
| `hard`         | ≥ 30 s                                     |
| `medium`       | ≥ 5 s                                      |
| `easy_large`   | < 5 s and > 400 cells                      |
| `easy_medium`  | < 5 s and 226–400 cells                    |
| `easy_small`   | < 5 s and 101–225 cells                    |
| `trivial`      | < 5 s and ≤ 100 cells                      |

### Strategy categories

Recorded in each puzzle file as a `# strategy=<name>` header.
Set by which technique the solver actually had to reach for:

- `basic` — solved by line-level constraint propagation alone.
- `contra` — needed contradiction probing (try a value, propagate, reject if it kills the puzzle).
- `backtrack` — needed full DFS backtracking with copy-on-branch.

## Python solver internals

- `lines.solve_line_batch` (numba) — forward DP from `(0, start_state)` and
  backward DP from the two accepting end states gives, for each cell, whether
  `EMPTY` and/or `FULL` is still reachable. Cells reachable by exactly one
  value are pinned. Returns `(determined_line, total_arrangement_count)`;
  `total == 0` means the line is unsatisfiable.
- `picture.Picture` — `numpy` int32 grid with per-row / per-col dirty bitmaps
  so only lines whose cells changed get re-solved.
- `search.solve_real` — drains the dirty queues, then if anything is still
  `UNKNOWN` enters `solve_backtrack`.
- `search.solve_backtrack` — orders unknown cells by neighbour density,
  probes both values:
  - if neither is consistent, the branch dies;
  - if exactly one is, that value is forced (contradiction);
  - otherwise picks the cell whose better-branch fills the most cells and
    recurses, larger branch first.
- `picture.SolveState.progress_bits` — packs the DFS progress into a 64-bit
  integer (`first_branch_done` carries upward), so `--print` shows a
  percentage of the search tree explored.

## Notes

- The Python solver's first run compiles its kernels with numba, and later ones load them from
  the cache on disk (`__pycache__/`), which takes a moment too. Neither is in the times it prints.
- `search.py` calls `setrecursionlimit(100000)` at import time; deep backtrack
  chains rely on it.
