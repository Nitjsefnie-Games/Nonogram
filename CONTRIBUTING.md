# Contributing to Nonogram

Issues and pull requests are welcome — especially if the solver got a
puzzle wrong or hung on one you expected it to finish. This is a solver, so
the two failure modes that matter are **wrong** (a returned grid that does
not satisfy the clues, or a missed solution) and **slow** (a puzzle that
should fall to propagation but falls to backtracking). A failing puzzle
file attached to the issue is worth more than a description of it.

## LLM and agent contributions are welcome

You may use an LLM or a coding agent to write your contribution. There is
no penalty, no separate review queue, and no expectation that you rewrite
its output by hand. Much of this repo was built that way.

Two conditions, and they are about honesty rather than provenance:

1. **Disclose the model** with a trailer on each commit it authored:

   ```
   Co-Authored-By: <Model Name> <noreply@example.com>
   ```

   e.g. `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`. One
   primary-author trailer per commit.

2. **Do not submit claims you have not verified.** Performance claims here
   are especially easy to get wrong: numba compiles on first call, so an
   unwarmed timing measures the compiler, not the kernel. If your PR says
   something is faster, paste the measurement and say how you warmed it.
   "Should be faster" is not evidence.

If a maintainer's reply reads like it was drafted by an agent, it probably
was. That is fine in both directions.

## The constraints

- **Correctness beats speed, always.** A faster solver that returns a grid
  violating its clues is not a faster solver. `puzzle_io.py` validates
  clues on load; keep that path honest.
- **The line kernels in `lines.py` are numba-jitted.** They must stay in
  the subset numba can compile in `nopython` mode — no Python objects, no
  dicts of mixed types, no exceptions carrying payloads in the hot path. If
  a change makes numba fall back to object mode, it is a large silent
  regression, not a style issue.
- **The solve ladder is deliberate**: line DP propagation first, then
  two-valued probing (contradiction search), then depth-first backtracking.
  Moving work down the ladder to make one puzzle faster usually makes the
  corpus slower. Show the corpus, not the one puzzle.
- **`cpp/` mirrors the Python solver.** If you change the algorithm on one
  side, say in the PR whether the other side needs the same change.

## Getting it running

Requires **Python 3.14+**:

```
pip install -r requirements.txt

python solver.py nonograms/trivial/1
python solver.py path/to/puzzle --print       # stream progress + grids
python solver.py path/to/puzzle --benchmark   # time five full solves
```

The C++ port builds separately:

```
make -C cpp
```

## Tests and benchmarks

The pytest suite is `cpp/bench/test_*.py`, which the `tests` leg below
runs too:

```
pip install -r requirements-test.txt
make -C cpp
python -m pytest cpp/bench
```

Beyond it the corpus under `nonograms/` is the test set and `baseline.jsonl`,
the solutions of 200 of its puzzles, is the reference. Before and after a
change that touches the solver:

```
python scripts/baseline.py nonograms baseline.jsonl --exclude partially_solved   # the same solutions?
python scripts/sum_times.py nonograms                                            # sum of the recorded times
```

`scripts/cpuset_setup.sh` / `cpuset_teardown.sh` pin the benchmark to
isolated cores — use them if you are reporting timings, because unpinned
numbers on a loaded machine are noise and will be treated as such.

A PR that adds a real regression suite (a handful of puzzles with known
solutions, asserted end to end) is welcome on its own.

CI runs these workflows on every pull request to `master`
(`.github/workflows/`); `tests`, `types`, `lint` and `actionlint` run only as
legs of `ci gate`:

- `secrets`: gitleaks over the working tree and the whole git history, the
  commit-scope rule under [Commit messages](#commit-messages), and
  freshness, which fails a pull request whose head lacks a commit of
  `master` that touches a file a required check reads. It also runs daily,
  which rescans the history.
- `comment share`: each tracked source file's comment share, against a 15%
  target for an unrecorded file; records in `.github/comment-share.json`
  only tighten.
- `size baseline`: each file's line count against its type's ceiling, and
  the `tests/` tree's total line count against its budget; records only
  tighten, and only a `feat` commit may raise the tree budget.
- `audit`: pip-audit over every `requirements*.txt` manifest, also daily.
- `types`: pyright's error count against `pyright-baseline.json`; the run
  on a push to `master`, inside `ci gate`, lowers the record as errors are
  fixed.
- `lint`: pycodestyle (configured in `setup.cfg`) and pylint (configured in
  `.pylintrc`, errors and warnings only) over every tracked Python file,
  both pinned by hash in `requirements-lint.txt`.
- `tests`: builds the C++ solver and runs `cpp/bench/test_*.py` through
  `Nitjsefnie-Actions/test-ratchet` (jobs `plan` and `test` in `tests.yml`,
  `report` in `ci gate`): the harness's `gate` and `gate-anytime` over the
  gate puzzles with `--unshielded` (exact solution count, and in `gate`
  strategy, against each puzzle's golden header), `cpp/bench/test_env.sh`
  (the `NONOGRAM_`-prefixed against the bare name of each solver knob) and
  `cpp/bench/test_shield.sh` (`shield.sh` and `unshield.sh` against a
  temporary cgroup tree) and `cpp/bench/count_test.py` (count mode against
  enumeration on random grids). `report` gates the coverage of the Python solver's
  modules against the floor in `.github/ci-thresholds.json`, which only
  rises; on a push to `master` it commits the raised records and the test
  times in `.github/test-times.json`. `test-ratchet comment` writes its
  pull-request comment for a fork's or Dependabot's pull request once
  `ci gate` completes.
- `pr gate` checks the description against the pull-request template and
  each commit's Conventional Commits subject and attribution; `pin test
  screen` lists test lines that assert a pinned dependency version.
- `actionlint`: actionlint (a patched release, checksum-verified) and
  zizmor (pinned by hash in `.github/workflows/requirements.txt`) over every
  workflow in `.github/workflows/`, after a check that no tracked file carries
  a merge-conflict marker.
- `ci gate`: on every pull request to `master` and every push to `master`,
  runs `tests` and its `report`, `lint`, `types`, `actionlint`, pip-audit
  (`audit`) and CodeQL (`codeql`) as its legs and ends in `aggregate`, which
  passes only when every leg succeeded: a failed, cancelled or skipped leg
  fails it. The legs run only through it, except `audit` and `codeql`,
  which keep their own triggers.

CodeQL (`codeql`: Python, C++ and the workflows) analyses every push and
weekly, and every pull request to `master` through `ci gate`.
Scorecard (`scorecard`) scores the repository weekly on `master`.
Dependabot (`.github/dependabot.yml`) proposes weekly updates to the
actions, the root `requirements*.txt` pins and the zizmor pin.

### CI choices that differ from the other repositories

- `actionlint`, `lint` and `codeql` get their pull-request runs from `ci gate`
  instead of a `pull_request` trigger of their own, because the required check
  `aggregate` covers only the legs `ci gate` calls.
- `secrets` also hosts freshness and commit-scopes because its `gitleaks` job is
  a required check that runs on every pull request with the full history, so a
  failure of either blocks the merge.

### The C++ solver

`cpp/` has its own gate and benchmark protocol; a performance claim about
the C++ solver should come with these numbers, measured this way:

```
cd cpp
bench/shield.sh                      # reserve one core (undo: bench/unshield.sh)
make                                 # development build: plain -O3, what a change is counted on
make pgo-clang                       # the binary that ships (see below on PGO)
make pgo                             # the same with g++, for want of clang
python3 bench/harness.py gate        # solution count + strategy vs golden
python3 bench/harness.py gate-anytime   # same puzzles with --anytime (count only)
                                     # add --unshielded to either gate where
                                     # no core is reserved (CI): skips run.sh
python3 bench/harness.py bench 3     # default-mode timing suite, best of 3
bench/run.sh ./solver ../nonograms/partially_solved/pikachu --anytime --max 300000
```

The last line is the headline anytime benchmark (time to 300k solutions
on a puzzle that never finishes). `make pgo-clang` builds the
profile-guided binary that ships, with clang, `llvm-profdata` and
`ld.lld`, and lays what a small puzzle runs side by side in it
(`bench/start_order.py`); `make pgo` builds one with g++, without that
order. Both train on `bench/train.sh`: the puzzles that carry the corpus
wall, mostly at node caps, and a board wider than 96 cells, with the
state cache's yield gate inert so the profile is the same on every
build. Against the plain build, instructions on the six puzzles with the
most cycles: -7% (hard/3867) to -14% (easy_large/27174) with clang, -3%
to -9% with g++; clang's takes 2 to 10% fewer cycles than g++'s. Count a
change on the plain build (instructions repeat to 7 digits there, and
PGO's inlining decisions move with the profile); ship and rebench the
PGO one, re-checking `bench/harness.py gate` on it. A change to per-node
work is also counted at `NONOGRAM_MAX_NODES=1500000` on hard/3867: the
first 150k nodes are the top of the tree, large propagations and hardly
any region searches, while the deep tree is mostly small region-search
nodes, and a per-node cost weighs two to three times more there (the
region key kept incrementally: -1.2% at 150k nodes, -2.7% at 1.5M).
`./solver <puzzle> --balance 6` switches the branch score to `6*min -
max` of the two probe fills, which shrinks exhaustive trees on hard
unique puzzles several-fold (11-Dom 217k -> 28k nodes) but changes where
a `--max N` run on a many-solution puzzle stops; it is off by default,
and `bench/survey/` holds the puzzles that show both effects. With it,
`bench/survey/22336 --max 2` (Gettys, 99x59, which no probing solver in
the webpbn survey finishes) reaches a second solution in 11 minutes on a
loaded core; the default order was stopped at 15. Compare binaries
**interleaved** on the shielded core, several rounds each, and read
best-of-N and medians; on a shared machine a single pair of runs is
noise. For a behavior-preserving change, `bench/diff_test.py <old>
<new>` runs the whole corpus through both binaries and fails on any
difference in solution count or strategy.

Two counters are far less noisy than wall time and settle most decisions:

```
perf stat -e instructions:u,branch-misses:u ./solver <puzzle> --anytime --max 100000
```

`bench/measure.py` reads them for several binaries side by side: `count`
(instructions, and the count against the header), `time` (interleaved rounds,
with a core shielded only while they run), `rank` (the finished corpus by
cycles) and `far` (the puzzles past it). `bench/ann.py` prints the hottest
instructions of one function from a `perf record` file.

Instructions retired repeat to 7 digits run to run. A count run sets
`NONOGRAM_STATE_CACHE_YIELD=0` (as `nodes.py` does) so the state cache's
gate is inert and the count is the cache always on. Until 2026-09-26 that
override was what made a count reproducible at all: the gate and the
table's eviction decided on measured cycles, and on a puzzle where the
gate fired (easy_medium/12130) the tree and the count moved with
anything that moved the cycles, by 1-2% between two runs of one binary,
even with the stack's placement alone (address-space randomisation, or
the length of the environment); the work is measured in branch nodes
now and the tree is the same on every run. The override is read in
every build; it was once read by the stats build only, so release
counts taken with it drifted regardless. Cycles and wall time still have the last word,
because most of the anytime hot path is memory latency that no
instruction count sees. Small changes also move code layout enough to
swing plain `-O3` builds by a few percent, so treat a wall difference
under ~5% as noise unless instructions or node counts move with it.

`perf record` is throttled to about 1000 samples per second on this
machine, too coarse to attribute a second-long run. For exact per-line
counts use callgrind on a `-g` copy of the tree (`make solver
CXXFLAGS='<the Makefile's flags> -g'` in a scratch copy):

```
valgrind --tool=callgrind --dump-instr=yes --callgrind-out-file=X ./solver <puzzle>
callgrind_annotate --auto=yes --show-percs=no X search.cpp
```

It runs about 50x slower and its totals match `instructions:u` within
0.3%. A `-g` build's code differs from the release build's by about 0.4%
(alignment), so to ask which function moved between two release
binaries, run callgrind on the release binaries without `--dump-instr`.

`make stats` builds `solver-stats`, which with
`NONOGRAM_DEBUG_CACHE_STATS=1` prints line-cache and probe statistics to
stderr (lookups, misses, deductions per entry, lookups per probe, branch
nodes). `NONOGRAM_LINE_CACHE_LEGACY=1` forces the string-keyed cache used
for lines longer than 128 cells, for differential testing of the
packed-key one. Neither affects results.

A change to the search itself (branch heuristic, probing policy) is judged
on branch-node counts, which are deterministic, rather than on wall time:

```
make stats
bench/nodes.py ./solver-stats -o bench/results/<tag>-nodes.jsonl
bench/nodes.py --compare bench/results/a-nodes.jsonl bench/results/b-nodes.jsonl
```

`nodes.py` skips `partially_solved/` and `in_progress/` (no finished
count to check) by default; `--exclude` adds categories on top of those
and `--include-all` runs everything.

Two things to know when reading those numbers. The corpus's two largest
trees (`easy_large/6689`, `easy_large/3929`) run with probing shut off after the
first few nodes, so the branch heuristic barely touches them; the unique-
solution puzzles that do exercise it are `easy_large/6574`, `easy_large/5281`
and `easy_medium/8098` (9-Dom). And the survey puzzles
in `bench/survey/` have many solutions, so a `--max 2` run there measures
how soon the branch order finds a second solution, not the tree size.
`bench/nodes.py --env NONOGRAM_<name>=value` passes the stats build's
experiment knobs through; each is documented next to its definition in
`search.cpp` with the numbers that kept it out of the shipped build. Every
knob, like every other environment variable the solvers read, is read as
`NONOGRAM_<name>`, with the bare `<name>` as a fallback that the prefixed name
beats when both are set:

| knob | what it changes |
|---|---|
| `NONOGRAM_BRANCH_K=k` | branch score `k*min - max` instead of min with the balanced tie-break |
| `NONOGRAM_ANYTIME_TB=1/2` | anytime-mode tie-break on the max toward larger / smaller min |
| `NONOGRAM_BRANCH_MAX=1` | the anytime order (larger probe fill first) in every mode: clears dead and sparse subtrees fast (pikachu 47% of the space in 300 s against 10%) but exhaustive trees grow, corpus +24% nodes and 9x probes (9-Dom 3k -> 114k nodes), so not shipped |
| `NONOGRAM_FIRST_VAL=1` | explore the branch value whose probe settled fewer cells first |
| `NONOGRAM_NO_SKIP=1` | never latch the probing shut-off |
| `NONOGRAM_SMALL_NOPROBE=n` | outside count mode: branch without probing at non-root nodes with at most n unknown cells (shipped: 47; 0 disables) |
| `NONOGRAM_SWEEP_BELOW=n` | count mode: regions of at most n unknown cells are counted by row or column sweeps instead of probing (shipped: 250) |
| `NONOGRAM_TRIAL_BELOW=n` | count mode: regions past that and of at most n unknown cells are swept on trial once probes settle no more, and branched when its estimate or the sweep costs too much (shipped: 800; 0 disables) |
| `NONOGRAM_SWEEP_RACE=n` | branch nodes the sweep direction that won last gets at least before all four are estimated (shipped: 2000) |
| `NONOGRAM_SWEEP_WAY=d/n/l` | every sweep goes in direction d (0 and 1: rows from the first and from the last, 2 and 3: columns), after the first (l = 0) or last (l = 1) n of the lines it crosses |
| `NONOGRAM_PROBE_WINDOW`, `NONOGRAM_PROBE_THRESH` | the shut-off's yield window and threshold |
| `NONOGRAM_DEAD_WINDOW`, `NONOGRAM_DEAD_FRAC` | the dead-work watchdog's window and fraction |
| `NONOGRAM_EARLY_SOLVE=1` | anytime: stop the probe pass at a probe that completes the grid |
| `NONOGRAM_NO_PROBE_SKIP=1` | probe every cell both ways even when an earlier probe of the same pass already bounds the fill below the best branch score (the skip is on in the shipped min-balanced and anytime-max orders; corpus probes -14.5%, counts and strategy labels unchanged) |
| `NONOGRAM_PROBE_MEMO=1` | answer a probe from its memo while none of the lines it solved (the lines of the cells it settled) has had a committed change since: same outcome and fill, tree bit-for-bit the same (corpus gate 0 mismatches, probes -19.9%). Instructions 3867 (150k nodes) -5.3%, 7382 -3.8%, 12130 -0.4%, but cycles on a quiet core (medians of 7) 3867 +0.3%, 7382 +3.6%, 12130 +3.0%: it answers the short cache-hot probes and pays memo-line and stamp loads plus a 32-byte store per probe. Not shipped. Like `NONOGRAM_DEBUG_IMPL`, it plays the probes on the picture and its trail, as lines of more than 128 cells do, and not on `sweep.hpp`'s boards |
| `NONOGRAM_DEBUG_IMPL=1/2` | implication graph with contrapositive edges: count / act |
| `NONOGRAM_NO_STATE_CACHE=1` | count mode without the region state cache (the count of a region's state, keyed by its line keys, reused when another branch order reaches it; it also serves the region split, so a split-off region seen before is a hit at its search's root) |
| `NONOGRAM_STATE_CACHE_PROBE_ONLY=1` | key and look up every node but never take a hit: the instruction delta against `NONOGRAM_NO_STATE_CACHE=1` is the cache's own cost |
| `NONOGRAM_STATE_CACHE_YIELD=<x>` | the state cache's per-node-size gate: a size bucket stops using the cache while the branch nodes its hits save per lookup fall below x (default 0.1). The gate and the table's eviction ranked by cycle counters until 2026-09-26, so a long run's tree was not bit-for-bit reproducible (the four puzzles whose table evicts, hard/3867, 23210, 30532 and 38332, moved by thousands of nodes between two runs of one binary); both go by branch-node counts now, and the tree is the same on every run. On the corpus the gate does not fire, and `0` makes it inert, which is what `nodes.py` passes. Unlike the other knobs it is read by the shipped build too, so a release binary's count can be taken with the gate inert |
| `NONOGRAM_DEBUG_CACHE_STATS=1` | the counters themselves, including the latched dead/live subtree histogram and the state cache's lookups, hits and evictions |

Measured on the partially solved class (explored fraction and count after
60-300 s on one core, build 6b570c1b3) and not shipped, each a search
policy the stats build no longer carries:

- **Row-major / column-major branch order** (the row-by-row DP the state
  cache would memoize): without probing pikachu counts 1,836 solutions in
  65 s against 39M, with probing 2.65M; first-cell order walks into dead
  subtrees the most-constrained order avoids. A Python model of that DP
  holds 1.2M distinct column-state tuples after 13 of easy_medium/108's
  20 rows, more states than the puzzle has solutions.
- **Line cuts at every node of the region split** (treating a column as
  independent segments at every boundary where its clue automaton has one
  viable state, so rows above and below multiply): exact, fires on 60% of
  pikachu's splits, but only where a plain split was near; 7785 431M
  against 860M counted in 60 s, 16900 4.2e9 against 12.7e9. Shipped for
  rows and columns in regions too large for a sweep without trial
  (`RegionPart` in `sweep.hpp`), where hard/3867 and
  easy_large/29433 fall into halves. Inside the sweeps of six other
  hard puzzles no state had a second part of 16 cells worth a split.
- **Probing only the K most constrained cells**: K=16 and 64 count
  nothing on pikachu and 16900 in 65 s and a fifth on 7785; the full
  pass's forced-cell detection is what keeps the search out of dead
  subtrees.
- **Trusting every probe bound** (a cell proven consistent by an earlier
  probe is never probed, the bound stands in for its fill): pikachu 9.7M
  against 39M, 7382 13.9 s against 4.8 s; recording bounds on every
  consistent probe costs more than the skips save.
- **Support-keyed nogoods** (a dead subtree's zero keyed on the lines its
  search consulted rather than the whole state): every dead subtree above
  32 nodes on 3867, 9892 and 12548 consulted 90-100% of the region's
  lines, so nothing would generalise.
- **Block restore of the picture after a probe** instead of walking the
  trail: probes settle 8-13 cells on average (3867 9.8, 7382 12.8, pikachu
  13, 23210 8.2), fewer than a block copy of the keys is worth.

Three things hold in every build. `NONOGRAM_STATE_CACHE_MB` sets the
state cache's budget (default 512; it starts small and doubles up to that).
A count-mode run prints `progress: explored X% after Ys` once a minute, so a
service's journal shows where a long run is. And SIGTERM or SIGINT stops the
search at its next branch node, or some thousand keys further into the count
of a region line by line, instead of killing the process: a run that is not
through by then prints `Stopped by signal after Xs; explored Y% of the search
space` and no `Found` line, so a `timeout 300 ./solver puzzle` still says how far it got,
and two binaries can be compared on a puzzle that neither finishes by the
fraction each reaches in the same time.

`--threads N` counts a long puzzle on N threads (`cpp/crew.hpp`): once a
sweep has taken a few thousand branch nodes the others join it, each taking
the branch values in an order of its own, and all share the state table, so
what one has counted the others look up. The four directions are estimated
side by side too; probing stays on one thread. Counts and strategies are the
same, while the tree, and with it the time, differs from run to run. Wall
time on a machine with other work, one run on one and on two threads and the
mean of two on four: extreme/2712 47, 31 and 17 s, insane/7785 44, 27 and
18 s, extreme/30254 22, 11 and 7.5 s. The processor time of all four threads
together is 30%, 27% and 6% more than that of one. Puzzles of a second or two
gain less: over eight sampling seeds a prototype on four threads took
hard/3867 2.1 times as fast and medium/18297 1.35 times. Published times, the
corpus headers among them, are of one thread, and so is every comparison of
two builds: without the option a sweep's code is compiled without any of this.

## House style

- **Python** — numpy arrays over Python lists in anything the solver
  touches. `EMPTY` / `FULL` / `UNKNOWN` from `lines.py`, never bare
  integers.
- One responsibility per module: DP kernels in `lines.py`, grid state in
  `picture.py`, search control in `search.py`, parsing in `puzzle_io.py`.
- The `lint` workflow runs pycodestyle (`setup.cfg`) and pylint
  (`.pylintrc`); there is no formatter. Match the surrounding file.

## Commit messages

Every commit message follows Conventional Commits:
`type(scope)!: subject`, the scope and `!` optional, the type one of
`build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`,
`revert`, `style` or `test`. A breaking change carries `!`. Take the scope
from the area the commit is about (`fix(solver): ...`, `perf(cpp): ...`,
`docs(corpus): ...`). Messages an automation writes (a bot commit, a
Dependabot prefix) follow it too.

A workflow's `name:` is a commit scope only with the `ci` type: `ci(claim)`
changes the workflow, while `fix(claim)` would claim to fix some other file.
The `secrets` workflow's commit-scopes step fails a pull request commit whose
scope names a workflow while its type is not `ci`.

## Pull requests

Small and single-purpose. Include what changed and why, the corpus result
before and after, and — for the solver — at least one puzzle that
demonstrates the difference. A bug report with a reproducing puzzle file is
worth as much as a patch and is often easier to review.
