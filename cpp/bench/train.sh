#!/usr/bin/env bash
# train.sh SOLVER: node cap, puzzle, threads of each run
set -eu
solver=$(realpath "$1") puzzles=$(realpath "$(dirname "$0")/../../nonograms")
export solver puzzles NONOGRAM_STATE_CACHE_YIELD=0
xargs -P 4 -L 1 bash -c 'NONOGRAM_MAX_NODES=$0 "$solver" "$puzzles/$1" --threads "${2:-1}" > /dev/null' <<'RUNS'
2000000 hard/3867
1500000 medium/18297
1500000 medium/38332
1000000 hard/23210
1000000 easy_large/27174
300000 hard/30532
400000 partially_solved/30509
0 easy_large/7382
0 easy_medium/12130
0 easy_large/7382 2
0 easy_large/4
0 easy_medium/63
0 trivial/1
RUNS
