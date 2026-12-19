#!/usr/bin/env bash
# The C++ solver reads every knob as NONOGRAM_<name> and still honours the
# bare <name>; when both are set the prefixed one wins. Builds nothing: runs
# an existing solver on one small corpus puzzle, whose solution count
# (MAX_NODES) and Knuth estimate (ESTIMATE_SEED) both move with the knob.
# Usage: bash cpp/bench/test_env.sh [path/to/solver]
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
solver=${1:-$root/cpp/solver}
puzzle=$root/nonograms/easy_small/4564  # 10 solutions, needs backtracking
fail=0
check() {  # name, got, want
  if [ "$2" = "$3" ]; then echo "  PASS $1"; else echo "  FAIL $1: got '$2', want '$3'"; fail=1; fi
}
# "$@" is a list of NAME=value pairs for the solver's environment.
found() { env "$@" "$solver" "$puzzle" | sed -n 's/^Found \([0-9,]*\) solution.*/\1/p'; }
# The estimate line minus its timing, which varies run to run.
estimate() { env "$@" "$solver" "$puzzle" --estimate 50 2>&1 | sed -n 's/^Estimated total solutions: \([^ ]*\).*/\1/p'; }

echo "MAX_NODES cuts the search: unset finds all solutions, a limit of 1 finds none"
check "unset" "$(found X=1)" 10
check "prefixed name alone" "$(found NONOGRAM_MAX_NODES=1)" 0
check "bare name alone" "$(found MAX_NODES=1)" 0
check "both set, prefixed limit wins" "$(found NONOGRAM_MAX_NODES=0 MAX_NODES=1)" 10
check "both set, prefixed limit wins over an unlimited bare one" "$(found NONOGRAM_MAX_NODES=1 MAX_NODES=0)" 0
check "an empty prefixed name still wins" "$(found NONOGRAM_MAX_NODES= MAX_NODES=1)" 10

echo "ESTIMATE_SEED picks the dives"
seed1=$(estimate NONOGRAM_ESTIMATE_SEED=1)
seed2=$(estimate NONOGRAM_ESTIMATE_SEED=2)
[ "$seed1" != "$seed2" ] || { echo "  FAIL the two seeds give the same estimate; pick another puzzle"; fail=1; }
check "bare name alone" "$(estimate ESTIMATE_SEED=1)" "$seed1"
check "both set, prefixed seed wins" "$(estimate NONOGRAM_ESTIMATE_SEED=2 ESTIMATE_SEED=1)" "$seed2"

echo "no read site bypasses the helper"
bypass=$(grep -n 'getenv("' "$root"/cpp/*.cpp)
check "no getenv(\"...\") in cpp/*.cpp" "$bypass" ""

exit $fail
