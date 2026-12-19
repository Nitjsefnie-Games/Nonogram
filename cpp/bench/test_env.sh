#!/usr/bin/env bash
# Each C++ solver knob reads NONOGRAM_<name>, else the bare <name>; the
# prefixed one wins. Usage: bash cpp/bench/test_env.sh [path/to/solver]
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
solver=${1:-$root/cpp/solver}
puzzle=$root/nonograms/easy_small/4564
fail=0
check() {  # name, got, want
  if [ "$2" = "$3" ]; then echo "  PASS $1"; else echo "  FAIL $1: got '$2', want '$3'"; fail=1; fi
}
found() { env "$@" "$solver" "$puzzle" | sed -n 's/^Found \([0-9,]*\) solution.*/\1/p'; }
estimate() { env "$@" "$solver" "$puzzle" --estimate 50 2>&1 | sed -n 's/^Estimated total solutions: \([^ ]*\).*/\1/p'; }

echo "MAX_NODES: a limit of 1 finds none of the 10 solutions"
check "unset" "$(found X=1)" 10
check "prefixed name alone" "$(found NONOGRAM_MAX_NODES=1)" 0
check "bare name alone" "$(found MAX_NODES=1)" 0
check "both set, prefixed limit wins" "$(found NONOGRAM_MAX_NODES=0 MAX_NODES=1)" 10
check "both set, prefixed limit wins over an unlimited bare one" "$(found NONOGRAM_MAX_NODES=1 MAX_NODES=0)" 0
check "an empty prefixed name still wins" "$(found NONOGRAM_MAX_NODES= MAX_NODES=1)" 10

echo "ESTIMATE_SEED"
seed1=$(estimate NONOGRAM_ESTIMATE_SEED=1)
seed2=$(estimate NONOGRAM_ESTIMATE_SEED=2)
[ "$seed1" != "$seed2" ] || { echo "  FAIL both seeds estimate alike"; fail=1; }
check "bare name alone" "$(estimate ESTIMATE_SEED=1)" "$seed1"
check "both set, prefixed seed wins" "$(estimate NONOGRAM_ESTIMATE_SEED=2 ESTIMATE_SEED=1)" "$seed2"

echo "no read site bypasses the helper"
bypass=$(grep -n 'getenv("' "$root"/cpp/*.cpp)
check "no getenv(\"...\") in cpp/*.cpp" "$bypass" ""

exit $fail
