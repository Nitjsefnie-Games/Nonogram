#!/usr/bin/env bash
# Each solver knob reads NONOGRAM_<name>, else the bare <name>; the prefixed
# one wins. Usage:
#   [NONOGRAM_PYTHON=python3] bash cpp/bench/test_env.sh [path/to/solver]
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
solver=${1:-$root/cpp/solver}
puzzle=$root/nonograms/easy_small/4564
fail=0
check() {  # name, got, want
  if [ "$2" = "$3" ]; then echo "  PASS $1"; else echo "  FAIL $1: got '$2', want '$3'"; fail=1; fi
}
clear=()  # every case starts with no knob set, whatever the caller exported
for k in $(sed -n 's/.*env_knob("\([A-Z_0-9]*\)").*/\1/p' "$root"/cpp/*.cpp "$root"/cpp/*.hpp | sort -u); do
  clear+=(-u "$k" -u "NONOGRAM_$k")
done
found() { env "${clear[@]}" "$@" "$solver" "$puzzle" | sed -n 's/^Found \([0-9,]*\) solution.*/\1/p'; }
estimate() { env "${clear[@]}" "$@" "$solver" "$puzzle" --estimate 50 2>&1 | sed -n 's/^Estimated total solutions: \([^ ]*\).*/\1/p'; }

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

echo "PROBING_MIN_SOLUTIONS (Python solver)"
probing() { (cd "$root" && env "${clear[@]}" "$@" "${NONOGRAM_PYTHON:-python3}" -c 'import picture; print(picture.SolveState.PROBING_MIN_SOLUTIONS)'); }
check "unset" "$(probing)" 2
check "prefixed name alone" "$(probing NONOGRAM_PROBING_MIN_SOLUTIONS=5)" 5
check "bare name alone" "$(probing PROBING_MIN_SOLUTIONS=7)" 7
check "both set, prefixed value wins" "$(probing NONOGRAM_PROBING_MIN_SOLUTIONS=3 PROBING_MIN_SOLUTIONS=7)" 3
check "an empty prefixed name still wins" "$(probing NONOGRAM_PROBING_MIN_SOLUTIONS= PROBING_MIN_SOLUTIONS=7 2>/dev/null)" ""

echo "no read site bypasses the helper"
bypass=$(grep -n getenv "$root"/cpp/*.cpp "$root"/cpp/*.hpp | grep -v '/env.hpp:')
check "no getenv outside cpp/env.hpp" "$bypass" ""

exit $fail
