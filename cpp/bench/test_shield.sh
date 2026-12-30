#!/usr/bin/env bash
# shield.sh and unshield.sh against a made-up cgroup tree: the default core
# skips one another cgroup is confined to, no cgroup gains a core, and
# unshield puts back exactly what shield took. Touches nothing outside its
# temporary directory.  Usage: bash cpp/bench/test_shield.sh
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
export NONOGRAM_CGROUP_ROOT=$tmp/cg NONOGRAM_CPU_ONLINE=$tmp/online NONOGRAM_IRQ_ROOT=$tmp/irq
fail=0
check() {  # name, file, expected content
  got=$(cat "$2" 2>/dev/null)
  if [ "$got" = "$3" ]; then echo "  PASS $1"; else echo "  FAIL $1: got '$got', want '$3'"; fail=1; fi
}
tree() {  # a 12-core machine: all cores, a restricted slice, a slice holding one core
  rm -rf "$tmp/cg" "$tmp/irq"
  mkdir -p "$tmp/cg/free.slice" "$tmp/cg/limited.slice" "$tmp/cg/reserved.slice" "$tmp/irq/7"
  echo 0-11 > "$tmp/online"
  : > "$tmp/cg/free.slice/cpuset.cpus"
  echo 0-10 > "$tmp/cg/limited.slice/cpuset.cpus"
  echo 11 > "$tmp/cg/reserved.slice/cpuset.cpus"
  echo 0-11 > "$tmp/irq/7/smp_affinity_list"
}

echo "default core with core 11 reserved by another cgroup"
tree
bash "$here/shield.sh" > /dev/null
check "bench takes core 10" "$tmp/cg/bench/cpuset.cpus" 10
check "an unrestricted cgroup loses only core 10" "$tmp/cg/free.slice/cpuset.cpus" 0,1,2,3,4,5,6,7,8,9,11
check "a restricted cgroup gains nothing" "$tmp/cg/limited.slice/cpuset.cpus" 0,1,2,3,4,5,6,7,8,9
check "the reserved core stays where it was" "$tmp/cg/reserved.slice/cpuset.cpus" 11
check "IRQs leave core 10 only" "$tmp/irq/7/smp_affinity_list" 0,1,2,3,4,5,6,7,8,9,11
bash "$here/shield.sh" > /dev/null
check "a second run shields the same core" "$tmp/cg/bench/cpuset.cpus" 10

echo "a different or offline core while one is shielded"
if bash "$here/shield.sh" 5 > /dev/null 2>&1; then echo "  FAIL shielding core 5 over core 10 is refused"; fail=1; else echo "  PASS shielding core 5 over core 10 is refused"; fi
check "the refusal took nothing" "$tmp/cg/limited.slice/cpuset.cpus" 0,1,2,3,4,5,6,7,8,9
if bash "$here/shield.sh" 99 > /dev/null 2>&1; then echo "  FAIL a core that is not online is refused"; fail=1; else echo "  PASS a core that is not online is refused"; fi

echo "unshield puts back what shield took"
bash "$here/unshield.sh" > /dev/null
check "the unrestricted cgroup has every core again" "$tmp/cg/free.slice/cpuset.cpus" 0-11
check "the restricted cgroup has its eleven cores again" "$tmp/cg/limited.slice/cpuset.cpus" 0,1,2,3,4,5,6,7,8,9,10
check "the reserved core is still reserved" "$tmp/cg/reserved.slice/cpuset.cpus" 11
[ -d "$tmp/cg/bench" ] && { echo "  FAIL the bench cgroup is gone"; fail=1; } || echo "  PASS the bench cgroup is gone"

echo "no reservation: the highest core, as before"
tree
rm -r "$tmp/cg/reserved.slice"
bash "$here/shield.sh" > /dev/null
check "bench takes core 11" "$tmp/cg/bench/cpuset.cpus" 11

echo "an explicit core that another cgroup is confined to"
tree
bash "$here/shield.sh" 11 > /dev/null
check "the cgroup confined to it keeps it" "$tmp/cg/reserved.slice/cpuset.cpus" 11

exit $fail
