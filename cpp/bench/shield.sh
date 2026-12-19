#!/usr/bin/env bash
# Shield one CPU core for benchmarking. Reversible via unshield.sh.
# Takes that core away from every other top-level cgroup, steers movable IRQs
# off it, then makes /sys/fs/cgroup/bench an exclusive partition owning it.
# A cgroup keeps every other core it had: none gains a core it was not
# already allowed, so a restriction the operator set stays in force.
#
# Usage: shield.sh [core]
# Default: the core already shielded, else the highest online core that no
# other top-level cgroup is confined to. A cgroup holding exactly one core (a
# slice the operator reserved, say for interactive sessions) owns it, and that
# core is never the default. A second, different core is refused until
# unshield.sh has run.
set -u
CG=${NONOGRAM_CGROUP_ROOT:-/sys/fs/cgroup}
ONLINE_FILE=${NONOGRAM_CPU_ONLINE:-/sys/devices/system/cpu/online}
IRQ=${NONOGRAM_IRQ_ROOT:-/proc/irq}

# "0-3,8" -> one core per line
expand() {
  tr ',' '\n' | while IFS=- read -r a b; do
    [ -n "$a" ] && seq "$a" "${b:-$a}"
  done
}
# one core per line -> "0,1,2"
join() { paste -sd, -; }

ONLINE=$(expand < "$ONLINE_FILE")

BENCH=$(cat "$CG/bench/cpuset.cpus" 2>/dev/null)
if [ $# -ge 1 ]; then
  CORE=$1
elif [ -n "$BENCH" ]; then
  CORE=$BENCH   # already shielded: the same core again
else
  # Deliberately from the online set, not cpuset.cpus.effective: that set
  # shrinks every time this script runs, so re-running it would shield a
  # second core, then a third.
  TAKEN=
  for f in "$CG"/*/cpuset.cpus; do
    [ "$f" = "$CG/bench/cpuset.cpus" ] && continue
    cur=$(cat "$f" 2>/dev/null)
    case $cur in ''|*[,-]*) ;; *) TAKEN+="$cur"$'\n' ;; esac
  done
  CORE=$(echo "$ONLINE" | grep -vxF -f <(printf '%s' "$TAKEN") | tail -1)
fi
[ -n "${CORE:-}" ] || { echo "[shield] no core left to shield" >&2; exit 1; }
echo "$ONLINE" | grep -qxF "$CORE" || { echo "[shield] core ${CORE} is not online" >&2; exit 1; }
# unshield.sh gives back the bench cgroup's one core, so a second core taken here would never come back.
if [ -n "$BENCH" ] && [ "$BENCH" != "$CORE" ]; then
  echo "[shield] core ${BENCH} is already shielded: run unshield.sh before shielding core ${CORE}" >&2
  exit 1
fi
OTHERS=$(echo "$ONLINE" | grep -vxF "$CORE" | join)

echo "[shield] taking core ${CORE} from the top-level cgroups"
for d in "$CG"/*/; do
  name=$(basename "$d")
  [ "$name" = "bench" ] && continue
  [ -f "$d/cpuset.cpus" ] || continue
  cur=$(cat "$d/cpuset.cpus" 2>/dev/null)
  had=$(if [ -n "$cur" ]; then echo "$cur" | expand; else echo "$ONLINE"; fi)
  keep=$(echo "$had" | grep -vxF "$CORE" | join)
  if [ -z "$keep" ]; then
    echo "  skip $name (confined to core ${CORE})"
  elif echo "$keep" > "$d/cpuset.cpus" 2>/dev/null; then
    echo "  ok   $name"
  else
    echo "  skip $name"
  fi
done

echo "[shield] steering movable IRQs off core ${CORE}"
moved=0
for f in "$IRQ"/*/smp_affinity_list; do
  [ -w "$f" ] || continue
  echo "$OTHERS" > "$f" 2>/dev/null && moved=$((moved+1))
done
echo "  steered $moved IRQs (managed/per-cpu IRQs refuse and are left as-is)"

echo "[shield] forming exclusive partition for core ${CORE}"
mkdir -p "$CG/bench"
echo 0 > "$CG/bench/cpuset.mems"
echo "$CORE" > "$CG/bench/cpuset.cpus"
if echo isolated > "$CG/bench/cpuset.cpus.partition" 2>/dev/null; then
  echo "  partition: isolated"
elif echo root > "$CG/bench/cpuset.cpus.partition" 2>/dev/null; then
  echo "  partition: root"
else
  echo "  partition: member (exclusive via sibling restriction only)"
fi
echo "[shield] state: $(cat "$CG/bench/cpuset.cpus.partition") cpus=$(cat "$CG/bench/cpuset.cpus.effective" 2>/dev/null)"
echo "[shield] threads still on core ${CORE}:"
ps -eLo psr,comm | awk -v c="$CORE" '$1==c {print "  "$2}' | sort | uniq -c
