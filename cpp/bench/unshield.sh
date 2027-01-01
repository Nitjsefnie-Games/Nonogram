#!/usr/bin/env bash
# Undo shield.sh. A cgroup confined to a single core was left alone by it and is
# left alone here, and no cgroup gains any other core, so a restriction the operator
# set stays in force.
set -u
CG=${NONOGRAM_CGROUP_ROOT:-/sys/fs/cgroup}
ONLINE_FILE=${NONOGRAM_CPU_ONLINE:-/sys/devices/system/cpu/online}
IRQ=${NONOGRAM_IRQ_ROOT:-/proc/irq}
ALL=$(cat "$ONLINE_FILE")

expand() {
  tr ',' '\n' | while IFS=- read -r a b; do
    [ -n "$a" ] && seq "$a" "${b:-$a}"
  done
}
join() { paste -sd, -; }

CORE=
if [ -d "$CG/bench" ]; then
  CORE=$(cat "$CG/bench/cpuset.cpus" 2>/dev/null)
  echo member > "$CG/bench/cpuset.cpus.partition" 2>/dev/null
  if [ -f "$CG/bench/cgroup.procs" ]; then
    while read -r pid; do echo "$pid" > "$CG/cgroup.procs" 2>/dev/null; done < "$CG/bench/cgroup.procs"
  fi
  if [ -n "${NONOGRAM_CGROUP_ROOT:-}" ]; then rm -r "$CG/bench"; else rmdir "$CG/bench" 2>/dev/null; fi \
    && echo "[unshield] removed bench cgroup"
fi

if [ -n "$CORE" ]; then
  echo "[unshield] giving core ${CORE} back to the top-level cgroups"
  for d in "$CG"/*/; do
    [ -f "$d/cpuset.cpus" ] || continue
    cur=$(cat "$d/cpuset.cpus" 2>/dev/null)
    case $cur in ''|*[,-]*) ;; *) continue ;; esac   # empty: nothing to add; one core: reserved, not ours
    [ -n "$cur" ] || continue
    back=$( (echo "$cur" | expand; echo "$CORE") | sort -n -u | join)
    if [ "$back" = "$(expand < "$ONLINE_FILE" | join)" ]; then
      # not cleared: refused where processes are
      echo "$ALL" > "$d/cpuset.cpus" 2>/dev/null
    else
      echo "$back" > "$d/cpuset.cpus" 2>/dev/null
    fi
  done
fi

echo "[unshield] restoring IRQ affinity to ${ALL}"
for f in "$IRQ"/*/smp_affinity_list; do
  [ -w "$f" ] || continue
  echo "$ALL" > "$f" 2>/dev/null
done
echo "[unshield] done"
