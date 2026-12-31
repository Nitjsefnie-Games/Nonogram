#!/usr/bin/env python3
"""start_order.py BIN PUZZLE...: the functions BIN runs on them, by first use, then its variables.

Those the runs change come first, then the others from the smallest up: a lock is
as it was when a run ends. As ld.lld's --symbol-ordering-file takes them. Linux on
x86-64 only.
"""
import ctypes
import os
import subprocess
import sys

TRACEME, GETREGS, SETREGS, CONT, SETOPTIONS = 0, 12, 13, 7, 0x4200
TRACEEXIT = 0x40  # a stop before the memory goes
EXITING = 6 << 8 | 5
RIP = 16  # in user_regs_struct
BREAKPOINT = b"\xcc"

libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
libc.ptrace.restype = ctypes.c_long


def ptrace(request, pid, data=None):
    if libc.ptrace(request, pid, None, data) == -1:
        raise OSError(ctypes.get_errno(), "ptrace")


def functions(binary):
    nm = subprocess.run(["nm", binary], capture_output=True, text=True, check=True)
    found = {}
    for line in nm.stdout.splitlines():
        *address, kind, name = line.split()
        if address and kind in "tTwWi":
            found.setdefault(int(address[0], 16), []).append(name)
    return found


def variables(binary):
    nm = subprocess.run(["nm", "-S", binary], capture_output=True, text=True, check=True)
    symbols = [line.split() for line in nm.stdout.splitlines()]
    return [(int(s[0], 16), int(s[1], 16), s[3]) for s in symbols if len(s) == 4 and s[2] in "dDbB"]


def values(mem, data):
    for at, size, name in data:
        mem.seek(at)
        try:
            yield name, mem.read(size)
        except OSError:  # a thread's variable: an offset, no address
            yield name, b""


def reached(binary, puzzle, found, data):
    """Each function has a breakpoint until a run comes to it."""
    pid = os.fork()
    if pid == 0:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        ptrace(TRACEME, 0)
        os.execv(binary, [binary, puzzle])
    os.waitpid(pid, 0)
    order, code = [], {}
    regs = (ctypes.c_ulonglong * 27)()
    with open(f"/proc/{pid}/mem", "r+b", buffering=0) as mem:
        for at in found:
            mem.seek(at)
            code[at] = mem.read(1)
            mem.seek(at)
            mem.write(BREAKPOINT)
        ptrace(SETOPTIONS, pid, TRACEEXIT)
        before = list(values(mem, data))
        while True:
            ptrace(CONT, pid)
            _, status = os.waitpid(pid, 0)
            if status >> 8 == EXITING:
                break
            ptrace(GETREGS, pid, regs)
            at = regs[RIP] - 1
            if at not in code:
                os.kill(pid, 9)
                raise SystemExit(f"{binary} stopped at {at:#x} by signal {os.WSTOPSIG(status)}")
            mem.seek(at)
            mem.write(code[at])
            regs[RIP] = at
            ptrace(SETREGS, pid, regs)
            order.append(at)
        changed = [name for (name, old), (_, new) in zip(before, values(mem, data)) if old != new]
    ptrace(CONT, pid)
    _, status = os.waitpid(pid, 0)
    if status != 0:
        raise SystemExit(f"{binary} {puzzle} failed")
    return order, changed


def main():
    binary, *puzzles = sys.argv[1:]
    found = functions(binary)
    data = variables(binary)
    runs = [reached(binary, puzzle, found, data) for puzzle in puzzles]
    for at in dict.fromkeys(at for order, _ in runs for at in order):
        print(*found[at], sep="\n")
    changed = [name for _, names in runs for name in names]
    for name in dict.fromkeys(changed + [name for _, _, name in sorted(data, key=lambda d: d[1])]):
        print(name)


if __name__ == "__main__":
    main()
