#!/usr/bin/env python3
"""ann.py PERF-DATA SYMBOL-SUBSTRING [min% [context]]: a function's hottest instructions"""
import re
import subprocess
import sys


def perf(*args):
    return subprocess.run(["perf", *args], capture_output=True, text=True, check=True).stdout


def main():
    data, wanted = sys.argv[1:3]
    least = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    context = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    report = perf("report", "-i", data, "--stdio", "--no-children", "-F", "symbol")
    symbol = next(line.split("] ", 1)[1].strip() for line in report.splitlines() if "[.]" in line and wanted in line)
    listing = perf("annotate", "-i", data, "--stdio", "--no-source", "-s", symbol)
    code = [(float(m[1]), m[2]) for m in (re.match(r"\s+(\d+\.\d+)\s+:\s+(.*)", line) for line in listing.splitlines()) if m]
    hot = [i for i, (share, _) in enumerate(code) if share >= least]
    shown = sorted({j for i in hot for j in range(max(0, i - context), i + 1)})
    for before, j in zip([None, *shown], shown):
        if before is not None and j != before + 1:
            print("   ...")
        print(f"{code[j][0]:6.2f} {j:5d} {re.sub('<.*', '', code[j][1])[:80]}")
    print(f"{symbol[:80]}: {len(code)} instructions, shown {sum(code[j][0] for j in shown):.1f}%")


if __name__ == "__main__":
    main()
