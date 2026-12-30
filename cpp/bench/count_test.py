#!/usr/bin/env python3
"""Count mode (region products, state cache) against --anytime enumeration.

count_test.py <binary> [grids] [seed]
"""
import random
import re
import subprocess
import sys
import tempfile

# Height, width, density, block length; lines past 64 and 128 cells take other paths.
SHAPES = [(8, 8, .5, 1), (10, 10, .45, 1), (12, 9, .4, 1), (7, 20, .4, 2), (20, 7, .5, 1),
          (4, 40, .5, 2), (40, 4, .5, 1), (3, 90, .5, 5), (90, 3, .6, 6), (3, 135, .7, 9), (135, 3, .7, 9)]


def clue(cells):
    return " ".join(str(len(b)) for b in "".join(".#"[c] for c in cells).split(".") if b)


def grid(rng, height, width, density, block):
    if height > width:
        return list(zip(*grid(rng, density=density, block=block, height=width, width=height)))
    rows = [[int(rng.random() < density) for _ in range(width // block + 1)] for _ in range(height)]
    return [[row[c // block] for c in range(width)] for row in rows]


def count(binary, path, *flags):
    try:
        r = subprocess.run([binary, path, *flags], capture_output=True, text=True, timeout=5, check=False)
    except subprocess.TimeoutExpired:
        return None
    m = re.search(r"Found ([\d,]+) solution", r.stdout)
    return m[1] if m else None


def main():
    binary = sys.argv[1]
    grids = int(sys.argv[2]) if len(sys.argv) > 2 else 330
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    compared = many = wrong = 0
    with tempfile.NamedTemporaryFile("w+") as f:
        for i in range(grids):
            shape = SHAPES[i % len(SHAPES)]
            g = grid(rng, *shape)
            text = "\n".join(map(clue, g)) + "\n---\n" + "\n".join(map(clue, zip(*g))) + "\n"
            f.seek(0)
            f.truncate()
            f.write(text)
            f.flush()
            listed = count(binary, f.name, "--anytime", "--max", "200000")
            if listed in (None, "200,000"):
                continue
            compared += 1
            many += listed != "1"
            counted = count(binary, f.name)
            if counted != listed:
                wrong += 1
                print(f"{shape}: counted {counted}, enumerated {listed}\n{text}")
    print(f"{compared} grids compared, {many} with several solutions, {wrong} wrong")
    sys.exit(1 if wrong or not many else 0)


if __name__ == "__main__":
    main()
