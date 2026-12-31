from lines import check_line


def load_clues(filename):
    with open(filename) as f:
        content = [x.strip() for x in f]
    cols = []
    rows = []
    for number, line in enumerate(content, 1):
        if not line:
            cols.append([])
        elif line[0] == '#':
            continue
        elif line == '---':
            rows, cols = cols, rows
        else:
            try:
                cols.append([int(x) for x in line.split()])
            except ValueError:
                raise ValueError(f"line {number}: expected numbers separated by spaces, found '{line}'") from None
    return rows, cols


def clues_error(rows, cols):
    """What is wrong with the clues, or None."""
    if not rows or not cols:
        return "expected row clues, a line '---' and column clues"
    for kind, clues, size in ("row", rows, len(cols)), ("column", cols, len(rows)):
        for number, clue in enumerate(clues, 1):
            if not check_line(clue, size):
                return f"{kind} {number} ({' '.join(map(str, clue))}) does not fit in {size} cells"
    in_rows, in_cols = sum(map(sum, rows)), sum(map(sum, cols))
    if in_rows != in_cols:
        return f"the rows fill {in_rows} cells, the columns {in_cols}"
    return None


def clues_valid(rows, cols):
    return clues_error(rows, cols) is None
