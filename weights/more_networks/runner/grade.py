"""Check an answer of the Sudoku, SATLIB or size-limited maze transformers against its own question.

  python3 runner/looped.py satlib satlib/example_input.txt > answer.txt
  python3 runner/grade.py satlib satlib/example_input.txt answer.txt

No solution file is needed: the answer is tested against the rules of the puzzle. Prints one line and exits with 0 if the
answer is right, 1 if it is wrong and 2 if this cannot tell (UNSAT on a formula with more than MAX_VARS variables, or a
question that is not in the task's form). Only the standard library is used.
"""
import re
import sys

MAX_VARS = 60        # an UNSAT answer is tested by a full search, which is quick up to about this size


def sudoku(question, answer):
    """A finished grid: every row, column and box holds 1 to 9, and every given digit is still there."""
    q = re.findall(r"^[0-9.]{9}$", question, re.M)
    if len(q) != 9:
        return None, "the question has no 9x9 grid"
    a = answer.strip("\n").split("\n")
    if len(a) == 1 and len(a[0]) == 81:                  # sudoku_extreme writes the 81 digits on one line
        a = [a[0][i:i + 9] for i in range(0, 81, 9)]
    if len(a) != 9 or not all(re.fullmatch("[1-9]{9}", row) for row in a):
        return False, "not 9 rows of 9 digits"
    for r in range(9):
        for c in range(9):
            if q[r][c] not in "0." and q[r][c] != a[r][c]:
                return False, f"row {r + 1}, column {c + 1} is {a[r][c]}, but {q[r][c]} was given"
    units = {f"row {i + 1}": a[i] for i in range(9)}
    units.update({f"column {i + 1}": [row[i] for row in a] for i in range(9)})
    units.update({f"box {i + 1}": [a[i // 3 * 3 + k // 3][i % 3 * 3 + k % 3] for k in range(9)] for i in range(9)})
    for name, unit in units.items():
        if len(set(unit)) != 9:
            return False, f"{name} repeats a digit"
    return True, "every row, column and box holds 1 to 9, and the given digits are kept"


def satisfiable(clauses):
    """DPLL: set the forced literals, then branch on a literal of a shortest clause."""
    clauses = [frozenset(c) for c in clauses]
    while True:
        if not clauses:
            return True
        short = min(clauses, key=len)
        if not short:
            return False
        lit = next(iter(short))
        if len(short) > 1 and satisfiable([c - {-lit} for c in clauses if lit not in c]):
            return True
        if len(short) > 1:
            lit = -lit
        clauses = [c - {-lit} for c in clauses if lit not in c]


def sat(question, answer):
    """SAT needs an assignment that satisfies every clause; UNSAT needs a formula without one."""
    head = re.search(r"^p cnf (\d+) (\d+)$", question, re.M)
    if not head:
        return None, 'the question has no "p cnf" line'
    n, m = int(head[1]), int(head[2])
    nums = [int(x) for x in question[head.end():].split()]
    clauses, clause = [], []
    for x in nums:
        if x:
            clause.append(x)
        else:
            clauses.append(clause)
            clause = []
    if clause or len(clauses) != m or any(abs(x) > n for x in nums):
        return None, "the formula does not match its own \"p cnf\" line"
    words = answer.split()
    if words == ["UNSAT"]:
        if n > MAX_VARS:
            return None, f"UNSAT is only checked up to {MAX_VARS} variables"
        return (False, "the formula is satisfiable") if satisfiable(clauses) else (True, "a full search finds no assignment")
    if words[:1] != ["SAT"] or not all(re.fullmatch(r"-?[1-9]\d*", w) for w in words[1:]):
        return False, "neither SAT with an assignment nor UNSAT"
    lits = [int(w) for w in words[1:]]
    if [abs(x) for x in lits] != list(range(1, n + 1)):
        return False, f"not one literal for each of the {n} variables, in order"
    for c in clauses:
        if not set(c) & set(lits):
            return False, f"clause {' '.join(map(str, c))} is not satisfied"
    return True, f"the assignment satisfies all {m} clauses"


def maze(question, answer):
    """The question's maze with a shortest path from S to G marked "o". Any shortest path is right here; the dataset
    accepts only its own, so this can pass an answer that Maze-Hard counts as wrong."""
    q, a = question.strip("\n").split("\n"), answer.strip("\n").split("\n")
    text = "".join(q)
    if len({len(row) for row in q}) != 1 or set(text) - set("# SG") or text.count("S") != 1 or text.count("G") != 1:
        return None, "the question is not a maze with one S and one G"
    if [len(row) for row in a] != [len(row) for row in q]:
        return False, "not the size of the maze"
    path = {(r, c) for r, row in enumerate(a) for c, ch in enumerate(row) if ch == "o"}
    for r, row in enumerate(q):
        for c, ch in enumerate(row):
            if a[r][c] != ch and (ch, a[r][c]) != (" ", "o"):
                return False, f"row {r + 1}, column {c + 1} is {a[r][c]!r}, but the maze has {ch!r}"
    start, goal = ((r, row.index(ch)) for ch in "SG" for r, row in enumerate(q) if ch in row)

    def distance(open_cell):
        dist, queue = {start: 0}, [start]
        for r, c in queue:
            for p in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if p not in dist and 0 <= p[0] < len(q) and 0 <= p[1] < len(q[0]) and open_cell(p):
                    dist[p] = dist[r, c] + 1
                    queue.append(p)
        return dist.get(goal)
    best, steps = distance(lambda p: q[p[0]][p[1]] != "#"), distance(lambda p: p in path or p == goal)
    if best is None:
        return None, "the maze has no path from S to G"
    if steps is None:
        return False, "the marked cells do not join S to G"
    if len(path) + 1 != best:
        return False, f"{len(path)} cells are marked, but a shortest path has {best - 1}"
    return True, f"a shortest path, {best} steps"


TASKS = {"sudoku_extreme": sudoku, "sudoku_loop_limit": sudoku, "satlib": sat,
         **{f"maze_size_{n}k": maze for n in (1, 5, 10, 20, 40)}}


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in TASKS:
        print(f"{__doc__}\ntasks: {' '.join(TASKS)}", file=sys.stderr)
        sys.exit(2)
    question, answer = (open(path, encoding="utf-8", newline="").read() for path in sys.argv[2:])
    right, why = TASKS[sys.argv[1]](question, answer)
    print({True: "right", False: "wrong", None: "cannot tell"}[right] + ": " + why)
    sys.exit({True: 0, False: 1, None: 2}[right])


if __name__ == "__main__":
    main()
