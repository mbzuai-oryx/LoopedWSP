"""Right and wrong answers for grade.py. Run with python test_grade.py."""
import contextlib
import io
import itertools
import os
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grade  # noqa: E402

GRID = ["".join(str((r * 3 + r // 3 + c) % 9 + 1) for c in range(9)) for r in range(9)]        # a finished Sudoku
PUZZLE = "Solve this Sudoku:\n" + "\n".join("".join(d if (r + c) % 3 else "0" for c, d in enumerate(row))
                                            for r, row in enumerate(GRID))
MAZE = "S    \n # # \n #  G"
CNF = "Decide whether this 3-SAT formula is satisfiable.\np cnf 3 3\n1 2 3 0\n-1 2 -3 0\n-2 3 1 0"
NEVER = "p cnf 3 8\n" + "\n".join(" ".join(str(s * v) for s, v in zip(signs, (1, 2, 3))) + " 0"
                                  for signs in itertools.product((1, -1), repeat=3))


def swap(rows, r1, c1, r2, c2):
    g = [list(row) for row in rows]
    g[r1][c1], g[r2][c2] = g[r2][c2], g[r1][c1]
    return "\n".join("".join(row) for row in g)


class TestGrade(unittest.TestCase):
    def check(self, task, question, cases):
        for answer, want, reason in cases:
            right, why = task(question, answer)
            self.assertIs(right, want, (answer, why))
            self.assertIn(reason, why)

    def test_sudoku(self):
        blank = PUZZLE[:-81 - 8] + "\n".join(["0" * 9] * 9)
        self.check(grade.sudoku, PUZZLE, [
            ("\n".join(GRID), True, ""), ("".join(GRID), True, ""),
            ("\n".join(GRID[1:] + GRID[:1]), False, "was given"),
            ("", False, "9 rows"), ("\n".join(GRID[:8]), False, "9 rows"), (PUZZLE[19:], False, "9 rows")])
        cyclic = ["".join(str((r + c) % 9 + 1) for c in range(9)) for r in range(9)]
        self.check(grade.sudoku, blank, [
            ("\n".join(cyclic), False, "box 1"), ("\n".join(GRID[:1] * 9), False, "column 1"),
            (swap(GRID, 0, 0, 1, 0), False, "row 1"), ("\n".join(GRID[1:3] + GRID[:1] + GRID[3:]), True, "")])
        self.assertIsNone(grade.sudoku("no grid", "\n".join(GRID))[0])

    def test_sat(self):
        self.check(grade.sat, CNF, [
            ("SAT 1 2 3", True, "all 3"), ("SAT -1 -2 3", True, "all 3"), ("SAT 1 -2 3", False, "clause -1 2 -3"),
            ("UNSAT", False, "satisfiable"), ("UNKNOWN", False, "neither"), ("", False, "neither"),
            ("SAT", False, "each of the 3"), ("SAT 1 2", False, "each of the 3"), ("SAT 1 2 3 -3", False, "each of the 3"),
            ("SAT 1 2 x", False, "neither")])
        self.check(grade.sat, NEVER, [("UNSAT", True, "no assignment"), ("SAT 1 2 3", False, "not satisfied")])
        for question in ("hello", CNF[:-2], CNF + "\n1 2", CNF.replace("cnf 3 3", "cnf 3 4"), CNF.replace("cnf 3 3", "cnf 2 3")):
            self.assertIsNone(grade.sat(question, "SAT 1 2 3")[0], question)
        with patch.object(grade, "MAX_VARS", 2):
            self.assertIsNone(grade.sat(NEVER, "UNSAT")[0])

    def test_search_against_every_assignment(self):
        rng, seen = random.Random(5), set()
        for _ in range(300):
            clauses = [[rng.choice((1, -1)) * v for v in rng.sample(range(1, 7), 3)] for _ in range(rng.randint(18, 40))]
            want = any(all(any((x > 0) == bits[abs(x) - 1] for x in c) for c in clauses)
                       for bits in itertools.product((False, True), repeat=6))
            self.assertEqual(grade.satisfiable(clauses), want)
            seen.add(want)
        self.assertEqual(seen, {True, False})

    def test_maze(self):
        self.check(grade.maze, MAZE, [
            ("Sooo \n #o# \n #ooG", False, "a shortest path has 5"), ("Sooo \n # o \n #  G", False, "row 2, column 4"),
            ("Soooo\n # #o\n #  G", True, "6 steps"), ("Sooo \n # # \n #  G", False, "do not join"),
            (MAZE, False, "do not join"), ("Soooo\n # #o\n # oG", False, "a shortest path has 5"),
            ("Soooo\n # #o\no#  G", False, "a shortest path has 5"), ("Soooo\n # #o", False, "size"),
            ("So oo\n # #o\n #  G", False, "do not join"), ("Soooo\n # #o\n #  S", False, "row 3"), ("", False, "size")])
        self.check(grade.maze, "S  \n # \n  G", [("Soo\n #o\n  G", True, ""), ("S  \no# \nooG", True, "")])
        self.check(grade.maze, "S #\n# #\n# G", [("So#\n#o#\n#oG", True, "")])
        self.check(grade.maze, "S  \n## \n   \n ##\n  G", [("Soo\n##o\nooo\no##\nooG", True, "10 steps")])
        self.check(grade.maze, "  G\n ##\nS  ", [("ooG\no##\nS  ", True, "4 steps")])
        self.check(grade.maze, "S  \n   \n  G", [("Soo\noo \noo ", False, "row 3"), ("Soo\nooo\n  G", False, "a shortest path has 3")])
        for question in ("S#G", "S  ", "S G\n#", "SSG", "S.G"):
            self.assertIsNone(grade.maze(question, question)[0], question)

    def test_command(self):
        with tempfile.TemporaryDirectory() as folder:
            for answer, code, word in (("SAT 1 2 3", 0, "right"), ("SAT 1 -2 3", 1, "wrong"), ("UNSAT", 2, "cannot tell")):
                paths = [os.path.join(folder, name) for name in ("question.txt", "answer.txt")]
                for path, text in zip(paths, (CNF, answer)):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(text)
                out = io.StringIO()
                with patch.object(sys, "argv", ["grade.py", "satlib", *paths]), patch.object(grade, "MAX_VARS", 2), \
                        contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as end:
                    grade.main()
                self.assertEqual((end.exception.code, out.getvalue().split(":")[0]), (code, word))


if __name__ == "__main__":
    unittest.main()
