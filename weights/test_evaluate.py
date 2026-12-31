"""Checks of evaluate.py. Run with python test_evaluate.py."""
import contextlib
import io
import unittest
from unittest.mock import patch

import evaluate


def table(*args):
    out, code = io.StringIO(), None
    with contextlib.redirect_stdout(out):
        try:
            evaluate.main(list(args))
        except SystemExit as e:
            code = e.code
    return [line.split() for line in out.getvalue().splitlines()[1:]], code


class TestEvaluate(unittest.TestCase):
    def test_at_least(self):
        for right, n, want in ((20, 20, 0.05 ** (1 / 20)), (1, 1, 0.05), (0, 20, 0.0), (1, 2, 1 - 0.95 ** 0.5),
                               (19, 20, 0.7839), (200, 200, 0.05 ** (1 / 200))):
            self.assertAlmostEqual(evaluate.at_least(right, n), want, places=4)

    def test_problems_repeat_only_with_the_seed(self):
        for name, size in (("parity", 64), ("chains", 16), ("graph", 16), ("maze", 9)):
            first = evaluate.problems(name, size, 5, 0)
            self.assertEqual(first, evaluate.problems(name, size, 5, 0))
            self.assertNotEqual(first, evaluate.problems(name, size, 5, 1))
            self.assertEqual(len(set(first)), 5)

    def test_farthest(self):
        for graph, want in (("0>1 1>2 2>3 0>3 ? 0 1", "0>1 1>2 2>3 0>3 ? 1 3"),
                            ("5>4 4>3 3>5 7>5 ? 5 5", "5>4 4>3 3>5 7>5 ? 7 3"),
                            ("1>2 2>3 3>4 ? 4 1", "1>2 2>3 3>4 ? 1 4")):
            self.assertEqual(evaluate.farthest(graph), want)
        for graph in evaluate.problems("graph", 16, 5, 0):
            self.assertEqual(evaluate.farthest(graph), graph)

    def test_solved_and_one_loop(self):
        for name, size in (("parity", "33"), ("chains", "20"), ("graph", "16"), ("maze", "7"), ("hanoi", "4"),
                           ("checker", "3")):
            (row,), code = table(name, size, "--n", "6")
            n = 1 if name in evaluate.PUZZLES else 6
            self.assertEqual((row[:3], code), ([name, size, f"{n}/{n}"], None))
            self.assertLess(int(row[4].split("/")[0]), n, name)

    def test_wrong_answers_are_missed(self):
        real = evaluate.run.generate

        def last_differs(net, toks):
            gen = real(net, toks) or [0]                 # one loop can end without an answer
            return gen[:-1] + [gen[-1] + 1 if gen[-1] == 0 else gen[-1] - 1]
        for name, size in (("parity", "8"), ("chains", "4"), ("graph", "8"), ("maze", "5"), ("hanoi", "3"),
                           ("checker", "2")):
            with patch.object(evaluate.run, "generate", last_differs):
                (row,), code = table(name, size, "--n", "3")
            n = 1 if name in evaluate.PUZZLES else 3
            self.assertEqual((row[2], code), (f"0/{n}", f"{n} not solved"), name)

    def test_longer_solutions_are_missed(self):
        with patch.object(evaluate.run, "check", return_value=(True, True, 9, 7)):
            self.assertEqual(table("hanoi", "3")[1], "1 not solved")
        with patch.object(evaluate.run, "maze_check", return_value=(True, False, False)):
            self.assertEqual(table("maze", "5", "--n", "2")[1], "2 not solved")


if __name__ == "__main__":
    unittest.main()
