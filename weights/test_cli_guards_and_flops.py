"""CPU checks for the looped runner, grid bounds and compute counter."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
MORE = HERE / "more_networks"
sys.path[:0] = [str(HERE), str(MORE / "runner")]
import flops  # noqa: E402
import looped  # noqa: E402
import run_grid  # noqa: E402


class TestCliGuardsAndFlops(unittest.TestCase):
    def test_empty_tokens(self):
        path = MORE / "satlib"
        net = looped.load(path)
        for tokenize in (looped.load_tokenizer(path), lambda text: []):
            with self.assertRaisesRegex(ValueError, "input produced no tokens"):
                looped.run(net, tokenize, "")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_torch32_on_cpu(self):
        path = MORE / "clrs_lcs_length"
        net = looped.load(path)
        tokenize = looped.load_tokenizer(path)
        text = (path / "example_input.txt").read_text(encoding="utf-8")
        expected, _ = looped.run(net, tokenize, text, "numpy32")
        with patch("torch.cuda.is_available", return_value=False):
            actual, info = looped.run(net, tokenize, text, "torch32")
        self.assertTrue(expected)
        self.assertEqual(actual, expected)
        self.assertEqual(info["backend"], "torch32")

    def test_grid_bounds(self):
        W = run_grid.load()
        for n in (0, 129):
            with self.assertRaisesRegex(ValueError, f"maze side must be between 1 and 128, got {n}"):
                run_grid.solve(W, ["#" * n] * n)
        with patch.object(sys, "argv", ["run_grid.py", "--random", "129"]):
            with self.assertRaisesRegex(ValueError, "maze side must be between 4 and 128, got 129"):
                run_grid.main()
        self.assertEqual(run_grid.solve(W, ["SG", "##"])[0], ["SG", "##"])

    def test_sparse_count_mixed_storage(self):
        cfg = {"d_model": 2, "fields": ["char"], "alphabet": ["", "x"],
               "layers": [{"heads": [], "d_ff": 2}]}
        weights = {"L0.W1": np.array([[1, 0], [2, 3]]),
                   "L0.W2.shape": np.array([2, 2]),
                   "L0.W2.idx": np.array([0, 0, 3, -1]),
                   "L0.W2.val": np.array([1, 0, 0, 2]),
                   "out.W": np.array([[0, 0], [1, 0]])}
        self.assertEqual(flops.count(cfg, 2, 3), 200)
        self.assertEqual(flops.sparse_count(cfg, 2, 3, weights), 140)

    def test_chess_flops(self):
        path = MORE / "chess_v16"
        cfg = json.loads((path / "network.json").read_text(encoding="utf-8"))
        with np.load(path / "weights.npz") as weights:
            sparse = flops.sparse_count(cfg, 80, 100_000, weights)
        dense = flops.count(cfg, 80, 100_000)
        self.assertEqual(dense, 7_506_850_368_435_200)
        self.assertEqual(sparse, 14_161_648_714_720)
        self.assertLess(sparse, flops.CAP)
        self.assertGreater(dense, flops.CAP)


if __name__ == "__main__":
    unittest.main()
