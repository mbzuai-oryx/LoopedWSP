"""Compute counter for the runner. A multiply-add counts as 2, and a causal head is counted like a full one.
`count` uses dense matrix sizes. `sparse_count` uses nonzero weight counts for the same matrix multiplies.

  per loop, per layer:
    projections   2 n d (2 Σd_k + Σd_v)          q, k, v
    scores        2 n² d_k            per head
    softmax       5 n²                per head
    mix           2 n² d_v            per head
    output        2 n (Σd_v) d
    MLP           4 n d d_ff + 3 n d_ff + 2 n d   (two matmuls, bias, relu, bias)
    residuals     2 n d
  once: embedding n d (F - 1); readout 2 n d |alphabet| + n |alphabet|
"""

CAP = 5e15   # FLOPs per prompt


def count(cfg, n, R):
    return _count(cfg, n, R, lambda name, size: size)


def sparse_count(cfg, n, R, weights):
    """Count FLOPs if weight matrix multiplies skip zeros. Other terms match count().

    Pass an open weights.npz archive. Sparse matrices are counted without expanding them.
    """
    import numpy as np

    def nonzeros(name, size):
        if name in weights:
            return np.count_nonzero(weights[name])
        idx = weights[name + ".idx"].astype(np.int64)
        idx = np.where(idx < 0, idx + size, idx)
        # The runner takes the last stored value if an index is repeated.
        _, last = np.unique(idx[::-1], return_index=True)
        return np.count_nonzero(weights[name + ".val"][::-1][last])

    return _count(cfg, n, R, nonzeros)


def _count(cfg, n, R, matrix_size):
    d = cfg["d_model"]
    per_loop = 0
    for l, L in enumerate(cfg["layers"]):
        hs = L["heads"]
        sk, sv = sum(h["dk"] for h in hs), sum(h["dv"] for h in hs)
        ff = L["d_ff"]
        matrices = matrix_size(f"L{l}.W1", d * ff) + matrix_size(f"L{l}.W2", ff * d)
        if hs:
            matrices += sum(matrix_size(f"L{l}.{k}", d * width)
                            for k, width in (("Wq", sk), ("Wk", sk), ("Wv", sv), ("Wo", sv)))
            per_loop += sum(2 * n * n * h["dk"] + 5 * n * n + 2 * n * n * h["dv"] for h in hs)
            per_loop += 2 * n * d
        per_loop += 2 * n * matrices + 3 * n * ff + 2 * n * d + 2 * n * d
    a = len(cfg["alphabet"])
    return int(R * per_loop + n * d * (len(cfg["fields"]) - 1) + 2 * n * matrix_size("out.W", d * a) + n * a)


def main():
    import argparse
    import json
    import os

    import numpy as np

    ap = argparse.ArgumentParser(description="Report dense and sparse FLOPs without running the network.")
    ap.add_argument("net_dir")
    ap.add_argument("n", type=int, help="number of tokens")
    ap.add_argument("R", type=int, help="number of loops")
    a = ap.parse_args()
    if min(a.n, a.R) < 0:
        ap.error("n and R must be non-negative")
    with open(os.path.join(a.net_dir, "network.json")) as f:
        cfg = json.load(f)
    with np.load(os.path.join(a.net_dir, "weights.npz")) as weights:
        print(json.dumps({"flops": count(cfg, a.n, a.R), "sparse_flops": sparse_count(cfg, a.n, a.R, weights)}))


if __name__ == "__main__":
    main()
