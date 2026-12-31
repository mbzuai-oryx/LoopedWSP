"""Run the networks on new random problems of growing size and check every answer.

  python evaluate.py                       every task below, a few seconds
  python evaluate.py chains 63 --n 200     one task, at the sizes given
  python evaluate.py graph 64 --seed 7     other problems

  solved      answers the independent check in run.py accepts: counting the ones, following the links, breadth-first
              search, or a simulator that also wants the fewest moves (hanoi, checker: one problem a size)
  at least    95% lower bound on the share solved for problems made this way. 20 of 20 only shows 86%.
  one loop    the same problems with one loop in place of all of them. If this solves them too, they do not test the loop.
              Most random graph questions are like that, so here they ask for the two nodes farthest apart.

Exits with 1 if a network misses a problem.
"""
import argparse
import math
import random
import sys

import run

SIZES = {"parity": (8, 32, 128), "chains": (4, 16, 63), "graph": (8, 16, 32), "maze": (5, 7), "hanoi": (1, 4, 8),
         "checker": (1, 4, 8)}
PUZZLES = ("hanoi", "checker")


def at_least(right, n, miss=0.05):
    """Exact one-sided lower bound (Clopper-Pearson): the share at which `right` or more of n has a chance of `miss`."""
    lo, hi = 0.0, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        chance = math.fsum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(right, n + 1))
        lo, hi = (p, hi) if chance < miss else (lo, p)
    return lo


def solves(name, net, problem):
    io = net["cfg"]["io"]
    toks = run.prompt(name, io, problem)
    gen = run.generate(net, toks)
    if name in PUZZLES:
        valid, goal, moves, best = run.check(name, int(problem), io, gen)
        return valid and goal and moves == best
    if name == "maze":
        grid = "".join(io["charset"][t[2]] for t in toks)
        return run.maze_check(grid, run.answer(name, io, gen).replace("\n", ""), math.isqrt(len(toks)))[1]
    return run.answer(name, io, gen) == run.truth(name, toks, io)


def one_loop(net):
    rule = {"n": "input", "const": 1, "lin": 0, "div": 1, "log2": 0}
    return {**net, "cfg": {**net["cfg"], "loops": rule}}


def farthest(graph):
    """The same edges, asking for the longest of the shortest paths."""
    edges = [tuple(map(int, e.split(">"))) for e in graph.split("?")[0].split()]
    best = (-1, 0, 0)
    for start in sorted({x for e in edges for x in e}):
        dist, queue = {start: 0}, [start]
        for u in queue:
            for a, b in edges:
                if a == u and b not in dist:
                    dist[b] = dist[u] + 1
                    queue.append(b)
        best = max(best, (dist[queue[-1]], start, queue[-1]))
    return graph.split("?")[0] + "? %d %d" % best[1:]


def problems(name, size, n, seed):
    if name in PUZZLES:
        return [str(size)]
    rng = random.Random(f"{seed} {name} {size}")
    made = [run.random_input(name, size, rng) for _ in range(n)]
    return [farthest(g) for g in made] if name == "graph" else made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", choices=list(SIZES))
    ap.add_argument("sizes", nargs="*", type=int)
    ap.add_argument("--n", type=int, default=20, help="problems per size (default 20)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.n < 1:
        ap.error("--n must be at least 1")
    missed = 0
    print(f"{'task':<9}{'size':>5}{'solved':>10}{'at least':>10}{'one loop':>10}")
    for name in [a.task] if a.task else SIZES:
        net = run.load(name)
        for size in a.sizes or SIZES[name]:
            asked = problems(name, size, a.n, a.seed)
            right, once = (sum(solves(name, m, p) for p in asked) for m in (net, one_loop(net)))
            bound = "-" if name in PUZZLES else f"{at_least(right, len(asked)):.1%}"
            print(f"{name:<9}{size:>5}{f'{right}/{len(asked)}':>10}{bound:>10}{f'{once}/{len(asked)}':>10}", flush=True)
            missed += len(asked) - right
    if missed:
        sys.exit(f"{missed} not solved")


if __name__ == "__main__":
    main()
