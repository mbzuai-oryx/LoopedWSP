# More transformers Claude wrote

Each transformer here was written by a fresh Claude Code session (Claude Opus 5.5) from a plain description of the
task, which is in [`prompts/`](../../prompts/). Each one ran once on its test set.

| Folder | Task | Test result |
|---|---|---|
| `sudoku_extreme/` | Sudoku-Extreme | 141,040 of 141,040 puzzles solved |
| `sudoku_loop_limit/` | Sudoku-Extreme, written with at most 1,000 loops | 10,000 of the first 10,000 solved |
| `graphwalks/` | GraphWalks, prompts of 256K to 1M tokens | 100% F1 on 200 problems |
| `clrs_scc/` | CLRS-Text, strongly connected components | 9,300 of 9,300 (100%) |
| `clrs_mst_prim/` | CLRS-Text, minimum spanning tree (Prim) | 16,269 of 16,400 (99.2%); the other 131 are different minimum spanning trees of the same total weight |
| `clrs_lcs_length/` | CLRS-Text, longest common subsequence | 6,000 of 6,000 (100%) |
| `satlib/` | SATLIB random 3-SAT (uf20-91, uf50-218, uuf50-218) | 2,700 of 2,700 (100%) |
| `planbench_blocksworld/` | PlanBench Blocksworld | 400 of 400 valid plans |
| `planbench_mystery_blocksworld/` | PlanBench Mystery Blocksworld | 400 of 400 valid plans |
| `planbench_logistics/` | PlanBench Logistics | 200 of 200 valid plans |
| `maze_size_1k/` | Maze-Hard, written with at most 1,000 weights: 928 | 1,000 of 1,000 |
| `maze_size_5k/` | Maze-Hard, written with at most 5,000 weights: 4,359 | 1,000 of 1,000 |
| `maze_size_10k/` | Maze-Hard, written with at most 10,000 weights: 4,380 | 1,000 of 1,000 |
| `maze_size_20k/` | Maze-Hard, written with at most 20,000 weights: 7,682 | 1,000 of 1,000 |
| `maze_size_40k/` | Maze-Hard, written with at most 40,000 weights: 8,876 | 1,000 of 1,000 |

## Chess

`chess_v13/`, `chess_v14/`, `chess_v15/` and `chess_v16/` play chess. Claude wrote every weight with code, with no
training. One loop of the block is one step of an alpha-beta search (the method classic chess engines use), so more
loops search deeper. When the search stops, it scores a position by the value of each side's pieces, a bonus or
penalty for the square each piece stands on (tables written by hand), and a bonus for every square its knights,
bishops, rooks and queens can reach. None of these numbers was fitted to games.

- **Input:** the board as 64 characters (a8 to h8, then a7 to h7, down to a1 to h1, with `.` for an empty square),
  the side to move (`w` or `b`), four castling characters (`K`, `Q`, `k`, `q` or `-`) and the en-passant square (two
  characters, or `--`). The last three moves can follow (4 characters each, oldest first), for repetitions.
- **Answer:** the move, such as `g1f3`.
- **Size:** 461 to 471 million weights, of which 158,639 to 160,878 are nonzero. Most of the size is a table of 65,536
  searched positions kept inside the network.
- **Loops:** `network.json` sets 100,000 loops a move. The results below used more. The runner's `--loops`
  option sets another number.

| Folder | Loops a move | Elo (95% interval) | Time a move, C program, one CPU core |
|---|---|---|---|
| `chess_v14/` | 3,000,000 | 2,825 (2,808–2,842) | 0.23 s |
| `chess_v16/` | 8.9 million | 2,944 (2,927–2,962) | 0.74 s |
| `chess_v16/` | 17.7 million | 2,970 (2,958–2,982) | 1.46 s |
| `chess_v16/` | 27.8 million | 2,980 (2,963–2,997) | 2.30 s |
| `chess_v13/` | 1,000,000,000 | 3,009 (2,986–3,031) | about 83 s |

`chess_v15/` came between v14 and v16: 2,946 (2,931–2,962) at 27.8 million loops.

- **Elo** is fitted from games against Stockfish 17.1 at its fixed strength levels (2,000 to 3,190).
- **The games** were played by a C program that runs the same search as the transformer, loop for loop, and the
  times are that program's on one CPU core.
- **Running them:** the runner below runs them, but deep searches are slow on a CPU (30 loops take about
  2 × 10^12 operations).

## Run

Each folder holds one transformer (`network.json`, `weights.npz`, `tokenizer.py`) and `example_input.txt`, one
problem from its dataset. To run a transformer, give the runner its folder and an input file:

```
cd weights/more_networks
python3 runner/looped.py <folder> <input file>
```

For example, each of these runs one transformer on its example input:

```
python3 runner/looped.py clrs_lcs_length clrs_lcs_length/example_input.txt
python3 runner/looped.py clrs_mst_prim clrs_mst_prim/example_input.txt
python3 runner/looped.py clrs_scc clrs_scc/example_input.txt
python3 runner/looped.py planbench_blocksworld planbench_blocksworld/example_input.txt
python3 runner/looped.py planbench_mystery_blocksworld planbench_mystery_blocksworld/example_input.txt
python3 runner/looped.py planbench_logistics planbench_logistics/example_input.txt
python3 runner/looped.py satlib satlib/example_input.txt
python3 runner/looped.py graphwalks graphwalks/example_input.txt
python3 runner/looped.py sudoku_extreme sudoku_extreme/example_input.txt
python3 runner/looped.py sudoku_loop_limit sudoku_loop_limit/example_input.txt
python3 runner/looped.py maze_size_1k maze_size_1k/example_input.txt
python3 runner/looped.py chess_v16 chess_v16/example_input.txt --loops 30
```

The runner prints the answer. It needs Python 3 and numpy. GraphWalks is scored on the set of nodes in the answer, and its
transformer writes each node once per 4-character piece of its ID, so every node appears four times. The CLRS-Text and PlanBench examples take seconds on a
laptop. Sudoku and the mazes run thousands of loops and take minutes; on a GPU, add `--backend torch64`.

`clrs_mst_prim` and `maze_size_1k` need float64: with `--backend numpy32` both give a wrong answer on their example
input. Use `numpy` or `torch64` for them.

## Check an answer

`runner/grade.py` tests an answer of the Sudoku, SATLIB and size-limited maze transformers against its own question:

```
python3 runner/looped.py satlib satlib/example_input.txt > answer.txt
python3 runner/grade.py satlib satlib/example_input.txt answer.txt
```

It prints `right`, `wrong` or `cannot tell`, with the reason. It needs no solution file: a Sudoku grid has to follow the
rules and keep the given digits, `SAT` has to satisfy every clause, `UNSAT` is tested by a full search, and a maze path has
to be a shortest one. Maze-Hard accepts only its own shortest path, so this check is a little looser than the scores above.
