# Nonogram Solver — BP-guided decimation + exact search

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Wahyupurnomoaji21/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Wahyupurnomoaji21/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram (paint-by-numbers) solver for make.fun's
**"Build the best nonogram solver, 2 December 2026"** bounty ($150 in USDC).
It answers a whole set of 10 puzzles in one run of `node main.ts`, inside
the 60-second wall budget, with byte-identical output on every run.

## How it works

`main.ts` (Node 22, no dependencies) reads each puzzle from
`$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (`/input` by default) and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`/output` by default): one row
per line, `#` filled and `.` empty.

The solver combines four layers, each feeding the next:

1. **Exact line solving.** For every row and column, a forward/backward
   dynamic program over the clue blocks finds the cells every consistent
   placement agrees on. Lines are re-solved to a fixed point through
   dirty-line worklists.
2. **Probing.** An unknown cell is tried filled and empty; a value that
   contradicts is ruled out, and cells both trials agree on are fixed.
3. **Belief propagation.** A weighted line DP turns each line's clue and
   the current cell beliefs into posterior marginals; row and column
   posteriors are combined (naive Bayes) and iterated with damping, so
   information flows across the whole grid and the most certain cells
   stand out sharply.
4. **Decimation search.** Depth-first search branches on the globally
   most certain cell from the belief-propagation marginals, trying the
   majority value first and propagating at every node, with chronological
   backtracking. Beliefs are refreshed as the search descends.

All budgets are counts of line solves — never the wall clock — so two
runs on the same set write byte-identical answers. If a puzzle exhausts
its budget, the remaining cells are filled by placement majority, so the
answer is always in the stated format.

## Local test

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see [LICENSE](LICENSE).
