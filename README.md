# Nonogram Solver — make.fun entry 3

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Node](https://img.shields.io/badge/node-%3E%3D22-green)](https://nodejs.org/)

Entry 3 for the [nonogram-solver-01-run-20261202 bounty](https://make.fun/c/nonogram-solver-01-run-20261202)
($150 pot, 50 paid places): a deterministic nonogram solver in a single
`main.ts` (Node 22, erasable TypeScript, no dependencies).

## How it works

- **Exact line solving** — every row and column is solved by a
  forward/backward DP over block placements, iterated to a fixed point.
  Scratch buffers are pooled and zero-filled on every call.
- **Counting DP marginals** — the same DP with float counts gives per-cell
  fill probabilities; row and column marginals combine into one belief per
  cell. Beliefs order the probing (most certain cells tried first — a proven
  fix, never a guess) and the DFS branching (likeliest value first, with
  chronological backtracking). Marginal tables are cached per line and only
  recomputed for lines that changed.
- **Min-conflicts local search** — for the big loose puzzles, where
  propagation barely moves: cost is the sum over lines of minimum flips to
  satisfy the clue. Moves are *best-response line repairs* (the valid
  placement minimizing the exact total-cost delta, found by a weighted DP —
  the delta decomposes exactly because each crossing line holds one flipped
  cell), with simulated-annealing uphill acceptance, a tabu list, soft
  restarts from the best grid, and single-cell min-conflicts polishing at
  low cost.

All budgets are counts of work (line solves / moves), never wall time, and
randomness comes only from a fixed-seed LCG, so two runs produce
byte-identical outputs.

## Practice score

600,000 / 1,000,000 on the kit practice set (i001–i006 solved; the four
60–70-side puzzles remain unsolved — probing fixes almost nothing there and
the local search plateaus around cost 160–200). Wall time ~50 s for the
10-puzzle set (limit 60 s).

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see [LICENSE](LICENSE).
