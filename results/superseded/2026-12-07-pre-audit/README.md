# Superseded results (made before the December 7, 2026 fixes)

Everything in this folder was produced by `scripts/run_experiments.py` before the project audit of
December 7, 2026. It is kept only as a record of what the audit examined. **Do not use these numbers as findings
and do not combine them with any newer result.** Rerun `python scripts/run_experiments.py` for valid results.

Why they are superseded:

1. **Hands passed the wrong way.** Ages I and III passed each hand to the right neighbour and Age II to the left,
   the reverse of the rulebook (p. 5) given the engine's left/right definitions used for trading. This changes
   the game itself, so every folder here (Monte Carlo or not, including the annealing weights) is affected.
2. **Impossible hidden states in Monte Carlo.** After Halicarnassus built a card from the discard pile, the
   determinization sampler could produce states with a duplicated card or one card too many. Instrumented
   replays showed such samples inside the recorded Monte Carlo decisions (round robins, mixed table, budget sweep).
3. **No held-out evaluation for the Monte Carlo budget.** All tournaments used seeds from 0 upward, so the final
   4-player Monte Carlo (100 simulations) vs greedy games were the same games as the 100-simulation budget sweep
   that informed that budget.
4. **Intervals.** Confidence intervals treated seat rotations of the same deal as independent and could report
   0% ± 0%; time per move was wall-clock under heavy parallel load and had no interval.

The trading fix (an either/or resource card sells one unit per purchase) was already included here.
The folders also reuse the same deals as one another; they were never independent evidence even before the fixes.
