# E6: FSM + Manual Heuristic + Adaptive Expectimax

E6 keeps the E2 components that performed well in the pilot:

- `ModeFSM` with the same four modes and soft action guidance.
- `ManualHeuristicEvaluator` at Expectimax leaves.
- Uniform chance nodes for Berkeley `RandomGhost` agents.

The new component is iterative deepening (depth 1 through `max_depth`). E6
commits an action only after an entire depth iteration has completed. If the
deadline interrupts an iteration, it returns the best action from the last
completed iteration. If no iteration completes, it falls back to the first
root action in E2's FSM-guided ordering.

## Time budget

The pilot runner uses a 25 ms internal budget by default, leaving 15 ms from
the 40 ms external action budget for Python/runtime overhead. This is a soft
wall-clock budget, not a hard real-time guarantee: Python scheduling, garbage
collection, and individual state-copy/evaluation operations can still create
occasional outliers above 40 ms. The runner records those violations.

The benchmark wrapper also clears Berkeley's `GameState.explored` debug set at
decision boundaries. That set otherwise retains simulated search states across
a game and can cause unnecessary memory growth. This changes no game rules or
agent observations and is applied equally to E2 and E6.

## Run paired pilot

From the repository root:

```bash
python -m experiments.run_e6 --episodes 5
```

Run the final evaluation only after tuning is complete:

```bash
python -m experiments.run_e6 --episodes 250 --layouts smallClassic mediumClassic originalClassic
```

Both agents receive the same episode seeds (`base_seed + episode_index`) and
use the same Berkeley engine, layouts, RandomGhosts, reward, and telemetry.

## Pilot observation

In the initial five-seed smoke test, E6 reached 100% wins on both
`smallClassic` and `mediumClassic`. Its mean reward was close to E2; the small
sample is not evidence of statistical superiority. E6 uses substantially more
of the decision-time budget. Evaluate the saved per-episode CSVs, especially
paired reward differences, win-rate confidence intervals, and deadline
violations, before claiming an improvement.
