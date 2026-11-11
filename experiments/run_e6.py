"""Paired pilot/final benchmark for E2 versus E6.

Examples:
    python -m experiments.run_e6 --episodes 5
    python -m experiments.run_e6 --episodes 250 --layouts smallClassic mediumClassic originalClassic
"""

import argparse

from agents.e6_adaptive_expectimax import E6AdaptiveExpectimaxAgent
from agents.e7_fast_adaptive_expectimax import E7FastAdaptiveExpectimaxAgent
from agents.e8_optimized_adaptive_expectimax import E8OptimizedAdaptiveExpectimaxAgent
from agents.fsm_expectimax import FSMGuidedExpectimaxAgent
from evaluator.manual_evaluator import ManualHeuristicEvaluator
from experiments.runner import run_benchmark


def main():
    parser = argparse.ArgumentParser(description="Compare E2, E6, and E7 with paired seeds")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=["smallClassic", "mediumClassic", "originalClassic"],
        choices=["smallClassic", "mediumClassic", "originalClassic"],
    )
    parser.add_argument("--base-seed", type=int, default=3000)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--budget-ms", type=float, default=25.0)
    args = parser.parse_args()

    for layout in args.layouts:
        print(f"\n=== {layout}: {args.episodes} paired episodes (base_seed={args.base_seed}) ===")
        run_benchmark(
            lambda: FSMGuidedExpectimaxAgent(
                evaluator=ManualHeuristicEvaluator(), depth=2, use_fsm=True
            ),
            "E2_FSM_Manual_D2",
            layout,
            num_episodes=args.episodes,
            base_seed=args.base_seed,
        )
        run_benchmark(
            lambda: E6AdaptiveExpectimaxAgent(
                max_depth=args.max_depth,
                internal_deadline_s=args.budget_ms / 1000.0,
            ),
            f"E6_FSM_Adaptive_Manual_{args.budget_ms:g}ms",
            layout,
            num_episodes=args.episodes,
            base_seed=args.base_seed,
        )
        run_benchmark(
            lambda: E7FastAdaptiveExpectimaxAgent(
                max_depth=args.max_depth,
                internal_deadline_s=0.0248,
            ),
            "E7_FSM_FastAdaptive_Manual_24.8ms",
            layout,
            num_episodes=args.episodes,
            base_seed=args.base_seed,
        )

if __name__ == "__main__":
    main()
