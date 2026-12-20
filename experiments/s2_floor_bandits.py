"""Stage 2: one bandit per segment over a grid of 25 floor prices.

Baselines: no floor, a hand-set $0.50 floor, and the best single floor for all
traffic (tuned with the oracle, so it is the static rule at its very best).

    python -m experiments.s2_floor_bandits
"""
from floorlab.market import Market, Oracle
from floorlab.policies import EpsilonGreedyFloors, StaticFloor, ThompsonFloors, UCBFloors
from floorlab.runner import Regime

from .common import plot_regret, print_rows, run_suite, summarise, write_csv


def main() -> None:
    market = Market()
    oracle = Oracle(market)
    static_floor, _ = oracle.best_static_floor()
    S = market.n_segments
    factories = {
        "No floor": lambda: StaticFloor(0.0, "No floor"),
        "Hand-set $0.50": lambda: StaticFloor(0.5, "Hand-set $0.50"),
        "Best static floor": lambda: StaticFloor(static_floor, "Best static floor"),
        "Epsilon-greedy": lambda: EpsilonGreedyFloors(S, epsilon=0.1),
        "UCB": lambda: UCBFloors(S),
        "Thompson sampling": lambda: ThompsonFloors(S),
    }
    logs = run_suite(factories, [Regime(0, market, oracle)])
    rows = summarise(logs, baseline="Best static floor")
    print_rows(rows)
    write_csv(rows, "s2_floor_bandits.csv")
    plot_regret({k: v for k, v in logs.items() if k != "Hand-set $0.50"},
                "Stage 2: Per-segment bandits vs static floors (mean, 10 seeds)", "s2_regret.png")
    print("wrote results/s2_floor_bandits.csv and figures/s2_regret.png")


if __name__ == "__main__":
    main()
