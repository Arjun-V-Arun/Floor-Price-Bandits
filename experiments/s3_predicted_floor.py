"""Stage 3: predict the bid level, learn the multiplier.

Per-segment bandits (Stage 2) learn each of the 27 segments from scratch, so
rare segments stay noisy for a long time. Here a policy estimates each
segment's bid level from a small unfloored holdout (with partial pooling for
rare segments) and learns a floor multiplier shared across segments.

    python -m experiments.s3_predicted_floor
"""
import numpy as np

from floorlab.market import Market, Oracle
from floorlab.policies import PredictedFloor, StaticFloor, ThompsonFloors
from floorlab.runner import Regime

from .common import plot_regret, print_rows, run_suite, summarise, write_csv


def main() -> None:
    market = Market()
    oracle = Oracle(market)
    static_floor, _ = oracle.best_static_floor()
    S = market.n_segments
    factories = {
        "No floor": lambda: StaticFloor(0.0, "No floor"),
        "Best static floor": lambda: StaticFloor(static_floor, "Best static floor"),
        "Thompson sampling": lambda: ThompsonFloors(S),
        "Predicted floor (shared k)": lambda: PredictedFloor(market.segments, group="shared"),
        "Predicted floor (per format)": lambda: PredictedFloor(market.segments, group="format"),
    }
    logs = run_suite(factories, [Regime(0, market, oracle)])
    rows = summarise(logs, baseline="Best static floor")

    # Long tail: segments with under 1% of traffic each (9 of 27 segments, 3.8% of traffic together).
    rare = market.share < 0.01
    for row in rows:
        runs = logs[row["policy"]]
        row["rare_segments_regret_per_1k"] = round(float(np.mean(
            [r.seg_regret[rare].sum() / r.seg_count[rare].sum() for r in runs])), 4)
        row["common_segments_regret_per_1k"] = round(float(np.mean(
            [r.seg_regret[~rare].sum() / r.seg_count[~rare].sum() for r in runs])), 4)
    print(f"rare segments: {int(rare.sum())} of {S}, {market.share[rare].sum():.1%} of traffic")
    print_rows(rows)
    write_csv(rows, "s3_predicted_floor.csv")
    plot_regret({k: v for k, v in logs.items() if k != "No floor"},
                "Stage 3: Predicted floor vs per-segment Thompson sampling (mean, 10 seeds)", "s3_regret.png")
    print("wrote results/s3_predicted_floor.csv and figures/s3_regret.png")


if __name__ == "__main__":
    main()
