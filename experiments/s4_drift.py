"""Stage 4: the market moves. Who notices?

Two shifts halfway through the run (after 300,000 impressions):

* Q4 spike: tier-1 bidder values rise 40% (holiday budgets).
* January drop: every bidder value falls 40% (budgets reset after Q4).

A policy that trusts all its history equally keeps playing floors tuned for the
old market. Forgetting (a discount factor) lets it follow the new one, at the
cost of more exploration while nothing is changing.

    python -m experiments.s4_drift
"""
from floorlab.market import Market, Oracle
from floorlab.policies import PredictedFloor, StaticFloor, ThompsonFloors
from floorlab.runner import Regime

from .common import plot_regret, print_rows, run_suite, summarise, write_csv

SHIFT = 150   # batch index of the shift


def scenarios(market: Market) -> dict[str, Market]:
    return {
        "q4_spike": market.with_changes(value_mult_by_geo={"tier1": 1.4, "tier2": 1.0, "tier3": 1.0}),
        "january_drop": market.with_changes(value_mult_by_geo={"tier1": 0.6, "tier2": 0.6, "tier3": 0.6}),
    }


def main() -> None:
    before = Market()
    oracle_before = Oracle(before)
    static_floor, _ = oracle_before.best_static_floor()
    S = before.n_segments
    factories = {
        "Best static floor": lambda: StaticFloor(static_floor, "Best static floor"),
        "Thompson sampling": lambda: ThompsonFloors(S),
        "Discounted TS": lambda: ThompsonFloors(S, gamma=0.98, name="Discounted TS"),
        "Predicted floor (per format)": lambda: PredictedFloor(before.segments, group="format"),
        # Forgets old bid levels (half-life ~34 batches) and keeps a 3% holdout so levels stay measurable.
        "Predicted floor (adaptive)": lambda: PredictedFloor(before.segments, group="format", level_gamma=0.98,
                                                             min_holdout=0.03, name="Predicted floor (adaptive)"),
    }
    all_rows = []
    for name, after in scenarios(before).items():
        regimes = [Regime(0, before, oracle_before), Regime(SHIFT, after, Oracle(after))]
        logs = run_suite(factories, regimes)
        pre = summarise(logs, baseline="Best static floor", start=0, stop=SHIFT)
        post = summarise(logs, baseline="Best static floor", start=SHIFT, stop=None)
        print(f"\n== {name}: before the shift")
        print_rows(pre)
        print(f"== {name}: after the shift")
        print_rows(post)
        for p_row, q_row in zip(pre, post):
            all_rows.append({
                "scenario": name,
                "policy": p_row["policy"],
                "rpm_before": p_row["rpm"],
                "oracle_before": p_row["oracle_rpm"],
                "rpm_after": q_row["rpm"],
                "rpm_first_120k_after": q_row["rpm_first_120k"],
                "rpm_last_120k_after": q_row["rpm_last_120k"],
                "oracle_after": q_row["oracle_rpm"],
                "share_of_oracle_after": round(q_row["rpm"] / q_row["oracle_rpm"], 3),
            })
        if name == "january_drop":
            plot_regret(logs, "Stage 4: A 40% January drop after 300k impressions (mean, 10 seeds)",
                        "s4_january_drop_regret.png", shift_at=SHIFT)
    write_csv(all_rows, "s4_drift.csv")
    print("wrote results/s4_drift.csv and figures/s4_january_drop_regret.png")


if __name__ == "__main__":
    main()
