"""Stage 0: reproduce the tutorial result.

Five ad creatives with click-through rates of 4% to 8%. Which policy finds the
best creative with the least wasted traffic?

    python -m experiments.s0_bernoulli
"""
import csv
from pathlib import Path

import numpy as np

from floorlab import plotstyle
from floorlab.bandits import UCB1, BetaThompson, EpsilonGreedy, run_bernoulli

PROBS = np.array([0.04, 0.05, 0.06, 0.07, 0.08])
HORIZON = 20_000
RUNS = 40
SEED = 7

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    curves = {
        "Epsilon-greedy": run_bernoulli(EpsilonGreedy, PROBS, HORIZON, RUNS, SEED, epsilon=0.1),
        "UCB": run_bernoulli(UCB1, PROBS, HORIZON, RUNS, SEED),
        "Thompson sampling": run_bernoulli(BetaThompson, PROBS, HORIZON, RUNS, SEED),
    }

    rows = []
    for name, c in curves.items():
        final = c[:, -1]
        half = c[:, HORIZON // 2 - 1]
        rows.append(
            {
                "policy": name,
                "regret_at_10k_mean": round(float(half.mean()), 1),
                "regret_at_20k_mean": round(float(final.mean()), 1),
                "regret_at_20k_sd": round(float(final.std(ddof=1)), 1),
                # Regret added in the second half: linear growth means this stays as large as the first half.
                "second_half_share": round(float((final - half).mean() / final.mean()), 2),
            }
        )
        print(f"{name:18s} regret@10k {half.mean():7.1f}   regret@20k {final.mean():7.1f} +/- {final.std(ddof=1):.1f}")

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "s0_bernoulli.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plotstyle.apply()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    t = np.arange(1, HORIZON + 1)
    ends = []
    for name, c in curves.items():
        mean = c.mean(axis=0)
        lo, hi = np.percentile(c, [10, 90], axis=0)
        col = plotstyle.colour(name)
        ax.plot(t, mean, color=col)
        ax.fill_between(t, lo, hi, color=col, alpha=0.15, linewidth=0)
        ends.append((name, t[-1] * 1.01, mean[-1], col))
    ax.set_xlabel("Impressions")
    ax.set_ylabel("Cumulative regret (expected clicks lost)")
    ax.set_title("Stage 0: Five creatives, CTR 4% to 8% (mean and 10th to 90th percentile, 40 runs)")
    ax.set_xlim(0, HORIZON * 1.22)
    plotstyle.label_line_ends(ax, ends)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "s0_bernoulli_regret.png")
    print("wrote results/s0_bernoulli.csv and figures/s0_bernoulli_regret.png")


if __name__ == "__main__":
    main()
