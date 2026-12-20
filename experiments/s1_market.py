"""Stage 1: what is a floor worth in this market, and where is the best one?

Prints the segment table, the size of the prize (no floor vs best single floor
vs best floor per segment), and the same comparison for a second-price auction.

    python -m experiments.s1_market
"""
import csv
from pathlib import Path

import numpy as np

from floorlab import plotstyle
from floorlab.market import Market, MarketConfig, Oracle

ROOT = Path(__file__).resolve().parents[1]


def summarise(auction: str) -> tuple[dict, Market, Oracle]:
    market = Market(MarketConfig(auction=auction))
    oracle = Oracle(market)
    none = oracle.rpm(np.zeros(market.n_segments))
    static_floor, static = oracle.best_static_floor()
    per_segment = float(oracle.share @ oracle.best)
    row = {
        "auction": auction,
        "rpm_no_floor": round(none, 4),
        "best_static_floor": round(static_floor, 3),
        "rpm_best_static": round(static, 4),
        "rpm_per_segment_oracle": round(per_segment, 4),
        "static_vs_none": round(static / none - 1, 4),
        "oracle_vs_static": round(per_segment / static - 1, 4),
    }
    return row, market, oracle


def main() -> None:
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    rows = []
    for auction in ("first", "second"):
        row, market, oracle = summarise(auction)
        rows.append(row)
        print(f"{auction}-price: RPM no floor {row['rpm_no_floor']:.3f} | best single floor ${row['best_static_floor']:.2f} "
              f"-> {row['rpm_best_static']:.3f} ({row['static_vs_none']:+.1%}) | best floor per segment "
              f"-> {row['rpm_per_segment_oracle']:.3f} ({row['oracle_vs_static']:+.1%} over the single floor)")
        if auction == "first":
            first_market, first_oracle = market, oracle

    with open(ROOT / "results" / "s1_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    m, o = first_market, first_oracle
    with open(ROOT / "results" / "s1_segments.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["segment", "traffic_share", "median_value_cpm", "mean_bidders", "best_floor",
                    "rpm_no_floor", "rpm_best_floor", "lift"])
        for i, s in enumerate(m.segments):
            w.writerow([s.name, round(m.share[i], 4), round(float(np.exp(m.mu[i])), 3), round(m.lam[i], 2),
                        round(o.best_floor[i], 3), round(o.curves[i, 0], 4), round(o.best[i], 4),
                        round(o.best[i] / o.curves[i, 0] - 1, 4)])

    # Revenue curves for four contrasting segments.
    plotstyle.apply()
    import matplotlib.pyplot as plt

    picks = ["mobile/tier1/banner", "mobile/tier2/banner", "mobile/tier3/banner", "mobile/tier1/video"]
    names = [s.name for s in m.segments]
    static_floor, _ = o.best_static_floor()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, name in enumerate(picks):
        i = names.index(name)
        rel = o.curves[i] / o.curves[i, 0]
        col = plotstyle.SERIES[k]
        ax.plot(o.grid[1:], rel[1:], color=col, label=f"{name} (best ${o.grid[int(np.argmax(rel))]:.2f})")
        j = int(np.argmax(rel))
        ax.plot([o.grid[j]], [rel[j]], "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.axvline(static_floor, color=plotstyle.INK_SECONDARY, linewidth=1, linestyle="--")
    ax.text(static_floor * 1.05, 1.42, f"best single floor ${static_floor:.2f}", color=plotstyle.INK_SECONDARY, fontsize=8)
    ax.axhline(1.0, color=plotstyle.INK_SECONDARY, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 25)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("Floor price (CPM, log scale)")
    ax.set_ylabel("Revenue per impression vs no floor")
    ax.set_title("Stage 1: The best floor differs by segment (first-price, expected revenue)")
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["$0.10", "$0.30", "$1", "$3", "$10"])
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(ROOT / "figures" / "s1_revenue_curves.png")
    print("wrote results/s1_summary.csv, results/s1_segments.csv and figures/s1_revenue_curves.png")


if __name__ == "__main__":
    main()
