"""Stage 5: prove it with an A/B test, the way a monetization team would.

Control: the best static floor (production today). Treatment: the predicted-
floor policy, starting cold on its half of the traffic. Every impression is
randomly assigned. Then:

* the lift, split into fill rate and price (eCPM),
* two confidence intervals (independent impressions vs paired time blocks),
* how many impressions a test needs to see a 1%, 2%, 5% or 10% lift,
* an A/A check that the interval method does not cry wolf, and what peeking does to it.

    python -m experiments.s5_ab_test
"""
import json
from pathlib import Path

import numpy as np

from floorlab import plotstyle
from floorlab.market import Market, Oracle
from floorlab.policies import PredictedFloor, StaticFloor
from floorlab.stats import aa_false_positive_rate, impressions_needed, lift_ci_block_bootstrap, lift_ci_delta

ROOT = Path(__file__).resolve().parents[1]
N_BATCHES = 200          # 400,000 impressions, about 200,000 per arm
BATCH = 2000
BLOCK = 5                # batches per bootstrap block -> 40 blocks
SEED = 21


def main() -> None:
    market = Market()
    oracle = Oracle(market)
    static_floor, _ = oracle.best_static_floor()
    control = StaticFloor(static_floor)
    treatment = PredictedFloor(market.segments, group="format", level_gamma=0.98, min_holdout=0.03)

    rng_imps = np.random.default_rng(SEED)
    rng_split = np.random.default_rng(SEED + 1)
    rng_pol = np.random.default_rng(SEED + 2)
    rev = {"t": [], "c": []}
    exp = {"t": [], "c": []}
    batch_of = {"t": [], "c": []}
    for b in range(N_BATCHES):
        imps = market.draw(BATCH, rng_imps)
        is_t = rng_split.random(BATCH) < 0.5
        floors = np.empty(BATCH)
        floors[~is_t] = control.choose(imps.seg[~is_t], rng_pol)
        floors[is_t] = treatment.choose(imps.seg[is_t], rng_pol)
        r = market.revenue(imps, floors)
        treatment.update(imps.seg[is_t], floors[is_t], r[is_t])
        e = oracle.expected(imps.seg, floors)
        for arm, mask in (("t", is_t), ("c", ~is_t)):
            rev[arm].append(r[mask])
            exp[arm].append(e[mask])
            batch_of[arm].append(np.full(mask.sum(), b))
    rev = {k: np.concatenate(v) for k, v in rev.items()}
    exp = {k: np.concatenate(v) for k, v in exp.items()}
    batch_of = {k: np.concatenate(v) for k, v in batch_of.items()}

    out: dict = {"impressions": {k: len(v) for k, v in rev.items()}}
    rpm = {k: float(v.mean()) for k, v in rev.items()}
    fill = {k: float((v > 0).mean()) for k, v in rev.items()}
    ecpm = {k: float(v[v > 0].mean()) for k, v in rev.items()}
    out["rpm"] = rpm
    out["fill_rate"] = fill
    out["ecpm"] = ecpm
    out["true_lift_from_oracle"] = float(exp["t"].mean() / exp["c"].mean() - 1)

    point, lo, hi = lift_ci_delta(rev["t"], rev["c"])
    out["lift_delta_method"] = {"lift": point, "lo": lo, "hi": hi}
    blocks = batch_of["t"].max() // BLOCK + 1
    sums = {}
    for arm in ("t", "c"):
        blk = batch_of[arm] // BLOCK
        sums[arm] = (np.bincount(blk, weights=rev[arm], minlength=blocks), np.bincount(blk, minlength=blocks))
    bp, blo, bhi = lift_ci_block_bootstrap(*sums["t"], *sums["c"], rng=np.random.default_rng(5))
    out["lift_block_bootstrap"] = {"lift": bp, "lo": blo, "hi": bhi, "blocks": int(blocks)}

    # Learning cost: lift in the first quarter vs the last quarter of the test.
    q = N_BATCHES // 4
    for label, sel in (("first_quarter", lambda b: b < q), ("last_quarter", lambda b: b >= N_BATCHES - q)):
        mt = rev["t"][sel(batch_of["t"])].mean()
        mc = rev["c"][sel(batch_of["c"])].mean()
        out[f"lift_{label}"] = float(mt / mc - 1)
        et = exp["t"][sel(batch_of["t"])].mean()
        ec = exp["c"][sel(batch_of["c"])].mean()
        out[f"true_lift_{label}"] = float(et / ec - 1)

    # Power: impressions per arm to detect a relative lift (control's mean and sd).
    mu, sd = float(rev["c"].mean()), float(rev["c"].std(ddof=1))
    out["control_cv"] = sd / mu
    out["impressions_per_arm_needed"] = {f"{int(p * 100)}%": impressions_needed(mu, sd, p) for p in (0.01, 0.02, 0.05, 0.10)}

    # A/A: does the interval method cry wolf? Fresh control-only traffic.
    aa_imps = market.draw(400_000, np.random.default_rng(99))
    aa_rev = market.revenue(aa_imps, np.full(len(aa_imps), static_floor))
    rng_aa = np.random.default_rng(7)
    out["aa_false_positive_rate_one_look"] = aa_false_positive_rate(aa_rev, rng_aa, reps=400, looks=1)
    out["aa_false_positive_rate_20_peeks"] = aa_false_positive_rate(aa_rev, rng_aa, reps=400, looks=20)

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "s5_ab_test.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))

    # Cumulative lift over the test with a delta-method band, against the true lift.
    plotstyle.apply()
    import matplotlib.pyplot as plt

    checkpoints = np.arange(10, N_BATCHES + 1, 5)
    est, los, his = [], [], []
    for c in checkpoints:
        p_, l_, h_ = lift_ci_delta(rev["t"][batch_of["t"] < c], rev["c"][batch_of["c"] < c])
        est.append(p_)
        los.append(l_)
        his.append(h_)
    x = checkpoints * BATCH / 1000.0
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    col = plotstyle.colour("Predicted floor (per format)")
    ax.fill_between(x, np.array(los) * 100, np.array(his) * 100, color=col, alpha=0.18, linewidth=0)
    ax.plot(x, np.array(est) * 100, color=col)
    ax.axhline(out["true_lift_from_oracle"] * 100, color=plotstyle.INK, linewidth=1, linestyle="--")
    ax.text(x[-1], out["true_lift_from_oracle"] * 100 + 0.8, "true lift over the test", ha="right",
            color=plotstyle.INK_SECONDARY, fontsize=8)
    ax.axhline(0, color=plotstyle.INK_SECONDARY, linewidth=0.8)
    ax.set_xlabel("Impressions in the test so far (thousands, both arms)")
    ax.set_ylabel("Estimated RPM lift (%)")
    ax.set_title("Stage 5: Predicted floor vs best static floor, cumulative lift with 95% interval")
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "s5_ab_lift.png")
    print("wrote results/s5_ab_test.json and figures/s5_ab_lift.png")


if __name__ == "__main__":
    main()
