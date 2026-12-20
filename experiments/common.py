"""Shared plumbing for the stage 2 to 5 experiments: run policies over seeds, summarise, plot."""
from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np

from floorlab import plotstyle
from floorlab.policies import Policy
from floorlab.runner import Regime, RunLog, run

ROOT = Path(__file__).resolve().parents[1]
N_BATCHES = 300          # 300 batches x 2,000 impressions = 600,000 impressions per run
BATCH = 2000
SEEDS = list(range(1, 11))


def run_suite(factories: dict[str, Callable[[], Policy]], regimes: list[Regime], n_batches: int = N_BATCHES,
              batch: int = BATCH, seeds: list[int] = SEEDS) -> dict[str, list[RunLog]]:
    out = {}
    for name, factory in factories.items():
        out[name] = [run(factory, regimes, n_batches, batch, s) for s in seeds]
    return out


def summarise(logs: dict[str, list[RunLog]], baseline: str, start: int = 0, stop: int | None = None,
              tail: int = 60, head: int = 60) -> list[dict]:
    """One row per policy: RPM over the window, early and late RPM, lift over the baseline, gap closed."""
    base = logs[baseline]
    rows = []
    for name, runs in logs.items():
        rpm = np.array([r.rpm(start, stop) for r in runs])
        base_rpm = np.array([b.rpm(start, stop) for b in base])
        orc = np.array([r.oracle_rpm(start, stop) for r in runs])
        end = stop if stop is not None else len(runs[0].expected)
        early = np.array([r.rpm(start, start + head) for r in runs])
        late = np.array([r.rpm(end - tail, end) for r in runs])
        fill = np.array([r.filled[start:stop].sum() / (r.batch_size * len(r.filled[start:stop])) for r in runs])
        regret = np.array([(r.best[start:stop] - r.expected[start:stop]).sum() / 1000.0 for r in runs])
        lift = rpm / base_rpm - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            closed = (rpm - base_rpm) / (orc - base_rpm)
        rows.append({
            "policy": name,
            "rpm": round(float(rpm.mean()), 4),
            "rpm_sd": round(float(rpm.std(ddof=1)), 4),
            "rpm_first_120k": round(float(early.mean()), 4),
            "rpm_last_120k": round(float(late.mean()), 4),
            "oracle_rpm": round(float(orc.mean()), 4),
            f"lift_vs_{baseline.lower().replace(' ', '_').replace('$', '')}": round(float(lift.mean()), 4),
            "lift_sd": round(float(lift.std(ddof=1)), 4),
            "gap_closed": round(float(np.nanmean(closed)), 3),
            "fill_rate": round(float(fill.mean()), 3),
            "regret_usd": round(float(regret.mean()), 1),
        })
    return rows


def write_csv(rows: list[dict], name: str) -> None:
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_rows(rows: list[dict]) -> None:
    keys = list(rows[0])
    print("  ".join(f"{k:>14s}" if i else f"{k:30s}" for i, k in enumerate(keys)))
    for r in rows:
        print("  ".join(f"{r[k]:>14}" if i else f"{r[k]:30s}" for i, k in enumerate(keys)))


def plot_regret(logs: dict[str, list[RunLog]], title: str, path: str, shift_at: int | None = None) -> None:
    plotstyle.apply()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ends = []
    for k, (name, runs) in enumerate(logs.items()):
        curves = np.vstack([r.cumulative_regret / 1000.0 for r in runs])     # dollars
        imps = np.arange(1, curves.shape[1] + 1) * runs[0].batch_size / 1000.0
        mean = curves.mean(axis=0)
        col = plotstyle.colour(name, k)
        ax.plot(imps, mean, color=col)
        lo, hi = np.percentile(curves, [10, 90], axis=0)
        ax.fill_between(imps, lo, hi, color=col, alpha=0.12, linewidth=0)
        ends.append((name, imps[-1] * 1.02, mean[-1], col))
    if shift_at is not None:
        x = shift_at * BATCH / 1000.0
        ax.axvline(x, color=plotstyle.INK_SECONDARY, linewidth=1, linestyle="--")
        ax.text(x * 1.01, ax.get_ylim()[1] * 0.95, "market shifts", color=plotstyle.INK_SECONDARY, fontsize=8)
    ax.set_xlabel("Impressions (thousands)")
    ax.set_ylabel("Cumulative regret (US$ vs best floor per segment)")
    ax.set_title(title)
    ax.set_xlim(0, imps[-1] * 1.42)
    ax.set_ylim(bottom=0)
    plotstyle.label_line_ends(ax, ends, min_gap_frac=0.055)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / path)
