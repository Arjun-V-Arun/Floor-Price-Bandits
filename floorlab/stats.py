"""Stage 5: measuring a revenue lift like a monetization team.

Impression-level revenue is awkward data: most of it is a spike at zero
(unsold) plus a long right tail, so averages are noisy and intervals need care.
These helpers cover the three questions asked of every floor test:

1. What is the lift, and how sure are we?   -> delta-method and block-bootstrap intervals
2. How long must the test run?             -> impressions needed for a given lift
3. Would we fool ourselves?                -> A/A false-positive rate, with and without peeking
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

_Z = NormalDist()


def lift_ci_delta(treat: np.ndarray, control: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    """Relative lift mean(treat)/mean(control) - 1 with a delta-method interval.

    For R = X_bar / Y_bar from independent samples,
        Var(R) ~= R^2 * (Var(X) / (n_x mu_x^2) + Var(Y) / (n_y mu_y^2)).
    Assumes impressions are independent, which is fine in an A/A test and
    optimistic when the treatment is still learning (its mean drifts over time).
    """
    mt, mc = treat.mean(), control.mean()
    ratio = mt / mc
    var = ratio**2 * (treat.var(ddof=1) / (len(treat) * mt**2) + control.var(ddof=1) / (len(control) * mc**2))
    z = _Z.inv_cdf(1 - alpha / 2)
    half = z * np.sqrt(var)
    return ratio - 1, ratio - 1 - half, ratio - 1 + half


def lift_ci_block_bootstrap(t_sum: np.ndarray, t_n: np.ndarray, c_sum: np.ndarray, c_n: np.ndarray,
                            rng: np.random.Generator, n_boot: int = 4000, alpha: float = 0.05
                            ) -> tuple[float, float, float]:
    """Paired block bootstrap over time blocks.

    Inputs are per-block revenue sums and impression counts for each arm. Whole
    blocks are resampled, the same blocks for both arms, which keeps any
    time pattern (learning, day-parting, autocorrelation) inside the resample
    instead of pretending each impression is independent.
    """
    k = len(t_sum)
    idx = rng.integers(0, k, size=(n_boot, k))
    rt = t_sum[idx].sum(axis=1) / t_n[idx].sum(axis=1)
    rc = c_sum[idx].sum(axis=1) / c_n[idx].sum(axis=1)
    boot = rt / rc - 1
    point = (t_sum.sum() / t_n.sum()) / (c_sum.sum() / c_n.sum()) - 1
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def impressions_needed(mean: float, sd: float, rel_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Impressions per arm to detect a relative lift with a two-sided z-test.

    n = 2 (z_{1-alpha/2} + z_{power})^2 sd^2 / (rel_lift * mean)^2
    """
    z = _Z.inv_cdf(1 - alpha / 2) + _Z.inv_cdf(power)
    return int(np.ceil(2 * z**2 * sd**2 / (rel_lift * mean) ** 2))


def aa_false_positive_rate(revenue: np.ndarray, rng: np.random.Generator, reps: int = 500, looks: int = 1,
                           alpha: float = 0.05) -> float:
    """Split one arm's revenue in half at random, many times, and count 'significant' differences.

    looks=1 tests once at the end; looks>1 tests after every 1/looks of the data
    and stops at the first significant result (peeking). The honest answer for
    looks=1 is about alpha.
    """
    n = len(revenue)
    z_crit = _Z.inv_cdf(1 - alpha / 2)
    checkpoints = np.linspace(n / looks, n, looks).astype(int)
    hits = 0
    for _ in range(reps):
        a = rng.random(n) < 0.5
        x, y = np.where(a, revenue, 0.0), np.where(a, 0.0, revenue)
        x2, y2 = x * x, y * y
        ca, cb = np.cumsum(a), np.cumsum(~a)
        sx, sy, sx2, sy2 = np.cumsum(x), np.cumsum(y), np.cumsum(x2), np.cumsum(y2)
        for c in checkpoints:
            i = c - 1
            na, nb = ca[i], cb[i]
            ma, mb = sx[i] / na, sy[i] / nb
            va = sx2[i] / na - ma**2
            vb = sy2[i] / nb - mb**2
            z = (ma - mb) / np.sqrt(va / na + vb / nb)
            if abs(z) > z_crit:
                hits += 1
                break
    return hits / reps
