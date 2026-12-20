"""Run a policy against the simulated market and score it against the oracle.

Every policy sees the same impression stream for a given seed (common random
numbers), so differences between policies come from their decisions, not from
one of them drawing luckier traffic.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .market import Market, Oracle
from .policies import Policy


@dataclass
class Regime:
    """The market from batch `start` onwards (Stage 4 uses two regimes to model a shift)."""

    start: int
    market: Market
    oracle: Oracle


@dataclass
class RunLog:
    name: str
    seed: int
    batch_size: int
    revenue: np.ndarray        # realised revenue per batch
    expected: np.ndarray       # expected revenue of the floors chosen, per batch
    best: np.ndarray           # expected revenue of the oracle floors, per batch
    filled: np.ndarray         # impressions sold, per batch
    seg_regret: np.ndarray     # expected revenue lost per segment over the run
    seg_count: np.ndarray      # impressions per segment over the run

    def rpm(self, start: int = 0, stop: int | None = None, realised: bool = False) -> float:
        """Revenue per impression in CPM terms (= RPM) over batches [start, stop)."""
        arr = self.revenue if realised else self.expected
        sl = slice(start, stop)
        return float(arr[sl].sum() / (self.batch_size * len(arr[sl])))

    def oracle_rpm(self, start: int = 0, stop: int | None = None) -> float:
        sl = slice(start, stop)
        return float(self.best[sl].sum() / (self.batch_size * len(self.best[sl])))

    @property
    def cumulative_regret(self) -> np.ndarray:
        return np.cumsum(self.best - self.expected)


def run(policy_factory: Callable[[], Policy], regimes: list[Regime], n_batches: int, batch_size: int,
        seed: int) -> RunLog:
    rng_imps = np.random.default_rng(seed)
    rng_policy = np.random.default_rng(seed + 10_000)
    policy = policy_factory()
    S = regimes[0].market.n_segments
    out = {k: np.zeros(n_batches) for k in ("revenue", "expected", "best", "filled")}
    seg_regret = np.zeros(S)
    seg_count = np.zeros(S)
    for b in range(n_batches):
        regime = [r for r in regimes if r.start <= b][-1]
        imps = regime.market.draw(batch_size, rng_imps)
        floors = policy.choose(imps.seg, rng_policy)
        revenue = regime.market.revenue(imps, floors)
        policy.update(imps.seg, floors, revenue)
        exp = regime.oracle.expected(imps.seg, floors)
        best = regime.oracle.best[imps.seg]
        out["revenue"][b] = revenue.sum()
        out["expected"][b] = exp.sum()
        out["best"][b] = best.sum()
        out["filled"][b] = np.count_nonzero(revenue)
        seg_regret += np.bincount(imps.seg, weights=best - exp, minlength=S)
        seg_count += np.bincount(imps.seg, minlength=S)
    return RunLog(name=policy.name, seed=seed, batch_size=batch_size, seg_regret=seg_regret,
                  seg_count=seg_count, **out)
