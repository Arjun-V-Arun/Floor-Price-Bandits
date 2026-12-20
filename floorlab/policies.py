"""Stages 2 to 4: floor-setting policies.

Every policy answers two calls, once per batch of traffic:

    floors = policy.choose(seg, rng)        # one floor per impression
    policy.update(seg, floors, revenue)     # what each impression paid (0 = unsold)

Batches, not single impressions, because real floor rules are pushed to the ad
server every few minutes; the policy learns from what came back in between.

Stage 2 policies treat each segment as its own bandit whose arms are a grid of
floor prices. Stage 3 adds a policy that predicts each segment's bid level and
learns one shared multiplier on top of it. Stage 4 adds forgetting (discount
factor gamma) so a policy can follow a market that moves.
"""
from __future__ import annotations

import numpy as np

from .market import FORMATS, GEOS, Segment

# 25 arms: no floor plus 24 log-spaced floors from $0.10 to $20 CPM.
FLOOR_GRID = np.concatenate([[0.0], np.geomspace(0.1, 20.0, 24)])


class Policy:
    name = "policy"

    def choose(self, seg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def update(self, seg: np.ndarray, floors: np.ndarray, revenue: np.ndarray) -> None:
        pass


class StaticFloor(Policy):
    """The same floor for every impression: what most publishers start with."""

    def __init__(self, floor: float, name: str | None = None) -> None:
        self.floor = float(floor)
        self.name = name or f"Static ${floor:.2f}"

    def choose(self, seg, rng):
        return np.full(len(seg), self.floor)


# ---------------------------------------------------------------------------------------
# Running statistics shared by the bandits: count, sum and sum of squares per cell.
# ---------------------------------------------------------------------------------------


class CellStats:
    """Sufficient statistics for the mean and variance of reward in each (row, arm) cell.

    gamma < 1 shrinks every count and sum each batch, so old evidence fades with
    a half-life of log(0.5)/log(gamma) batches.
    """

    def __init__(self, rows: int, arms: int, gamma: float = 1.0) -> None:
        self.n = np.zeros((rows, arms))
        self.s = np.zeros((rows, arms))
        self.ss = np.zeros((rows, arms))
        self.gamma = gamma

    def decay(self) -> None:
        if self.gamma < 1.0:
            self.n *= self.gamma
            self.s *= self.gamma
            self.ss *= self.gamma

    def add(self, row: np.ndarray, arm: np.ndarray, reward: np.ndarray) -> None:
        rows, arms = self.n.shape
        idx = row * arms + arm
        size = rows * arms
        self.n += np.bincount(idx, minlength=size).reshape(rows, arms)
        self.s += np.bincount(idx, weights=reward, minlength=size).reshape(rows, arms)
        self.ss += np.bincount(idx, weights=reward * reward, minlength=size).reshape(rows, arms)

    def means(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n > 0, self.s / np.maximum(self.n, 1e-12), np.nan)

    def row_prior(self) -> tuple[np.ndarray, np.ndarray]:
        """Each row's pooled mean and variance over all arms (the prior for untried arms)."""
        n = self.n.sum(axis=1)
        s = self.s.sum(axis=1)
        ss = self.ss.sum(axis=1)
        all_n, all_s, all_ss = n.sum(), s.sum(), ss.sum()
        g_mean = all_s / all_n if all_n > 0 else 1.0
        g_var = max(all_ss / all_n - g_mean**2, 1e-6) if all_n > 1 else 1.0
        mean = np.where(n > 0, s / np.maximum(n, 1e-12), g_mean)
        var = np.where(n > 1, np.maximum(ss / np.maximum(n, 1e-12) - mean**2, 1e-6), g_var)
        return mean, var

    def posterior(self, k0: float = 1.0, v0: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        """Approximate Gaussian posterior for each cell's mean reward.

        Prior: the row's pooled mean, worth k0 observations; variance prior worth v0.
        Mean  = (k0 * m0 + sum) / (k0 + n)
        Var   = sigma2 / (k0 + n), with sigma2 blending the row variance and the cell's own.
        """
        m0, pv = self.row_prior()
        m0, pv = m0[:, None], pv[:, None]
        n = self.n
        safe_n = np.maximum(n, 1e-12)
        sse = np.where(n > 0, np.maximum(self.ss - self.s**2 / safe_n, 0.0), 0.0)
        sigma2 = (v0 * pv + sse) / (v0 + n)
        mean = (k0 * m0 + self.s) / (k0 + n)
        sd = np.sqrt(sigma2 / (k0 + n))
        return mean, sd


# ---------------------------------------------------------------------------------------
# Stage 2: one bandit per segment over the floor grid.
# ---------------------------------------------------------------------------------------


class _PerSegmentGrid(Policy):
    def __init__(self, n_segments: int, grid: np.ndarray = FLOOR_GRID, gamma: float = 1.0) -> None:
        self.grid = np.asarray(grid)
        self.S = n_segments
        self.K = len(self.grid)
        self.stats = CellStats(n_segments, self.K, gamma)
        self._arm_of_imp: np.ndarray | None = None

    def _pick(self, present: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def choose(self, seg, rng):
        present = np.unique(seg)
        arm_by_seg = np.zeros(self.S, dtype=int)
        arm_by_seg[present] = self._pick(present, rng)
        self._arm_of_imp = arm_by_seg[seg]
        return self.grid[self._arm_of_imp]

    def update(self, seg, floors, revenue):
        self.stats.decay()
        self.stats.add(seg, self._arm_of_imp, revenue)


class EpsilonGreedyFloors(_PerSegmentGrid):
    name = "Epsilon-greedy"

    def __init__(self, n_segments: int, epsilon: float = 0.1, **kw) -> None:
        super().__init__(n_segments, **kw)
        self.epsilon = epsilon

    def _pick(self, present, rng):
        means = self.stats.means()[present]
        means = np.where(np.isnan(means), np.inf, means)          # try every arm once
        greedy = np.array([rng.choice(np.flatnonzero(row == row.max())) for row in means])
        explore = rng.random(len(present)) < self.epsilon
        return np.where(explore, rng.integers(self.K, size=len(present)), greedy)


class UCBFloors(_PerSegmentGrid):
    """UCB with a variance-scaled bonus: revenue is not bounded in [0, 1] like a click."""

    name = "UCB"

    def __init__(self, n_segments: int, c: float = 1.0, **kw) -> None:
        super().__init__(n_segments, **kw)
        self.c = c

    def _pick(self, present, rng):
        n = self.stats.n[present]
        means = self.stats.means()[present]
        _, pv = self.stats.row_prior()
        safe_n = np.maximum(n, 1e-12)
        var = np.where(n > 1, np.maximum(self.stats.ss[present] / safe_n - np.nan_to_num(means) ** 2, 1e-6),
                       pv[present, None])
        total = np.maximum(n.sum(axis=1, keepdims=True), 2.0)
        bonus = self.c * np.sqrt(var * 2.0 * np.log(total) / safe_n)
        score = np.where(n > 0, np.nan_to_num(means) + bonus, np.inf)
        return np.array([rng.choice(np.flatnonzero(row == row.max())) for row in score])


class ThompsonFloors(_PerSegmentGrid):
    """Gaussian Thompson sampling: draw each arm's mean from its posterior, play the best draw."""

    name = "Thompson sampling"

    def __init__(self, n_segments: int, gamma: float = 1.0, name: str | None = None, **kw) -> None:
        super().__init__(n_segments, gamma=gamma, **kw)
        if name:
            self.name = name

    def _pick(self, present, rng):
        mean, sd = self.stats.posterior()
        draws = rng.normal(mean[present], sd[present])
        return draws.argmax(axis=1)


# ---------------------------------------------------------------------------------------
# Stage 3: predict each segment's bid level, learn a multiplier on it.
# ---------------------------------------------------------------------------------------


class PredictedFloor(Policy):
    """floor = k x predicted bid level of the segment, with k learned by Thompson sampling.

    Bid level: the geometric mean of the top bid, measured on a small holdout of
    impressions sold with no floor (so bids are not censored or pushed up by a
    floor). Rare segments borrow strength from their parent group (same geo and
    format, any device), which borrows from the global level: partial pooling.

    Multiplier k: one bandit over a grid of multipliers, shared by every
    segment in a group ("shared" = all 27 segments, "format" = one per format).
    Rewards are revenue divided by the segment's bid level, so a $5 video
    impression and a $0.40 banner impression teach the same bandit.

    gamma defaults to 0.99 because the rewards are not stationary: they are
    measured against bid levels that are still being estimated, and without
    forgetting, early evidence from badly estimated levels can lock the bandit
    onto a wrong multiplier.

    The holdout starts at `holdout` and shrinks by `holdout_decay` per batch down
    to `min_holdout`: bid levels need many clean observations at first and only
    upkeep later, and every unfloored impression costs revenue.

    This mirrors how SSPs describe their own floors: predict what buyers will
    pay, then set the floor from that prediction.
    """

    def __init__(self, segments: list[Segment], group: str = "shared", holdout: float = 0.10,
                 min_holdout: float = 0.01, holdout_decay: float = 0.98,
                 kappas: np.ndarray | None = None, pool_strength: float = 50.0,
                 gamma: float = 0.99, level_gamma: float = 1.0, name: str | None = None) -> None:
        self.kappas = np.geomspace(0.5, 5.0, 16) if kappas is None else np.asarray(kappas)
        self.S = len(segments)
        self.holdout = holdout
        self.min_holdout = min(min_holdout, holdout)
        self.holdout_decay = holdout_decay
        self.k0 = pool_strength
        self.level_gamma = level_gamma
        if group == "shared":
            self.group = np.zeros(self.S, dtype=int)
        elif group == "format":
            self.group = np.array([FORMATS.index(s.fmt) for s in segments])
        elif group == "segment":
            self.group = np.arange(self.S)
        else:
            raise ValueError(group)
        self.parent = np.array([GEOS.index(s.geo) * len(FORMATS) + FORMATS.index(s.fmt) for s in segments])
        self.n_parents = len(GEOS) * len(FORMATS)
        self.stats = CellStats(int(self.group.max()) + 1, len(self.kappas), gamma)
        self.lvl_n = np.zeros(self.S)          # holdout impressions with at least one bid
        self.lvl_s = np.zeros(self.S)          # sum of log top bid
        labels = {"shared": "shared k", "format": "per format", "segment": "per segment"}
        self.name = name or f"Predicted floor ({labels[group]})"

    def _posterior(self, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and sd of the normalised reward, for each present segment and multiplier."""
        mean, sd = self.stats.posterior()
        g = self.group[present]
        return mean[g], sd[g]

    def levels(self) -> np.ndarray:
        n_all, s_all = self.lvl_n.sum(), self.lvl_s.sum()
        g = s_all / n_all if n_all > 0 else 0.0
        pn = np.bincount(self.parent, weights=self.lvl_n, minlength=self.n_parents)
        ps = np.bincount(self.parent, weights=self.lvl_s, minlength=self.n_parents)
        parent_mean = (ps + self.k0 * g) / (pn + self.k0)
        seg_mean = (self.lvl_s + self.k0 * parent_mean[self.parent]) / (self.lvl_n + self.k0)
        return np.exp(seg_mean)

    def choose(self, seg, rng):
        lvl = self.levels()
        present = np.unique(seg)
        mean, sd = self._posterior(present)
        draws = rng.normal(mean, sd)
        arm_by_seg = np.zeros(self.S, dtype=int)
        arm_by_seg[present] = draws.argmax(axis=1)
        self._arm = arm_by_seg[seg]
        self._lvl = lvl[seg]
        self._hold = rng.random(len(seg)) < self.holdout
        self.holdout = max(self.min_holdout, self.holdout * self.holdout_decay)
        floors = self.kappas[self._arm] * self._lvl
        floors[self._hold] = 0.0
        return floors

    def update(self, seg, floors, revenue):
        # 1. Bid level from the unfloored holdout: revenue there is the top bid itself.
        if self.level_gamma < 1.0:
            self.lvl_n *= self.level_gamma
            self.lvl_s *= self.level_gamma
        h = self._hold & (revenue > 0)
        self.lvl_n += np.bincount(seg[h], minlength=self.S)
        self.lvl_s += np.bincount(seg[h], weights=np.log(revenue[h]), minlength=self.S)
        # 2. Multiplier bandit on the floored traffic, in units of the segment's bid level.
        live = ~self._hold
        self.stats.decay()
        y = revenue[live] / self._lvl[live]
        self.stats.add(self.group[seg[live]], self._arm[live], y)
