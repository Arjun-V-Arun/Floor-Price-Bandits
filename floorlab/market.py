"""Stage 1: a simulated header-bidding market, and the oracle that knows it.

One publisher sells impressions in 27 segments (device x geo x ad format). For
each impression a random number of demand partners (DSPs) bid. Their private
values are log-normal around a segment-specific level.

First-price auctions (the header-bidding default since 2019) make bidders
shade, because the winner pays what it bid. Real bid-shading algorithms aim at
the price they expect to need to win, not at a fixed fraction of value, so here
each bidder bids the lower of its value and its estimate of the market price
(thinner segments, lower estimate), less a small margin. A bidder worth $5 in a
segment that usually clears at $1.50 therefore bids about $1.40. A floor price
then does two things:

1. Bidders whose value is below the floor drop out (lost fill).
2. Bidders above the floor must bid at least the floor, so it claws back part
   of the shading (higher price).

The best floor balances the two, and it differs by segment. That is the whole
problem this repo is about.

Why only three numbers per impression: with floor f, first-price revenue is

    1{V1 >= f} * max(B1, f)

where V1 is the highest value and B1 the highest shaded bid. (If B1 > f its
bidder's value is above f too, since bids never exceed values, so the highest
eligible bid is max(B1, f).) Second-price revenue is 1{V1 >= f} * max(V2, f),
with V2 the second-highest value. So (V1, B1, V2) per impression is enough to
price any floor, which also makes the oracle exact and cheap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

DEVICES = ("mobile", "desktop", "tablet")
GEOS = ("tier1", "tier2", "tier3")
FORMATS = ("banner", "native", "video")


@dataclass(frozen=True)
class MarketConfig:
    """Every assumption of the simulator, in one place. Units: CPM in US dollars."""

    base_log_cpm: float = math.log(0.6)          # median bidder value for mobile / tier2 / banner
    device_effect: dict = field(default_factory=lambda: {"mobile": 0.0, "desktop": 0.25, "tablet": 0.1})
    geo_effect: dict = field(default_factory=lambda: {"tier1": 0.9, "tier2": 0.0, "tier3": -0.5})
    format_effect: dict = field(default_factory=lambda: {"banner": 0.0, "native": 0.35, "video": 1.0})
    sigma_by_format: dict = field(default_factory=lambda: {"banner": 0.7, "native": 0.8, "video": 0.9})
    bidders_by_geo: dict = field(default_factory=lambda: {"tier1": 8.0, "tier2": 5.0, "tier3": 3.0})
    bidder_factor_by_format: dict = field(default_factory=lambda: {"banner": 1.0, "native": 0.7, "video": 0.5})
    device_share: dict = field(default_factory=lambda: {"mobile": 0.65, "desktop": 0.28, "tablet": 0.07})
    geo_share: dict = field(default_factory=lambda: {"tier1": 0.2, "tier2": 0.5, "tier3": 0.3})
    format_share: dict = field(default_factory=lambda: {"banner": 0.75, "native": 0.17, "video": 0.08})
    # Bid = min(value, target) x margin. target = median value x lam/(lam+1) x lognormal noise:
    # the price a bidder expects to need, lower when fewer rivals show up. margin ~ Beta(18, 2), mean 0.9.
    target_sd: float = 0.35
    margin_a: float = 18.0
    margin_b: float = 2.0
    # Segment-specific deviation from the purely additive log model, so no
    # policy gets the true structure for free.
    interaction_sd: float = 0.12
    max_bidders: int = 16
    auction: str = "first"                       # "first" or "second"
    # Drift knobs (Stage 4): multiply values or bidder counts for one geo.
    value_mult_by_geo: dict = field(default_factory=lambda: {"tier1": 1.0, "tier2": 1.0, "tier3": 1.0})
    bidder_mult_by_geo: dict = field(default_factory=lambda: {"tier1": 1.0, "tier2": 1.0, "tier3": 1.0})


@dataclass(frozen=True)
class Segment:
    device: str
    geo: str
    fmt: str

    @property
    def name(self) -> str:
        return f"{self.device}/{self.geo}/{self.fmt}"


@dataclass
class Impressions:
    """A batch of impressions: segment id plus the three numbers that price any floor."""

    seg: np.ndarray     # int, segment index
    v1: np.ndarray      # highest bidder value (0 if nobody bid)
    b1: np.ndarray      # highest shaded bid (first-price)
    v2: np.ndarray      # second-highest value (second-price)

    def __len__(self) -> int:
        return len(self.seg)


class Market:
    def __init__(self, config: MarketConfig | None = None, seed: int = 0) -> None:
        self.config = config or MarketConfig()
        c = self.config
        rng = np.random.default_rng(seed)          # fixes the segment-level interaction terms
        self.segments = [Segment(d, g, f) for d in DEVICES for g in GEOS for f in FORMATS]
        S = len(self.segments)
        self.mu = np.empty(S)
        self.sigma = np.empty(S)
        self.lam = np.empty(S)
        self.share = np.empty(S)
        self.target = np.empty(S)
        interactions = rng.normal(0.0, c.interaction_sd, size=S)
        for i, s in enumerate(self.segments):
            self.mu[i] = (c.base_log_cpm + c.device_effect[s.device] + c.geo_effect[s.geo]
                          + c.format_effect[s.fmt] + interactions[i] + math.log(c.value_mult_by_geo[s.geo]))
            self.sigma[i] = c.sigma_by_format[s.fmt]
            self.lam[i] = (c.bidders_by_geo[s.geo] * c.bidder_factor_by_format[s.fmt]
                           * c.bidder_mult_by_geo[s.geo])
            self.share[i] = c.device_share[s.device] * c.geo_share[s.geo] * c.format_share[s.fmt]
            self.target[i] = math.exp(self.mu[i]) * self.lam[i] / (self.lam[i] + 1.0)
        self.share /= self.share.sum()
        self._seed = seed

    @property
    def n_segments(self) -> int:
        return len(self.segments)

    def with_changes(self, **changes) -> "Market":
        """A new market with some config fields changed (same segment interactions)."""
        return Market(replace(self.config, **changes), seed=self._seed)

    # ---- simulation ------------------------------------------------------------------

    def draw(self, n: int, rng: np.random.Generator, seg: np.ndarray | None = None) -> Impressions:
        c = self.config
        if seg is None:
            seg = rng.choice(self.n_segments, size=n, p=self.share)
        M = c.max_bidders
        k = np.minimum(rng.poisson(self.lam[seg]), M)
        present = np.arange(M)[None, :] < k[:, None]
        values = np.exp(self.mu[seg, None] + self.sigma[seg, None] * rng.standard_normal((n, M)))
        values = np.where(present, values, 0.0)
        targets = self.target[seg, None] * np.exp(c.target_sd * rng.standard_normal((n, M)))
        bids = np.minimum(values, targets) * rng.beta(c.margin_a, c.margin_b, size=(n, M))
        top2 = np.partition(values, M - 2, axis=1)[:, -2:]
        return Impressions(seg=seg, v1=top2[:, 1], b1=bids.max(axis=1), v2=top2[:, 0])

    def revenue(self, imps: Impressions, floors: np.ndarray) -> np.ndarray:
        """Publisher revenue per impression in CPM terms (0 = unfilled)."""
        floors = np.broadcast_to(np.asarray(floors, dtype=float), imps.v1.shape)
        sold = (imps.v1 > 0) & (imps.v1 >= floors)
        price = imps.b1 if self.config.auction == "first" else imps.v2
        return np.where(sold, np.maximum(price, floors), 0.0)

    # ---- oracle ------------------------------------------------------------------------

    def expected_revenue_curve(self, seg: int, floors: np.ndarray, n: int = 200_000, seed: int = 12345,
                               chunk: int = 50_000) -> np.ndarray:
        """Expected revenue per impression of one segment at each floor, by Monte Carlo.

        Uses E[1{V1>=f} max(P, f)] = E[P 1{P>=f}] + f * (#{V1>=f} - #{P>=f}) / n, with P the price
        (B1 or V2, both <= V1), so all floors cost one sort plus binary searches.
        """
        rng = np.random.default_rng(seed + seg)
        v1s, ps = [], []
        for start in range(0, n, chunk):
            m = min(chunk, n - start)
            imps = self.draw(m, rng, seg=np.full(m, seg))
            v1s.append(imps.v1)
            ps.append(imps.b1 if self.config.auction == "first" else imps.v2)
        v1 = np.sort(np.concatenate(v1s))
        p = np.sort(np.concatenate(ps))
        v1 = v1[v1 > 0]                       # impressions with no bidder never sell
        p = p[p > 0]
        floors = np.asarray(floors, dtype=float)
        suffix = np.concatenate([np.cumsum(p[::-1])[::-1], [0.0]])     # sum of p[i:] for each i
        idx_p = np.searchsorted(p, floors, side="left")
        idx_v = np.searchsorted(v1, floors, side="left")
        n_p_above = len(p) - idx_p
        n_v_above = len(v1) - idx_v
        return (suffix[idx_p] + floors * (n_v_above - n_p_above)) / n


class Oracle:
    """Exact-enough expected revenue for any (segment, floor), plus the best floor per segment.

    Policies never see this. It exists to score them: regret is what the
    oracle's floor would have earned minus what the chosen floor earned, in
    expectation, so luck in the draws does not count for or against a policy.
    """

    def __init__(self, market: Market, n: int = 200_000, n_grid: int = 400) -> None:
        self.grid = np.concatenate([[0.0], np.geomspace(0.02, 80.0, n_grid)])
        self._x = self._to_x(self.grid)
        self.curves = np.vstack([market.expected_revenue_curve(s, self.grid, n=n) for s in range(market.n_segments)])
        best_idx = self.curves.argmax(axis=1)
        self.best = self.curves[np.arange(market.n_segments), best_idx]
        self.best_floor = self.grid[best_idx]
        self.share = market.share.copy()

    @staticmethod
    def _to_x(f: np.ndarray) -> np.ndarray:
        return np.log(np.asarray(f, dtype=float) + 0.01)

    def expected(self, seg: np.ndarray, floors: np.ndarray) -> np.ndarray:
        """Expected revenue for each (segment, floor) pair, interpolated on a log-floor grid."""
        x = np.clip(self._to_x(floors), self._x[0], self._x[-1])
        j = np.clip(np.searchsorted(self._x, x) - 1, 0, len(self._x) - 2)
        w = (x - self._x[j]) / (self._x[j + 1] - self._x[j])
        return (1 - w) * self.curves[seg, j] + w * self.curves[seg, j + 1]

    def best_static_floor(self) -> tuple[float, float]:
        """The single floor that maximises traffic-weighted revenue, and that revenue."""
        total = self.share @ self.curves
        i = int(total.argmax())
        return float(self.grid[i]), float(total[i])

    def rpm(self, floors_by_segment: np.ndarray) -> float:
        return float(self.share @ self.expected(np.arange(len(self.share)), floors_by_segment))
