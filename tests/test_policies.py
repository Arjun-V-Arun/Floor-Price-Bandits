import numpy as np

from floorlab.market import Market, Oracle
from floorlab.policies import FLOOR_GRID, CellStats, StaticFloor, ThompsonFloors
from floorlab.runner import Regime, run


def test_cell_stats_with_and_without_decay():
    st = CellStats(2, 3)
    st.add(np.array([0, 0, 1]), np.array([2, 2, 0]), np.array([1.0, 3.0, 5.0]))
    assert st.n[0, 2] == 2 and st.s[0, 2] == 4.0 and st.ss[0, 2] == 10.0
    assert np.isclose(st.means()[0, 2], 2.0)
    decayed = CellStats(1, 1, gamma=0.5)
    decayed.add(np.array([0]), np.array([0]), np.array([2.0]))
    decayed.decay()
    assert decayed.n[0, 0] == 0.5 and decayed.s[0, 0] == 1.0


def test_posterior_shrinks_with_data():
    st = CellStats(1, 2)
    st.add(np.zeros(10, int), np.zeros(10, int), np.ones(10))
    _, sd_small = st.posterior()
    st.add(np.zeros(1000, int), np.zeros(1000, int), np.ones(1000))
    _, sd_big = st.posterior()
    assert sd_big[0, 0] < sd_small[0, 0]


def test_same_seed_same_impressions_for_every_policy():
    m = Market()
    o = Oracle(m, n=20_000, n_grid=80)
    a = run(lambda: StaticFloor(0.0), [Regime(0, m, o)], 5, 500, seed=3)
    b = run(lambda: StaticFloor(0.0), [Regime(0, m, o)], 5, 500, seed=3)
    assert np.array_equal(a.revenue, b.revenue)


def test_thompson_beats_no_floor_and_learns_good_floors():
    m = Market()
    o = Oracle(m, n=50_000, n_grid=120)
    reg = [Regime(0, m, o)]
    none = run(lambda: StaticFloor(0.0), reg, 120, 2000, seed=1)
    ts = run(lambda: ThompsonFloors(m.n_segments), reg, 120, 2000, seed=1)
    assert ts.rpm(80) > none.rpm(80) * 1.10
    assert ts.rpm(80) > 0.95 * ts.oracle_rpm(80)
    assert len(FLOOR_GRID) == 25 and FLOOR_GRID[0] == 0.0


def test_predicted_floor_levels_pool_rare_segments():
    from floorlab.policies import PredictedFloor

    m = Market()
    p = PredictedFloor(m.segments, group="format")
    # No data yet: every level is exp(0) = 1.
    assert np.allclose(p.levels(), 1.0)
    # Give segment 0 lots of holdout data at top bid 2.0 and its siblings none.
    p.lvl_n[0], p.lvl_s[0] = 1000, 1000 * np.log(2.0)
    lv = p.levels()
    assert abs(lv[0] - 2.0) < 0.15                        # well-measured segment trusts its own data
    sibling = next(i for i, s in enumerate(m.segments)
                   if s.geo == m.segments[0].geo and s.fmt == m.segments[0].fmt and i != 0)
    assert 1.5 < lv[sibling] <= lv[0]                     # unmeasured sibling borrows from the parent group


def test_predicted_floor_holdout_is_unfloored_and_shrinks():
    from floorlab.policies import PredictedFloor

    m = Market()
    p = PredictedFloor(m.segments, group="shared", holdout=0.10, min_holdout=0.01, holdout_decay=0.5)
    rng = np.random.default_rng(0)
    seg = rng.integers(0, m.n_segments, 5000)
    f = p.choose(seg, rng)
    assert np.all(f[p._hold] == 0.0) and np.all(f[~p._hold] > 0.0)
    assert 0.08 < p._hold.mean() < 0.12
    for _ in range(10):
        p.choose(seg, rng)
    assert p.holdout == 0.01
