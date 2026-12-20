import numpy as np

from floorlab.market import Impressions, Market, MarketConfig, Oracle


def _imps(v1, b1, v2):
    v1, b1, v2 = (np.asarray(a, dtype=float) for a in (v1, b1, v2))
    return Impressions(seg=np.zeros(len(v1), dtype=int), v1=v1, b1=b1, v2=v2)


def test_first_price_floor_rules():
    m = Market(MarketConfig(auction="first"))
    imps = _imps(v1=[2.0, 2.0, 2.0, 0.0], b1=[1.4, 1.4, 1.4, 0.0], v2=[1.0, 1.0, 1.0, 0.0])
    r = m.revenue(imps, np.array([0.0, 1.8, 2.5, 0.0]))
    # no floor -> pays its shaded bid; floor between bid and value -> pays the floor;
    # floor above value -> unsold; no bidders -> unsold even at floor 0
    assert np.allclose(r, [1.4, 1.8, 0.0, 0.0])


def test_second_price_floor_rules():
    m = Market(MarketConfig(auction="second"))
    imps = _imps(v1=[2.0, 2.0, 2.0], b1=[0, 0, 0], v2=[1.0, 1.0, 1.0])
    r = m.revenue(imps, np.array([0.0, 1.5, 2.5]))
    assert np.allclose(r, [1.0, 1.5, 0.0])


def test_draws_are_consistent():
    m = Market()
    imps = m.draw(20_000, np.random.default_rng(0))
    assert np.all(imps.b1 <= imps.v1 + 1e-12)      # nobody bids above value
    assert np.all(imps.v2 <= imps.v1 + 1e-12)
    # traffic shares are respected
    freq = np.bincount(imps.seg, minlength=m.n_segments) / len(imps)
    assert np.abs(freq - m.share).max() < 0.01


def test_oracle_curve_matches_brute_force():
    m = Market()
    floors = np.array([0.0, 0.3, 0.8, 2.0])
    seg = 4
    fast = m.expected_revenue_curve(seg, floors, n=100_000, seed=3, chunk=100_000)
    rng = np.random.default_rng(3 + seg)
    imps = m.draw(100_000, rng, seg=np.full(100_000, seg))
    brute = np.array([m.revenue(imps, f).mean() for f in floors])
    assert np.allclose(fast, brute, rtol=1e-9)


def test_myerson_reserve_for_uniform_values_is_one_half():
    """Theory check: with i.i.d. U[0,1] values in a second-price auction, the
    revenue-optimal reserve is 0.5 whatever the number of bidders (Myerson 1981).
    Build that case by hand from the market's pricing rule."""
    rng = np.random.default_rng(0)
    n, k = 400_000, 3
    vals = np.sort(rng.random((n, k)), axis=1)
    imps = _imps(v1=vals[:, -1], b1=np.zeros(n), v2=vals[:, -2])
    m = Market(MarketConfig(auction="second"))
    floors = np.linspace(0.0, 1.0, 101)
    rev = [m.revenue(imps, f).mean() for f in floors]
    assert abs(floors[int(np.argmax(rev))] - 0.5) <= 0.03


def test_oracle_interpolation_hits_grid_points():
    m = Market()
    o = Oracle(m, n=20_000, n_grid=60)
    seg = np.array([0, 5, 9])
    f = o.grid[[0, 10, 30]]
    assert np.allclose(o.expected(seg, f), o.curves[seg, [0, 10, 30]])
