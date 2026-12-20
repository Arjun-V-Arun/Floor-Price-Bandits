import numpy as np

from floorlab.stats import aa_false_positive_rate, impressions_needed, lift_ci_block_bootstrap, lift_ci_delta


def test_delta_method_covers_a_known_lift():
    rng = np.random.default_rng(0)
    control = rng.exponential(1.0, 200_000)
    treat = rng.exponential(1.10, 200_000)          # true lift 10%
    lift, lo, hi = lift_ci_delta(treat, control)
    assert lo < 0.10 < hi
    assert abs(lift - 0.10) < 0.02


def test_block_bootstrap_point_matches_pooled_ratio():
    t_sum, t_n = np.array([10.0, 12.0, 11.0]), np.array([10, 10, 10])
    c_sum, c_n = np.array([10.0, 10.0, 10.0]), np.array([10, 10, 10])
    point, lo, hi = lift_ci_block_bootstrap(t_sum, t_n, c_sum, c_n, rng=np.random.default_rng(0), n_boot=500)
    assert np.isclose(point, 33 / 30 - 1)
    assert lo <= point <= hi


def test_impressions_needed_scales_with_one_over_lift_squared():
    n1 = impressions_needed(1.0, 1.0, 0.01)
    n2 = impressions_needed(1.0, 1.0, 0.02)
    assert 3.9 < n1 / n2 < 4.1
    # Textbook value: 2 * (1.96 + 0.84)^2 / 0.01^2 ~= 157,000 for CV = 1
    assert 150_000 < n1 < 160_000


def test_aa_false_positive_rate_is_near_alpha_and_peeking_inflates_it():
    rng = np.random.default_rng(1)
    revenue = np.where(rng.random(40_000) < 0.4, 0.0, rng.lognormal(0, 1, 40_000))
    one = aa_false_positive_rate(revenue, np.random.default_rng(2), reps=300, looks=1)
    peek = aa_false_positive_rate(revenue, np.random.default_rng(2), reps=300, looks=20)
    assert 0.01 <= one <= 0.10
    assert peek > one
