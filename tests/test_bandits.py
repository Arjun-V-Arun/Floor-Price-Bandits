import numpy as np

from floorlab.bandits import UCB1, BetaThompson, EpsilonGreedy, run_bernoulli


def test_incremental_mean_matches_numpy_mean():
    agent = EpsilonGreedy(2, np.random.default_rng(0))
    rewards = [1, 0, 0, 1, 1]
    for r in rewards:
        agent.update(0, r)
    assert np.isclose(agent.means[0], np.mean(rewards))


def test_ucb_tries_every_arm_once_first():
    agent = UCB1(4, np.random.default_rng(0))
    pulled = []
    for _ in range(4):
        arm = agent.select()
        pulled.append(arm)
        agent.update(arm, 0.0)
    assert sorted(pulled) == [0, 1, 2, 3]


def test_thompson_and_ucb_beat_fixed_epsilon_on_an_easy_problem():
    probs = np.array([0.2, 0.5])
    eps = run_bernoulli(EpsilonGreedy, probs, 3000, 5, 1, epsilon=0.1)[:, -1].mean()
    ucb = run_bernoulli(UCB1, probs, 3000, 5, 1)[:, -1].mean()
    ts = run_bernoulli(BetaThompson, probs, 3000, 5, 1)[:, -1].mean()
    # Fixed epsilon pays about epsilon/2 * gap per round forever: 0.05 * 0.3 * 3000 = 45.
    assert eps > 30
    assert ts < eps and ucb < eps
