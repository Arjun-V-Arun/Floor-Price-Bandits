"""Stage 0, the tutorial: Bernoulli multi-armed bandits.

This is the textbook setup from Sutton and Barto (Reinforcement Learning, ch. 2)
and Russo et al., "A Tutorial on Thompson Sampling" (2018). There are K arms;
arm k pays 1 with an unknown probability p_k and 0 otherwise. Each round the
agent pulls one arm. It wants the most total reward, so it must balance
exploration (pulling arms it knows little about) against exploitation (pulling
the arm that looks best so far).

Regret is the yardstick: the reward an agent that always pulled the best arm
would have expected, minus the reward this agent expected. Good algorithms have
regret that grows like log(t); a fixed epsilon-greedy grows linearly, because
it keeps exploring at the same rate forever.

Ad framing used in the experiment: five ad creatives with unknown click-through
rates, and every impression is a pull.
"""
from __future__ import annotations

import numpy as np


class EpsilonGreedy:
    """With probability epsilon pull a random arm, otherwise the best-looking one."""

    name = "Epsilon-greedy"

    def __init__(self, n_arms: int, rng: np.random.Generator, epsilon: float = 0.1) -> None:
        self.rng = rng
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms)
        self.means = np.zeros(n_arms)

    def select(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.means)))
        best = np.flatnonzero(self.means == self.means.max())
        return int(self.rng.choice(best))          # break ties at random, not by index

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        # Incremental mean: no need to store every reward.
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]


class UCB1:
    """Pull the arm with the highest optimistic estimate: mean + uncertainty bonus.

    The bonus sqrt(2 ln t / n_k) shrinks as an arm is pulled and grows slowly
    for arms that are ignored, so every arm keeps getting the occasional try
    (Auer, Cesa-Bianchi and Fischer, 2002).
    """

    name = "UCB"

    def __init__(self, n_arms: int, rng: np.random.Generator) -> None:
        self.rng = rng
        self.counts = np.zeros(n_arms)
        self.means = np.zeros(n_arms)

    def select(self) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:
            return int(untried[0])
        t = self.counts.sum()
        scores = self.means + np.sqrt(2.0 * np.log(t) / self.counts)
        return int(np.argmax(scores))

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]


class BetaThompson:
    """Thompson sampling with a Beta(1, 1) prior on each arm's success rate.

    Keep a posterior Beta(1 + successes, 1 + failures) per arm, draw one sample
    from each, pull the arm with the largest draw. Arms are picked with the
    probability that they are the best, which is exploration in proportion to
    doubt.
    """

    name = "Thompson sampling"

    def __init__(self, n_arms: int, rng: np.random.Generator) -> None:
        self.rng = rng
        self.alpha = np.ones(n_arms)
        self.beta = np.ones(n_arms)

    def select(self) -> int:
        return int(np.argmax(self.rng.beta(self.alpha, self.beta)))

    def update(self, arm: int, reward: float) -> None:
        self.alpha[arm] += reward
        self.beta[arm] += 1.0 - reward


def run_bernoulli(agent_cls, probs: np.ndarray, horizon: int, n_runs: int, seed: int, **kwargs) -> np.ndarray:
    """Cumulative pseudo-regret, shape (n_runs, horizon).

    Pseudo-regret uses the true p of the pulled arm rather than the 0/1 draw,
    so it measures the decisions, not the luck of the coin flips.
    """
    probs = np.asarray(probs, dtype=float)
    best = probs.max()
    out = np.empty((n_runs, horizon))
    for run in range(n_runs):
        rng = np.random.default_rng(seed + run)
        agent = agent_cls(len(probs), rng, **kwargs)
        coins = rng.random(horizon)            # pre-drawn so every arm faces the same luck
        regret = np.empty(horizon)
        for t in range(horizon):
            arm = agent.select()
            agent.update(arm, float(coins[t] < probs[arm]))
            regret[t] = best - probs[arm]
        out[run] = np.cumsum(regret)
    return out
