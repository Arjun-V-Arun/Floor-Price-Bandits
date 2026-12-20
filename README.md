# FloorLab: Learning Ad Floor Prices with Bandits

A publisher sells ad impressions through first-price header-bidding auctions.
Bidders shade their bids, so a well-chosen **floor price** (the minimum the
publisher will accept) recovers revenue that shading leaves on the table. Set it
too high and impressions go unsold; too low and bidders pay less than they
would. The best floor differs by segment (device, geography, ad format) and moves
with the market.

This repo learns floors online and measures the result the way a monetization
team would: against the best static floor, with regret, A/B-test intervals and
A/A checks. Everything runs on a simulated market whose ground truth is known, so
every policy can be scored against the true best floor per segment.

> Built as a staged project: each stage is a git tag (`stage-0` to `stage-5`).
> [LEARNING_PATH.md](LEARNING_PATH.md) walks through them in order, with reading,
> exercises and a quiz per stage.

## Results (600,000 impressions per run, 10 seeds)

RPM is revenue per 1,000 impressions in US$. "Gap closed" is how much of the
distance from the best static floor to the per-segment oracle a policy covers.

| Policy | RPM | Lift vs best static floor | Gap closed | RPM, first 120k | RPM, last 120k |
|---|---|---|---|---|---|
| No floor | 0.816 | -6.0% | n/a | 0.816 | 0.816 |
| Best static floor ($0.94, oracle-tuned) | 0.868 | 0 | 0 | 0.868 | 0.869 |
| Epsilon-greedy, per segment | 0.956 | +10.1% | 51% | 0.830 | 0.989 |
| UCB, per segment | 0.985 | +13.4% | 67% | 0.842 | 1.027 |
| Thompson sampling, per segment | 0.989 | +13.9% | 70% | 0.851 | 1.029 |
| Predicted floor, shared multiplier | 1.003 | +15.5% | 78% | 0.968 | 1.015 |
| **Predicted floor, multiplier per format** | **1.014** | **+16.8%** | **85%** | **0.982** | 1.023 |
| Oracle (best floor per segment) | 1.041 | +19.9% | 100% | | |

![Cumulative regret](figures/s3_regret.png)

What the numbers say:

- **In first-price auctions floors matter; in second-price they barely do.** The best floor per segment is worth +19.9% over the best single floor in first-price, and +1.4% in second-price (`results/s1_summary.csv`).
- **Per-segment Thompson sampling ends highest** (1.029 in the last 120k impressions) but learns each of the 27 segments from scratch, so its first 120k impressions earn less than the static floor.
- **Predicting the bid level and learning one multiplier per format learns fast** (0.982 in the first 120k, 15% above Thompson sampling) and halves regret in the 9 rare segments (0.109 vs 0.219 per 1,000 impressions). Its ceiling is lower: the unfloored holdout it learns from costs revenue, and one multiplier cannot fit every segment exactly.
- **A 40% January drop breaks a bandit that never forgets.** After the drop, per-segment Thompson sampling earns *less* than the static floor (0.470 vs 0.481), because it keeps playing floors tuned for the old market. Forgetting old bid levels keeps the predicted-floor policy at 93.5% of the new oracle (`results/s4_drift.csv`).
- **The A/B test agrees with the truth.** On a 50/50 split, the adaptive predicted floor lifts RPM by 13.4% (95% paired block-bootstrap interval 11.8% to 14.7%; the oracle's true lift is 13.4%). An A/A check gives a 4.5% false-positive rate with one look and 27% when the test is checked 20 times (`results/s5_ab_test.json`).

## The Market

27 segments (3 devices x 3 geo tiers x 3 formats) with skewed traffic: the top
segment gets 24% of impressions and the smallest 0.1%. Per impression, a Poisson
number of bidders arrives with log-normal values. Bidders bid the lower of their
value and their estimate of the price needed to win, less a margin, which is how
bid-shading algorithms behave. A floor removes bidders below it and forces the
rest to bid at least the floor.

With floor `f`, first-price revenue is `1{V1 >= f} * max(B1, f)`, where `V1` is
the highest value and `B1` the highest bid. So three numbers per impression price
any floor, and the oracle's expected revenue curve for every segment is exact
Monte Carlo over 200,000 draws, computed with one sort and binary searches. A
test checks the simulator against theory: with uniform values in a second-price
auction the optimal reserve is 0.5 (Myerson, 1981).

![Revenue curves](figures/s1_revenue_curves.png)

## The Policies

| Policy | Idea | File |
|---|---|---|
| Static floor | One floor for all traffic | `floorlab/policies.py` |
| Epsilon-greedy, UCB, Thompson sampling | One bandit per segment; arms are 25 floor prices from $0 to $20 | `floorlab/policies.py` |
| Predicted floor | floor = k x predicted bid level. Bid level comes from a shrinking unfloored holdout (10% falling to 1%), with partial pooling so rare segments borrow from their parent group; k is learned by Thompson sampling, shared by all segments or one per format | `floorlab/policies.py` |
| Adaptive predicted floor | The same, forgetting old bid levels (half-life about 34 batches) and keeping a 3% holdout | `floorlab/policies.py` |

Decisions are made per batch of 2,000 impressions, because real floor rules are
pushed to ad servers every few minutes rather than per request.

## Measuring It

`floorlab/stats.py` holds the measurement tools used in Stage 5:

- **Delta-method interval** for a ratio of means, assuming independent impressions.
- **Paired block bootstrap** over time blocks, which keeps learning effects and any time pattern inside each resample. It is wider than the delta method here (11.8% to 14.7% vs 12.6% to 14.1%) because the treatment's revenue changes as it learns.
- **Sample size**: control revenue has a coefficient of variation of 0.92, so detecting a 1% lift needs about 133,000 impressions per arm; a 5% lift needs about 5,300.
- **A/A test**: random splits of control traffic, with and without peeking.

![A/B lift](figures/s5_ab_lift.png)

## Run It

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                   # 19 tests
./run_all.sh                                          # every stage, about 4 minutes on a laptop CPU
```

Each stage also runs on its own, for example `python -m experiments.s3_predicted_floor`.
Results land in `results/` and figures in `figures/`.

## Layout

```
floorlab/
  bandits.py     Stage 0: Bernoulli bandits (epsilon-greedy, UCB1, Beta-Bernoulli Thompson sampling)
  market.py      Stage 1: market simulator and the oracle
  policies.py    Stages 2 to 4: floor policies
  runner.py      runs a policy over a market with common random numbers, scores it against the oracle
  stats.py       Stage 5: intervals, sample size, A/A and peeking
  plotstyle.py   shared figure style
experiments/     one script per stage, writing results/ and figures/
tests/           19 tests, including the Myerson reserve check and a brute-force check of the oracle
```

## Limits

- **Simulated data.** Values, bidder counts and shading are assumptions, listed in `MarketConfig`. Real bid logs would replace `Market.draw` and need censoring handled: below the floor, bids are not observed.
- **Bidders do not react to floors over time.** Real DSPs learn a publisher's floors and adjust their shading or stop bidding on inventory that is floored too aggressively, so aggressive floors can lose revenue later.
- **The static baseline is tuned with the oracle,** which flatters it. A real static floor would be set by hand or by a past test, so real lifts over it would likely be larger.
- **Feedback is immediate.** Each batch's revenue is known before the next batch. Real reporting lags, which slows learning.

## Why This Problem

SSPs describe floor setting as an ML problem in these terms: predict how buyers
will value an impression, then set the floor from that prediction
([PubMatic, 2017](https://pubmatic.com/blog/digital-advertising-machine-learning/)).
The predicted-floor policy here follows that shape, and the bandits around it
decide how much to trust the prediction.

## Reading

- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018), chapter 2 (multi-armed bandits).
- Russo, Van Roy, Kazerouni, Osband and Wen, "A Tutorial on Thompson Sampling" (2018), [arXiv:1707.02038](https://arxiv.org/abs/1707.02038).
- Auer, Cesa-Bianchi and Fischer, "Finite-time Analysis of the Multiarmed Bandit Problem", *Machine Learning* (2002): UCB1.
- Myerson, "Optimal Auction Design", *Mathematics of Operations Research* (1981): the optimal reserve price.
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020): A/B testing in practice, including peeking.
