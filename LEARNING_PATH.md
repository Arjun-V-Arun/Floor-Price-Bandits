# Learning Path

This project was built in six stages, and each stage is a git tag. Work through
them in order: check out the tag, read the listed material, read the code in the
order given, run it, then answer the quiz **before** opening the answers.

```bash
git checkout stage-0      # then stage-1, stage-2, ... ; git checkout main to return
git diff stage-1 stage-2  # see exactly what a stage added
```

Rule for every exercise: **write down your prediction before you run anything.**
Being wrong about a prediction is where the learning is.

Time guide: about 2 to 3 hours per stage if you do the exercises.

---

## Stage 0: The Tutorial (Bernoulli Bandits)

**You are learning:** The exploration and exploitation trade-off, regret, and
the three classic algorithms.

**Read first:**
- Sutton and Barto, chapter 2, sections 2.1 to 2.7 (free PDF on the authors' site).
- Russo et al., "A Tutorial on Thompson Sampling", sections 1 to 3 ([arXiv:1707.02038](https://arxiv.org/abs/1707.02038)).

**Read the code:** `floorlab/bandits.py` top to bottom (about 150 lines), then
`experiments/s0_bernoulli.py`.

**Run:** `python -m experiments.s0_bernoulli`

**What you should see:** Thompson sampling ends with the least regret (about
79 expected clicks lost over 20,000 impressions), epsilon-greedy is close on
average but wildly variable (sd 76), and UCB1 is worst (292).

**Why UCB1 loses here:** Its bonus `sqrt(2 ln t / n)` is sized for rewards spread
over [0, 1]. Click rates of 4% to 8% have a standard deviation near 0.25, so the
bonus is several times too large and UCB keeps exploring arms it should have
dropped. Variance-aware versions (UCB-V, KL-UCB) fix this. Stage 2 uses a
variance-scaled bonus for the same reason.

**Exercises:**
1. Set `epsilon=0.01`. Predict whether final regret goes up or down, then run it.
2. Change the arms to `[0.1, 0.5, 0.9]`. Predict how the UCB1 result changes.
3. Plot the fraction of pulls going to the best arm over time for each policy.

**Quiz:**

1. What is regret, and why does the code use *pseudo*-regret (the true p of the pulled arm) rather than the 0/1 reward?
2. Why does fixed epsilon-greedy have regret that grows linearly with time?
3. In Thompson sampling, what does Beta(1 + successes, 1 + failures) represent?
4. Why does Thompson sampling explore "in proportion to doubt"?
5. Why are ties broken at random in epsilon-greedy instead of by `argmax`?
6. What does UCB1 do before it has pulled every arm once, and why?
7. Why does the experiment pre-draw the coin flips (`coins`) for each run?
8. A product manager asks: "Why not run an A/B test across the five creatives for a week and then pick the winner?" What does a bandit do differently, and what does each approach cost?

<details><summary>Answers</summary>

1. Regret = expected reward of always playing the best arm minus the expected reward of the arms actually played. Pseudo-regret uses the arm's true mean, so it scores decisions and not coin-flip luck; it has lower variance and the same expectation.
2. It explores a fixed fraction epsilon of the time forever. Each exploration pull picks a suboptimal arm with probability about (K-1)/K and loses its gap, so the expected loss per step never shrinks: about epsilon * average gap per step.
3. The posterior distribution of that arm's success probability, starting from a uniform prior Beta(1, 1).
4. An arm is played with the probability that it is the best one given the data. Arms with wide posteriors sometimes produce large draws and get tried; arms that are clearly worse almost never do.
5. At the start every mean is 0, so `argmax` would always pick arm 0 and the policy would depend on arm order.
6. It plays each untried arm once, because the bonus is undefined (divide by zero) for n = 0, and an untried arm should count as infinitely uncertain.
7. So every policy faces the same luck within a run (common random numbers), which makes the comparison fairer and less noisy.
8. An A/B test splits traffic evenly for the whole test, so it pays full price on the bad arms until the end but gives a clean, unbiased comparison. A bandit shifts traffic to better arms as evidence comes in, losing less revenue during the test, but its estimates for the losing arms are less precise and it is harder to analyse with standard statistics.
</details>

**Interview angle (30 seconds):** "I started from the standard Bernoulli bandit:
epsilon-greedy, UCB1 and Thompson sampling. One result surprised me: UCB1 did
worst, because its bonus assumes rewards spread over [0, 1] and click rates are
tiny. That is why I used a variance-scaled bonus for revenue later."

---

## Stage 1: The Market

**You are learning:** How first-price auctions, bid shading and floors interact,
and how to build a simulator with a ground truth you can score against.

**Read first:**
- Any short explainer on header bidding and first-price auctions (search "header bidding first-price auction bid shading").
- Myerson's result in one line: with i.i.d. regular values in a second-price auction, the optimal reserve does not depend on the number of bidders. For U[0, 1] values it is 0.5.

**Read the code:** `floorlab/market.py`: the module docstring, `MarketConfig`,
`Market.draw`, `Market.revenue`, then `expected_revenue_curve` and `Oracle`.
Then `tests/test_market.py`.

**Run:** `python -m experiments.s1_market`

**What you should see:** No floor earns RPM 0.816. The best single floor ($0.94)
earns 0.868 (+6.4%). The best floor per segment earns 1.040, another +19.9%. In
a second-price auction the same comparison gives only +1.4%.

**Key derivation (be able to do this on a whiteboard):** With floor f, bidders
with value below f drop out and the rest bid at least f. If the top bid B1 is
above f, its bidder's value is above f too (bids never exceed values), so the
winning bid is max(B1, f) whenever anyone is left, i.e. whenever V1 >= f. So
revenue is `1{V1 >= f} * max(B1, f)`, and expected revenue over n draws is

    [ sum of B1 where B1 >= f  +  f * ( #{V1 >= f} - #{B1 >= f} ) ] / n

which one sort plus binary searches gives for any number of floors.

**Exercises:**
1. Set `target_sd` to 0.05 (every bidder knows the market price exactly). Predict what happens to the value of floors.
2. Double every `bidders_by_geo` value. Predict whether the best floors move up or down, and whether floors become worth more or less.
3. In a second-price auction, why is the best static floor ($0.51) so much lower than in first-price ($0.94)?

**Quiz:**

1. Why do bidders shade in first-price auctions but (ideally) not in second-price?
2. Name the two effects of raising a floor in this market. Which one costs revenue?
3. Why are floors worth +19.9% in first-price but only +1.4% in second-price here?
4. Why model bidders as bidding toward a market-price estimate rather than a fixed fraction of value? What would change with a fixed fraction?
5. Why does the oracle use expected revenue from 200,000 draws instead of the realised revenue in a run?
6. What does `test_oracle_curve_matches_brute_force` protect against?
7. Why can the best floor be above the median bidder value?
8. Thin segments (few bidders) have a higher best-floor-to-value ratio. Why?

<details><summary>Answers</summary>

1. In first-price the winner pays its own bid, so bidding below value keeps some surplus. In second-price the winner pays the second-highest bid, so bidding your true value is optimal (truthful).
2. Higher price: bidders above the floor must bid at least the floor (claws back shading). Lost fill: bidders below the floor drop out, and if nobody is left the impression is unsold. Lost fill costs revenue.
3. Shading leaves a gap between the top bid and the top value that a floor can capture. In second-price there is no shading; the reserve only matters when the second-highest bid is low, which is rare with several bidders.
4. Real shading algorithms aim at the price needed to win. With a fixed fraction (say 70% of value), the top bid tracks the top value closely in thick markets, so floors capture little. I tried this first: floors were worth almost nothing, which did not match what publishers see.
5. Realised revenue includes random luck; expected revenue isolates the quality of the floor decision. Regret computed on expectations has much lower variance.
6. That the fast sort-and-search formula gives exactly the same answer as pricing each floor directly on the same draws.
7. Bids are capped near the market-price estimate, but some bidders value the impression far above it. A floor above the median value still sells to them at the floor, which is more than they would have bid.
8. With few bidders, competition does not push the top bid up, so shading leaves a larger gap between bid and value, and there is more for a floor to capture relative to the bid level.
</details>

**Interview angle:** "I built the market first, with a known ground truth, so I
could measure regret exactly. The key fact is that revenue at any floor depends
on just three numbers per impression, which made the oracle exact. It also
reproduces Myerson's reserve price of 0.5 for uniform values, which a test checks."

---

## Stage 2: One Bandit per Segment

**You are learning:** Bandits with continuous rewards, Gaussian Thompson
sampling, batch updates, and comparing policies fairly.

**Read the code:** `floorlab/policies.py`: `CellStats` (especially `posterior`),
`ThompsonFloors`, `UCBFloors`, `EpsilonGreedyFloors`. Then `floorlab/runner.py`
and `experiments/s2_floor_bandits.py`.

**Run:** `python -m experiments.s2_floor_bandits`

**What you should see:** Thompson sampling lifts RPM 13.9% over the best static
floor and closes 70% of the gap to the oracle. In the first 120k impressions it
earns less than the static floor (0.851 vs 0.868): it is paying to explore 25
floors in 27 segments.

**Exercises:**
1. Use 10 floor levels instead of 25 (`np.geomspace(0.1, 20, 9)` plus 0). Predict: faster learning or a worse final RPM, or both?
2. Set the batch size to 200 and the number of batches to 3,000 (same total traffic). Predict the effect on Thompson sampling.
3. Change UCB's `c` to 0.3 and 3.0.

**Quiz:**

1. Revenue per impression is not 0/1. How does `CellStats.posterior` turn sums into a posterior for each arm's mean?
2. What do `k0` and `v0` control? What happens to an untried arm's posterior?
3. Why do all policies see the same impression stream for a given seed? What is this technique called?
4. Why decide floors per batch of 2,000 impressions instead of per impression?
5. Why compare against the best static floor rather than no floor?
6. What does "gap closed = 70%" mean?
7. Why does Thompson sampling lose to the static floor early on?
8. Why is per-impression revenue variance so large, and why does that matter for learning?

<details><summary>Answers</summary>

1. It keeps count, sum and sum of squares per (segment, floor). Posterior mean = (k0 * prior mean + sum) / (k0 + n); variance of the mean = sigma^2 / (k0 + n), where sigma^2 blends a prior variance with the arm's own sample variance. It is a Gaussian approximation, justified by the central limit theorem once an arm has a few hundred impressions.
2. k0 is how many impressions the prior mean is worth; v0 is how many the prior variance is worth. An untried arm gets the segment's pooled mean with a wide spread, so its draws are sometimes large and it gets tried.
3. Common random numbers. Differences between policies then come from their decisions, not from one policy drawing richer traffic, which cuts the variance of the comparison.
4. Real floor rules are pushed to ad servers periodically, and reporting comes back in aggregates. It also makes updates vectorised and fast.
5. No floor is a weak baseline; a publisher already uses some floor. The best static floor (tuned with the oracle) is the strongest version of what exists, so the lift over it is a conservative estimate.
6. Of the RPM difference between the best static floor and the per-segment oracle, the policy recovers 70%.
7. It starts knowing nothing and must try each of 25 floors in each of 27 segments; the static floor starts at a good value on day one.
8. Many impressions are unsold (0) and sold prices have a long right tail. High variance means each arm needs many impressions before its mean is known, which is exactly why learning 675 (segment, floor) cells from scratch is slow.
</details>

**Interview angle:** "Revenue isn't a click, so I used Gaussian Thompson
sampling on per-arm sufficient statistics, and a variance-scaled UCB. Per-segment
Thompson sampling got +13.9% over the best static floor, but it paid for it early:
for the first 120k impressions it earned less than the static floor."

---

## Stage 3: Predict the Bid Level, Learn the Multiplier

**You are learning:** Model-based exploration, partial pooling (shrinkage),
censoring, and why non-stationary rewards break naive bandits.

**Read the code:** `PredictedFloor` in `floorlab/policies.py`: `levels`,
`choose`, `update`. Then `experiments/s3_predicted_floor.py`.

**Run:** `python -m experiments.s3_predicted_floor`

**What you should see:** The per-format predicted floor earns +16.8% over the
static floor, closes 85% of the gap, and earns 0.982 in its first 120k impressions
(Thompson sampling: 0.851). In the 9 rare segments its regret is half of Thompson
sampling's. In the last 120k impressions Thompson sampling is ahead (1.029 vs 1.023).

**Three design decisions to be able to defend:**
1. **Why an unfloored holdout?** With a floor, bids below it are never seen and bids above it are pushed up to it, so floored traffic gives a censored, biased view of demand. Unfloored traffic shows the real top bid. It costs revenue, so it shrinks from 10% to 1%.
2. **Why partial pooling?** A segment with 0.1% of traffic gets about 2 impressions per batch. Its bid level is the weighted average `(n * own mean + k0 * parent mean) / (n + k0)`: mostly its parent group's level at first, mostly its own once data arrives.
3. **Why gamma = 0.99 on the multiplier bandit?** Its rewards are revenue divided by the *estimated* bid level, and that estimate changes as data comes in. Without forgetting, evidence gathered under early, wrong levels locked one seed onto a multiplier of 1.08 when the best is about 1.8. With gamma = 0.99 every seed converged.

**Exercises:**
1. Set `pool_strength` to 1 (no pooling) and to 1,000. Predict the effect on rare-segment regret.
2. Set `holdout=0.05, min_holdout=0.05, holdout_decay=1.0`. Predict the effect on the last 120k RPM.
3. Set `gamma=1.0` for the per-format policy and run 8 seeds. Look at the spread across seeds.

**Quiz:**

1. What is censoring here, and why does it bias a bid-level estimate made from floored traffic?
2. Write the partial-pooling formula and explain what `k0` means in plain words.
3. Why divide revenue by the segment's bid level before updating the multiplier bandit?
4. Why does "one multiplier per format" beat "one shared multiplier"? Why not one per segment?
5. Give two reasons the predicted floor ends below per-segment Thompson sampling.
6. Why does a bandit with non-stationary rewards need forgetting even when the market is not changing?
7. How does this policy relate to "predict how buyers will value an impression, then set the floor"?
8. How would you get the best of both: fast start and a high ceiling?

<details><summary>Answers</summary>

1. A bid below the floor is never submitted, so it is never observed; bids above the floor are pushed up to it. Floored traffic therefore over-represents high bids, and an average of observed bids overestimates the level.
2. level_s = (n_s * mean_s + k0 * mean_parent) / (n_s + k0). k0 is the number of the segment's own observations at which it trusts itself as much as its parent group.
3. So rewards from a $5 video segment and a $0.40 banner segment are on the same scale and can teach one shared bandit. In those units the best multiplier is about 1.8 for banner, 2.2 for native and 2.6 to 3.0 for video in this market.
4. The best multiplier varies mostly by format (it depends on how dispersed values are), so a shared one is biased for video and native. One per segment would bring back the slow, sparse learning of Stage 2.
5. The holdout sells some traffic with no floor (lost revenue), and one multiplier per format cannot match every segment's best floor exactly.
6. Because the reward of each arm depends on the policy's own estimates, which are still changing. Old evidence was measured under different estimates and is stale.
7. The holdout bid level is the "predict how buyers will value it" step; the multiplier bandit learns how far above that prediction the floor should sit.
8. Use the predicted floor as the prior for per-segment Thompson sampling, or switch a segment to its own bandit once it has enough data. (I tried a hierarchical prior on the multiplier; it did not beat per-format here because the best multiplier barely varies within a format in this simulator.)
</details>

**Interview angle:** "Per-segment bandits learn slowly because rare segments get
almost no data. So I predicted each segment's bid level from a small unfloored
holdout, with partial pooling for rare segments, and learned one floor multiplier
per format on top. It learned 15% faster early and halved regret in rare segments.
I also hit a real bug: the multiplier bandit locked onto a bad value on one seed,
because its rewards depended on estimates that were still moving. Forgetting fixed it."

---

## Stage 4: The Market Moves

**You are learning:** Non-stationary bandits, discounting, and asymmetric losses.

**Read the code:** `CellStats.decay`, `level_gamma` in `PredictedFloor.update`,
and `experiments/s4_drift.py`.

**Run:** `python -m experiments.s4_drift`

**What you should see:** After a 40% Q4 spike in tier-1 values, every learning
policy adapts well. After a 40% January drop in all values, per-segment Thompson
sampling earns *less than the static floor* (0.470 vs 0.481). Discounted Thompson
sampling recovers slowly (0.551 in the last 120k). The adaptive predicted floor
keeps 93.5% of the new oracle.

**Exercises:**
1. Try `gamma=0.995` and `gamma=0.95` for discounted Thompson sampling. Predict the before-shift and after-shift RPM.
2. Make the drop 20% instead of 40%.
3. Shift only the number of bidders in tier 3 (`bidder_mult_by_geo`). Which policy suffers most?

**Quiz:**

1. Why is a market drop much more costly than a spike for a policy that adapts slowly?
2. What is the half-life of evidence with gamma = 0.98 per batch?
3. Why does discounted Thompson sampling earn less than plain Thompson sampling *before* the shift?
4. Why does the predicted floor adapt better than per-segment bandits after a drop?
5. Why does the adaptive version keep a 3% holdout instead of 1%?
6. How would you detect a shift instead of always forgetting?
7. Name two real events that cause shifts like these in ad markets.

<details><summary>Answers</summary>

1. Asymmetric loss. After a spike, old floors are too low: the publisher leaves some money on the table but still sells. After a drop, old floors are too high: many bidders fall below them and impressions go unsold.
2. ln(0.5) / ln(0.98), about 34 batches (about 69,000 impressions).
3. Forgetting keeps the effective sample size small, so it keeps exploring 25 floors in every segment even when nothing has changed. Exploration costs revenue.
4. Its floor is a multiple of the measured bid level. When bids fall, the holdout sees it within a few batches and every floor falls with it, without relearning the multiplier.
5. Forgetting shrinks the effective number of holdout observations; at 1% the bid-level estimates got too noisy and cost revenue in a stable market. A 3% holdout balanced the two (I tuned this across the stable, spike and drop scenarios).
6. Change detection on the holdout bid levels or on the gap between predicted and observed revenue (for example a CUSUM or a sliding-window test), then reset or shorten memory only when a change is flagged.
7. Seasonal budgets (Q4 highs, the January drop), a large DSP joining or leaving, a privacy change that removes user IDs and lowers bids, or a major news event.
</details>

**Interview angle:** "I tested two shifts. A spike was harmless, but a 40% drop
made the plain bandit worse than a static floor, because floors that are too high
lose fill. Forgetting old bid levels fixed it: the predicted floor kept 93.5% of
the new oracle revenue."

---

## Stage 5: Prove It with an A/B Test

**You are learning:** Ratio metrics, confidence intervals for them, sample size,
A/A tests and the peeking problem.

**Read first:** Kohavi, Tang and Xu, *Trustworthy Online Controlled
Experiments*, the chapters on A/A tests and on variance.

**Read the code:** `floorlab/stats.py` (all four functions), then
`experiments/s5_ab_test.py`.

**Run:** `python -m experiments.s5_ab_test`

**What you should see:** Measured lift 13.4% against a true lift of 13.4%.
Delta-method interval 12.6% to 14.1%; paired block bootstrap 11.8% to 14.7%. Lift
in the first quarter of the test 10.6%, last quarter 13.8% (true values). Fill
rate is almost unchanged (68.2% vs 68.8%); the gain is price (eCPM $1.44 vs $1.26).
A/A false-positive rate: 4.5% with one look, 27% with 20 looks.

**Exercises:**
1. Use 10 blocks instead of 40. Predict how the bootstrap interval changes.
2. Run the A/A check with 5 looks. Predict the false-positive rate.
3. Compute how long the test must run to detect a 2% lift, in impressions per arm.

**Quiz:**

1. Why is RPM lift a ratio, and why does that need the delta method or a bootstrap?
2. Why is the block bootstrap interval wider than the delta-method interval here?
3. Why resample the *same* blocks for both arms?
4. Derive the sample-size formula. Why does halving the detectable lift quadruple the sample?
5. What is an A/A test, and what result should it give?
6. Why does checking the test 20 times and stopping at the first significant result give a 27% false-positive rate?
7. The treatment's fill rate went down slightly but RPM went up 13%. Explain using RPM = fill rate x eCPM.
8. The lift in the first quarter is lower than in the last. What does that mean for how long the test should run?
9. Name one way to cut the variance of the test (so it needs fewer impressions).

<details><summary>Answers</summary>

1. RPM is total revenue divided by impressions in each arm, and lift is RPM_t / RPM_c - 1, a ratio of two random means. Its variance is not a simple sum, so you linearise it (delta method) or resample (bootstrap).
2. The treatment learns during the test, so its revenue changes over time. Impression-level independence understates that variation; resampling whole time blocks keeps it.
3. Both arms share the same time periods, so pairing keeps shared time effects (day of week, market moves) from inflating the variance of the difference.
4. For a two-sample z-test with equal arms, n per arm = 2 (z_{1-alpha/2} + z_power)^2 sigma^2 / delta^2, with delta the absolute effect. delta enters squared, so halving it multiplies n by 4.
5. Split traffic into two groups that get the same treatment and run the same analysis. About 5% of A/A tests should come out "significant" at alpha = 0.05; much more means the method or the randomisation is broken.
6. Each look is another chance for noise to cross the threshold, and stopping at the first crossing keeps those false alarms. Fixes: fix the sample size in advance, or use sequential tests with corrected thresholds.
7. Higher floors lose a few marginal impressions (fill down 0.6 points) but every sold impression pays more (eCPM up 14%), and the second effect is much larger.
8. A short test would measure the learning period and understate the steady-state lift. Run long enough to get past learning, or report the steady-state window separately.
9. CUPED: adjust each unit's metric using its pre-experiment value (for example a segment's past RPM), which removes variance that both arms share. Stratifying by segment works too.
</details>

**Interview angle:** "I didn't trust the simulator's own scoring alone, so I ran
it as an A/B test: 13.4% RPM lift, interval 11.8% to 14.7%, matching the true lift.
I checked the method with an A/A test (4.5% false positives) and showed that
peeking 20 times pushes that to 27%."

---

## Questions to Practise Out Loud

1. Walk me through this project in two minutes.
2. Why Thompson sampling instead of UCB?
3. How would you run this at 500 billion impressions a day? (Sketch: aggregate revenue per segment and floor in a streaming job, Spark or Flink; recompute floors every few minutes; push floor tables to ad servers' memory; keep holdouts as a traffic split; add a guardrail that rolls back if fill rate falls below a threshold.)
4. What happens when DSPs learn your floors and change how they bid?
5. How would you use real bid logs instead of a simulator, given that bids below the floor are never seen?
6. Your A/B test shows +3% with an interval of -1% to +7%. What do you tell the product manager?
7. Which assumption in your simulator would you most like to test against real data, and why?
8. Where would gradient boosting or a CTR model fit into this system?
