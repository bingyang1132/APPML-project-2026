# Same AUC, Different Player: Can Cheap Metrics Pick the Best Value Network?

Bingyang Liu, Aditi Ajith Pujar, Daniel Dubose, Nicholas Watanabe

Type II project (type of analysis). Report draft, 2026-11-28; the final report is due 2026-12-07. Every number is
from `results/final/` of this repository; the file is named where a number first appears.

## 1. Introduction

### 1.1 Background

*Twilight Struggle* is a two-player card game about the Cold War. Each player holds a hidden hand of cards, dice
decide coups and other actions, and a game lasts ten turns; in each turn the two sides alternate playing cards, and
one player's play of one card, with everything it triggers, is an *action round*. We play it on our own
open-source engine (ts-env, `third_party/ts-env`, commit `544e59a`). The engine splits every move into small
*decisions* (which card, how to use it, which country, ...), each a choice among a short menu of legal options;
we call these options *candidates*. A game has a few hundred decisions.

A *value network* takes a position, encoded as the 3,081 numbers that one side can see (84 countries × 27
features, 153 global features and six 110-card blocks), and outputs the probability that this side eventually
wins. It is trained as a binary classifier on positions recorded from many games, each labelled with that game's
final result for the side (1 win, 0.5 draw, 0 loss).

A value network becomes a player by looking one move ahead: at each decision it tries every candidate, scores the
resulting position with the network and plays the candidate with the highest score (section 3.1 gives the exact
procedure). What finally matters about a value network is therefore whether it wins when it plays this way.

### 1.2 Question

A project that trains value networks produces many of them and has to keep the one that plays best. Measuring
playing strength directly is expensive: telling two networks apart takes thousands of games, and 2,000 games
between two networks cost about 31 CPU core-hours (`cost.md`). A metric computed without playing costs a minute
or less per network. We ask:

**Can cheap metrics, computed without playing, pick out the network that plays best?**

The title names the effect in its simplest form: networks with practically the same AUC (section 4.1) that play at
clearly different strength. The setting is related to known mismatches between a model's training objective and
its downstream use, for example validation loss as a poor guide to control performance in model-based
reinforcement learning (Lambert et al., 2020) and the difficulty of selecting policies offline (Irpan et al., 2019;
Paine et al., 2020). Here both sides of the mismatch can be measured on the same 50 networks.

## 2. What we compare

We compare 50 value networks that differ in their *training recipe*: which games the training data come from, and
how large the network is.

### 2.1 Where the data come from

Training games were played by three kinds of players.

| Player | Code name | What it is |
|---|---|---|
| weak heuristic player | `greedy` (ts-env) | a hand-written positional heuristic; it often loses the game outright through its own blunders |
| strong heuristic player | `safe_greedy_static` (SafeGreedy) | the same heuristic, but it never takes a candidate that, from what it can see, loses on the spot |
| value-network self-play | - | a network of the recipe "Strong full" (seed 0) playing itself with the look-ahead: the full look-ahead (best 10 candidates, 4 samples) or a light one (best 5 candidates, 1 sample) |

Each heuristic pool has 100,000 games, in which 40% of the seats are the named player and the rest are variants of
it that play a random move 10% or 30% of the time, and a mostly random player (15% of the seats). Positions are
recorded at each decision with probability 0.04, from both sides' views. Every game whose seed is divisible by 10 is
held out of training. The self-play pools have 20,606 games (full look-ahead) and 20,025 games (light). The eight
data recipes:

| Data recipe | Code | Training data | Training positions |
|---|---|---|---|
| Weak 579k | `Sm` | the weak heuristic pool, games drawn in random order until 579,400 positions | 0.58 M |
| Strong 579k | `Nmt` | the strong heuristic pool, same rule | 0.58 M |
| Self-play full 579k | `Vf` | the full self-play pool | 0.58 M |
| Self-play light 579k | `V1o` | the light self-play pool | 0.58 M |
| Weak full | `S` | the whole weak heuristic pool | 1.65 M |
| Strong full | `N` | the whole strong heuristic pool | 2.91 M |
| Strong full + strong 579k | `Np` | the whole strong pool plus 0.58 M positions from further strong heuristic games | 3.49 M |
| Strong full + self-play 579k | `Vx` | the whole strong pool plus the full self-play positions | 3.49 M |

### 2.2 How large the network is, and the training seeds

The standard network is an MLP with two hidden layers of 512 GELU units and dropout 0.3 (written 512×2), trained
with binary cross-entropy, AdamW (weight decay 1e-3), a one-cycle learning-rate schedule with peak 1e-3, batch
2,048, for 3 epochs, keeping the epoch with the best held-out log-loss; inputs are standardised with the training
mean and standard deviation. A *training seed* fixes the initial weights, the minibatch order and dropout, and,
for the 579k recipes, which games are drawn. Each data recipe was trained with 5 seeds (s0 to s4): 40 networks.

On the data of "Strong full" we also trained networks of four other sizes with the same training settings:
MLP 128×2 (5 seeds), MLP 64×2 (1 seed), MLP 32×2 (1 seed), and a residual network with four hidden layers of
1,024 units, layer normalisation and residual connections (3 seeds). The training script for these reproduces the
standard network exactly when given the standard size and seed 0. That makes 10 more networks.

## 3. How true strength is measured

### 3.1 The player

Every game is played by the same procedure on both sides; only the value network changes (`pipeline/agent/`). At
each decision with more than one candidate:

1. **Prune.** Rank the legal candidates by SafeGreedy's static score and keep the best 10.
2. **Simulate fairly.** For each kept candidate, copy the game, re-deal everything the mover cannot see (the
   opponent's hand, the deck order, an unrevealed opponent headline) from the mover's point of view, and reseed the
   dice, with seeds that depend only on the game seed, the step and the sample number. Play the candidate, let
   SafeGreedy complete the mover's remaining choices for the same card, and continue until the current action round
   has fully resolved; decisions of the opponent inside that round (for example its choices in an event the mover
   triggered) are made by SafeGreedy playing as a punishing opponent. Read the value network at the first decision
   of the next action round, or use the exact result (1, 0.5, 0) if the game ended.
3. **Average.** If the simulation involved dice or hidden cards, repeat it with 4 samples and average. The samples
   are common to all candidates, so candidates are compared on equal luck.
4. **Filter.** Drop candidates after which the simulated continuation loses the game on the spot or that a static
   rule marks as self-losing; then drop candidates that leave the side with fewer safe cards than the action rounds
   it still has to play this turn (a count over the hand, the threat level and the remaining action rounds that
   names no card). The first non-empty set in the order "passes both filters", "passes the first filter", "all
   candidates" is kept; if every evaluated candidate is filtered out, the next 10 are evaluated.
5. **Choose** the remaining candidate with the highest averaged value; ties are broken by a seeded random draw.

A leak test (`pipeline/tests/test_no_leak.py`) checked on 320 positions that the look-ahead's values and choices do
not change when everything hidden from the mover is re-randomised, while an agent allowed to peek does change. It
covers the look-ahead up to the first decision that is not the mover's, without the continuation to the end of the
action round (step 2) and without the second filter (step 4); both run inside the same re-dealt copy, so they see
no more hidden information than the tested part.

### 3.2 The tournament

The design was fixed before the first game (section 3.4). Game seeds run from 7000 to 7249; each seed is played
twice, once from each side.

| Part | Pairs | Game seeds per network pair | Games |
|---|---|---|---|
| seven key recipe pairs (the pre-registered differences) | 7 | 50 | 17,500 |
| all other pairs among the 8 recipes | 21 | 20 | 21,000 |
| each recipe against SafeGreedy | 8 | 200 | 16,000 |
| the four other sizes against five recipes ("Strong full" 50 seeds, "Strong full + strong 579k" 20, three more recipes 10 each) | 20 | 10 to 50 | 10,000 |
| the four other sizes against SafeGreedy | 4 | 100 to 200 | 3,000 |
| **total** | | | **67,500** |

In a recipe pair, each of the five networks of one recipe plays each of the five of the other (25 network pairs),
on a block of seeds that depends on the opponent's seed index, so the same game seeds recur everywhere and can be
resampled jointly. The games ran on one machine with 110 processes in 478 minutes, with 0 errors, 0 aborted games
and no seed missing a side (`strength_scale.md`).

### 3.3 Elo and intervals

We fit a Bradley–Terry model (Bradley and Terry, 1952) by maximum likelihood: the expected score of A against B is
1 / (1 + 10^(−(E_A − E_B)/400)), with a win counting 1 and a draw 0.5. The ratings E are on the Elo scale (Elo,
1978): a difference of 0 is an even match, 100 means about 64% for the stronger side, 200 about 76%. SafeGreedy is
fixed at 0. The main fit is at recipe level (9 participants: the 8 recipes and SafeGreedy; a game between two
networks counts for their recipes); network-level fits give each network its own rating (41 participants for the
standard-size networks, 51 with the other sizes).

All value networks beat SafeGreedy by a wide margin (SafeGreedy scores 1.7% to 14.1% against the eight recipes),
so the zero point sits close to the ceiling and only differences between networks are interpreted. The model fits
the games: with the bootstrap variance as the error model, the pre-registered Pearson test gives X² = 11.2 on 28
degrees of freedom (p = 1.00), and the network-level deviance is 612 on 700 degrees of freedom (p = 0.99).

Intervals are 95% two-level bootstrap intervals with 2,000 replicates (Efron and Tibshirani, 1993). Each replicate
draws, at the same time, a weight for every game seed (resampling games) and a multiset of training seeds inside
every recipe (resampling networks), and refits. An interval therefore covers both the luck of the games and the
luck of training. A difference is *positive* when the lower end is above 0, *negative* when the upper end is below
0, and otherwise "the interval contains 0".

### 3.4 Pre-registration

The question, participants, game plan, statistics and decision rules (sections 3.2, 3.3 and 6.4) were written down
and hashed at 10:32:59 on 2026-11-27, before the first game started at 10:33. The metric definitions and the rules
of section 5 had been fixed earlier, before any correlation with Elo was computed, and were run unchanged. The
predictions of section 6.4 were added in two hashed parts: the direction given by per-move regret at 11:12 (no Elo
used, no game read), and the Elo calibration of both metrics at 18:35, after the standard-size networks had been
fitted and before any game of the other-size networks was analysed. One deviation: an interim reading of the
standard-size games was made while the games were running; none of its numbers is used. The original records
are kept on the lab server and are available on request; their SHA-256 fingerprints and an English translation are
in `results/final/prereg/`.

### 3.5 Result: the strength scale

| Data recipe | Elo [95%] | Elo of seeds s0 to s4 | sd over seeds (Elo) |
|---|---|---|---|
| Strong full + strong 579k | 658 [623, 695] | 631, 651, 684, 666, 682 | 22 |
| Strong full | 632 [602, 666] | 615, 635, 659, 641, 632 | 16 |
| Strong full + self-play 579k | 614 [580, 650] | 629, 594, 628, 645, 594 | 23 |
| Strong 579k | 580 [540, 623] | 536, 596, 565, 593, 629 | 35 |
| Self-play light 579k | 508 [470, 549] | 554, 509, 527, 489, 475 | 31 |
| Self-play full 579k | 503 [468, 543] | 539, 524, 487, 498, 482 | 24 |
| Weak full | 444 [405, 491] | 502, 452, 407, 427, 443 | 36 |
| Weak 579k | 352 [301, 406] | 399, 326, 296, 327, 413 | 51 |

The seeds of a recipe spread by a standard deviation of 16 to 51 Elo, against a game-noise standard deviation of
13 to 15 Elo per network, so the seeds really differ. All pre-registered differences between recipes and the full
score matrix are in `strength_scale.md`.

## 4. Two kinds of cheap metrics

### 4.1 Kind 1: are the predictions accurate?

A *held-out set* is a collection of positions from games that were not used in training and whose results are
known (both sides' views; terminal positions excluded). We have four, one per pool: weak heuristic, strong
heuristic, light self-play and full self-play, about 640,000 positions in all. On a held-out set we compute:

- *log-loss*: the mean of −[y log p + (1 − y) log(1 − p)] over positions, where p is the network's win probability
  and y the result; lower is more accurate;
- *AUC*: the probability that a randomly drawn won position gets a higher p than a randomly drawn lost one (draws
  left out); higher is better;
- the *Brier score* (mean squared error of p) and the *calibration error* (ECE, 15 equal-width bins).

Each is computed on each held-out set and on the four combined with equal weight per set. Using kind 1 requires
choosing whose games the held-out set comes from.

### 4.2 Kind 2: are the chosen moves right?

We sampled 20,000 decisions from recorded games in which networks of two of the strongest recipes played networks
of "Strong full"; only their positions are used. Every candidate of every decision was re-evaluated with the
player's procedure (steps 1 to 4 of section 3.1), which gives each network's reading of
every candidate on 24 look-ahead samples. Only decisions with at least two candidates left after the filters count
(19,681).

- The tested network's *choice* is the candidate with the highest mean reading over samples 0 to 3, as in play.
- The *reference* reading of a candidate is the mean over samples 8 to 23 of the reference networks' readings,
  averaged over those networks. The main reference is the 15 networks of the three strongest recipes ("Strong full
  + strong 579k", "Strong full", "Strong full + self-play 579k"), without the tested network itself. The tested
  network and the reference never share a sample.
- *Per-move regret* = the reference reading of the reference's best candidate minus the reference reading of the
  tested network's choice, averaged over decisions. Unit: win probability per decision; lower is better. Recipe
  means range from 0.0039 ("Strong full") to 0.0121 ("Weak 579k") (`network_metrics.csv`).

Variants, all pre-registered: agreement with the reference's choice; the order correlation between the network's
and the reference's readings of the candidates; and four other references: the strong ensemble without the tested
network's whole recipe, the five 128×2 networks (independent reference A; they had not played when the reference
was defined), five networks of a recipe that is not on the scale (independent reference B), and the population of
all other recipes' networks. A further pre-registered metric without a reference, choice stability (how often the
network makes the same choice on different look-ahead samples), is reported in `metric_validity.md`.

### 4.3 Cost

| | One-time | Per network |
|---|---|---|
| held-out metrics | none | about 1 GPU-second (about 640,000 positions at about 620,000 per second) |
| per-move regret | rebuilding the 20,000 decisions and scoring them with the reference: about 10 core-hours | about 1 CPU core-minute (about 450,000 positions at 7,600 per second on one core) |
| playing, 2,000 games | none | about 31 core-hours (55 CPU-seconds per game) |

Per network, per-move regret is about 2,000 times cheaper than a 2,000-game comparison, and held-out metrics are
cheaper still (`cost.md`).

## 5. How we judge a metric

A metric is useful when it orders networks as Elo does. We use the Spearman rank correlation ρ between the metric,
signed so that larger means "predicted stronger", and Elo: +1 is complete agreement, 0 none, −1 complete reversal.
Two levels answer two different practical choices:

| Level | Points | What it answers |
|---|---|---|
| between recipes | the 8 recipe means of metric and Elo | which way of producing training data is best |
| within recipes | the 40 networks after subtracting each recipe's mean from metric and Elo | which of five training runs of one recipe is best |

We also report all 40 networks pooled and the 30 networks outside the two weak-heuristic recipes. Intervals come
from 1,000 bootstrap replicates that jointly resample the Elo (from the tournament bootstrap), the metric's own
measurement noise (positions or decisions, resampled by game) and the networks (seeds inside recipes for the
pooled levels, whole recipes for the within level).

Because Elo is measured with noise, even a metric equal to the true Elo would not reach ρ = 1. Shrinking the
observed Elo to its estimated true variance and adding back one bootstrap draw of noise gives the ceiling: 1.00
between recipes and 0.96 within.

Decision rules: a metric is *usable* at a level when the lower end of its interval is above 0. A move-choice metric
is *clearly better* than the held-out controls (log-loss and AUC on the four held-out sets with equal weight) when,
on the 30 networks outside the weak-heuristic recipes, the paired bootstrap intervals of both differences in ρ have
their lower ends above 0.

## 6. Results

### 6.1 Answer

No. For the 50 networks and the player studied here, cheap metrics cannot reliably pick out the strongest network.
Each kind works only within a limited range, fails outside it, and both underestimate how large the differences in
strength are.

### 6.2 Kind 1 depends on the held-out set and is blind within a recipe

| Metric | between recipes | within recipes | same-recipe pairs ordered right (of 80) |
|---|---|---|---|
| log-loss, strong heuristic held-out set | +0.98 [+0.90, +1.00] | +0.11 [−0.32, +0.41] | 53% |
| AUC, strong heuristic held-out set | +0.98 [+0.90, +1.00] | +0.20 [−0.23, +0.53] | 57% |
| log-loss, weak heuristic held-out set | −0.95 [−0.98, −0.88] | −0.06 [−0.34, +0.29] | 54% |
| log-loss, four sets, equal weight (control) | +0.33 [−0.07, +0.83] | −0.03 [−0.37, +0.24] | 46% |
| AUC, four sets, equal weight (control) | +0.93 [+0.83, +0.95] | +0.02 [−0.44, +0.35] | 50% |

Between recipes the same metric is almost perfect or almost perfectly reversed depending on the held-out set:
the networks trained on the weak heuristic player's games predict its games best and play worst (Figure 1,
`results/final/figures/fig1_between_recipes.png`). Within recipes no held-out metric is usable (every held-out
metric's interval contains 0; `metric_validity.md`). The five "Strong full" networks, for example, have AUC between
0.9040 and 0.9045 and Elo between 615 and 659 (Figure 2).

### 6.3 Per-move regret works at both levels, for networks of one size

| Metric | between recipes | within recipes | same-recipe pairs ordered right |
|---|---|---|---|
| per-move regret, strong ensemble (main) | +0.95 [+0.93, +1.00] | +0.57 [+0.12, +0.82] | 64% |
| agreement with the strong ensemble | +0.98 [+0.93, +1.00] | +0.59 [+0.12, +0.80] | 68% |
| per-move regret, independent reference A | +0.98 [+0.93, +1.00] | +0.59 [+0.13, +0.81] | 70% |
| per-move regret, independent reference B | +0.98 [+0.90, +1.00] | +0.63 [+0.15, +0.81] | 64% |
| per-move regret, population reference | +1.00 [+0.93, +1.00] | +0.64 [+0.15, +0.85] | 68% |

Every move-choice metric is usable at both levels, whichever reference it uses. In the pre-registered test, on the
30 networks outside the weak-heuristic recipes, per-move regret's ρ exceeds that of four-set log-loss by +0.96
[+0.47, +1.28] and that of four-set AUC by +0.26 [+0.06, +0.41], so it is "clearly better"; so are agreement and
regret against independent reference A. Choice stability, the fourth pre-registered metric, fails (its sign is
reversed). Compared after the fact with the best held-out metric (log-loss on the strong heuristic games), regret
is ahead within recipes by +0.46 [+0.02, +0.78] and level with it between recipes (−0.02 [−0.05, +0.07]).

### 6.4 When the network size changes, per-move regret gets the direction wrong

Prediction procedure (pre-registered): fit Elo against the metric by least squares on the 30 standard-size
networks outside the weak-heuristic recipes, apply the line to the other-size networks, and report the difference
to the five standard-size "Strong full" networks. Rule: a prediction is right when the measured two-level interval
excludes 0 on its side, wrong when it excludes 0 on the other side, and undecided otherwise. Brackets in the
prediction columns are 95% prediction intervals.

| Network | Seeds | log-loss prediction | per-move regret prediction | Measured [95%] | Verdict log-loss / regret |
|---|---|---|---|---|---|
| 128×2 | 5 | +12 [−32, +56] | −1 [−31, +29] | +24 [+2, +46] | right / wrong |
| 64×2 | 1 | +12 [−54, +78] | −4 [−57, +48] | +42 [+18, +66] | right / wrong |
| 32×2 | 1 | +8 [−57, +72] | −19 [−72, +34] | +46 [+23, +69] | right / wrong |
| residual 1024×4 | 3 | −21 [−74, +33] | −15 [−51, +20] | +25 [−1, +52] | undecided / undecided |
| three smaller, equal weight | | +11 | −8 | +37 [+20, +55] | |

The three smaller networks are stronger than the standard size; per-move regret predicted them weaker, and held-out
log-loss predicted the right direction but about a third of the size. Both predicted the larger network weaker; it
is not (Figure 3). Both metrics underestimate all four (`capacity.md`). The 64×2 and 32×2 networks have one seed
each, so their intervals contain only game noise.

## 7. Discussion: why the two kinds behave this way

This section is a reading of the evidence, not a tested claim; section 9 lists the two questions it leaves.

Kind 1 measures how accurate the win probability is on average, over many positions from many games. Most of that
accuracy is about telling apart positions that differ a lot. The player uses only the order of a few candidates
inside one position, whose resulting positions are nearly the same, and the differences that decide are small:
the strongest networks lose about 0.004 win probability per decision against the reference. A network can be
accurate on average and still order these near-ties badly, and which positions the held-out set contains decides
which errors count. That fits section 6.2.

Kind 2 measures the order directly, which is why it tracks playing within a network size. But it measures
agreement with a reference, not with the truth: a network that orders candidates the way the reference does scores
well. All networks of the main reference have the standard size, so a network of another size that orders
candidates differently, and in games better, is scored as worse; that fits section 6.4. Read after the fact, the
population reference, which includes the 128×2 networks, predicts all four other-size networks to be stronger
(+15, +42, +38, +18; `capacity.md`). This is consistent with the reading but is not independent evidence for it.

Both kinds turn metric differences into Elo through a line fitted on networks that differ in their data. Networks
that differ in size need not lie on that line, which would explain why both underestimate them.

## 8. Where to go

Where no cheap metric is valid, the only way to compare networks is to play them, so the speed of evaluation is
the bottleneck. Fields without a good cheap metric are in the same position, and there making evaluation itself
faster becomes a research direction.

**(a) Make playing cheaper.** Three engine changes make copying a game state, which the player does about 22 times
per decision, cheap; no rule and no random draw changes. On 15 recorded games replayed on both engines, a game
took 289 CPU-seconds before and 27 after (10.9 times faster), and every check found identical games
(`results/engine/`). The 67,500-game tournament took 478 minutes on 110 processes; before the change it would have
taken about 3.6 days (extrapolated, not measured).

**(b) Use each cheap metric only within its range.**

| Comparison | Kind 1 (held-out) | Kind 2 (per-move regret) |
|---|---|---|
| recipes of one network size | yes, if the held-out set comes from the right games (here, the strong heuristic player's) | yes |
| networks of one recipe | no | yes (ρ = +0.57) |
| networks of different sizes | direction only, gap underestimated | no |

Everything outside these ranges has to be played.

**(c) Train on what kind 2 measures.** A ranking loss over the candidates of a decision (for example a pairwise
loss in the style of RankNet; Burges et al., 2005) instead of a loss on each position's result.

## 9. Open Questions

Being worked on:

- Move-level accuracy against real outcomes: does a network predict how much a move changes the win probability,
  measured by games played on from that point, and does this accuracy track playing strength at both levels and
  across sizes?
- Why networks of different size, trained on the same data, play differently enough that per-move regret fails
  across sizes: incomplete training or overfitting, a reference that favours networks like itself, different
  learned functions, or smoother readings of smaller networks that order near-ties better.

Possible next steps:

- Does a ranking loss make a stronger player?
- How should a held-out set be chosen so that it is known in advance to be trustworthy?
- How large is the noise of the evaluation itself (differences between candidates against the sampling error of
  the look-ahead), and what does reducing it gain? Not yet measured for the player used here.
- Does per-move regret depend on whose games supply the decisions? All 20,000 come from games between strong
  networks.
- Do these ranges hold for other ways of playing with a value network (deeper search, a policy network) and for
  other games?
- Make playing cheaper still: the engine is still most of the CPU time, so a compiled engine would pay off if it
  reproduced every stored game exactly.
- Toward a stronger player: expert human knowledge in the heuristic player; a language model as teacher, then
  distillation; temporal-difference self-play; iterating policy, value and search; inferring the opponent's hand.

## References

- Bradley, Terry. Rank analysis of incomplete block designs: I. The method of paired comparisons. Biometrika 39, 1952.
- Elo. The Rating of Chessplayers, Past and Present. Arco, 1978.
- Efron, Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.
- Lambert, Amos, Yadan, Calandra. [Objective Mismatch in Model-based Reinforcement Learning](https://arxiv.org/abs/2002.04523). L4DC 2020.
- Irpan et al. [Off-Policy Evaluation via Off-Policy Classification](https://arxiv.org/abs/1906.01624). NeurIPS 2019.
- Paine et al. [Hyperparameter Selection for Offline Reinforcement Learning](https://arxiv.org/abs/2007.09055). 2020.
- Burges et al. [Learning to Rank Using Gradient Descent](https://doi.org/10.1145/1102351.1102363) (RankNet). ICML 2005.

## Appendix A. Changes from the proposal

| Proposal (October) | This report |
|---|---|
| about 12 value functions of different model families on one training pool | 50 networks: 8 data recipes × 5 seeds at one size, plus 4 other sizes |
| strength = 200 games against the weak heuristic player | Elo from a pre-registered 67,500-game tournament among all networks, anchored at the strong heuristic player |
| decision agreement with a reference player | per-move regret and agreement against several references |
| Part A (swapping networks by decision type) and Part C (pointwise vs. pairwise distillation) | not run; the ranking-loss question is listed under Open Questions |

## Appendix B. Reproducing

See the README, section "Reproducing", and `pipeline/run_final_scale.sh`.
