# Same AUC, Different Player (APPML 2026 course project)

Can we tell which of many trained value networks plays a board game best without making them play? This
repository holds the whole answer: the question, the measurements, the code that produced them and what is still
open. Every number below is taken from a table in [`results/final/`](results/final/), and the scripts that produce
those tables are in [`pipeline/`](pipeline/).

## Background

*Twilight Struggle* is a two-player card game about the Cold War. Each player holds a hidden hand of cards, dice
decide many actions, and a game lasts ten turns. In each turn the two sides alternate playing cards; one player's
play of one card, with everything it triggers, is an *action round*. We play it on our own open-source engine,
which splits every move into small *decisions* (which card, how to use it, which country), each a choice among a
short menu of legal options; we call those options *candidates*.

A *value network* is a neural network that takes a game position, encoded as 3,081 numbers as seen by one side,
and outputs the probability that this side eventually wins. It is trained like any binary classifier: record
positions from many games and label each with the game's final result for that side.

A value network becomes a player by looking one move ahead: at each decision it tries every candidate, scores the
position that results with the network, and plays the candidate with the highest score. So what finally matters
about a value network is whether it wins games when it plays this way.

## Question

We train many value networks and want to keep the one that plays best. Finding out by playing is expensive:
telling two networks apart takes thousands of games, and 2,000 games between two networks cost about 31 CPU
core-hours. Cheap metrics, computed without playing, cost a minute or less per network.

**Can cheap metrics, computed without playing, pick out the network that plays best?**

The title names the effect in its simplest form: networks with practically the same AUC (a standard measure of
a classifier's accuracy, defined below) that play at clearly different strength (evidence ii).

## What we compare

We compare 50 value networks that differ in their *training recipe*: which games the training data come from, and
how large the network is.

**Where the data come from.** Training games were played by three kinds of players:

| Player | What it is |
|---|---|
| weak heuristic player | a hand-written rule-based player; it often loses the game outright through its own blunders |
| strong heuristic player | the same rules, but it never makes a move that, from what it can see, loses on the spot |
| value-network self-play | a value network trained on the strong heuristic player's games, playing itself with the look-ahead, either with the full look-ahead used everywhere below or with a lighter, cheaper one |

The games of one kind of player form a *pool*. The heuristic pools hold 100,000 games each, mixed with noisier
variants of the same player; the self-play pools hold about 20,000 games each. Eight data recipes draw on these pools (positions = number of training positions):

| Data recipe | Training data | Positions |
|---|---|---|
| Weak 579k | weak heuristic games, cut to the size of the self-play pools | 0.58 M |
| Strong 579k | strong heuristic games, same size | 0.58 M |
| Self-play full 579k | self-play with the full look-ahead | 0.58 M |
| Self-play light 579k | self-play with the light look-ahead | 0.58 M |
| Weak full | the whole weak heuristic pool | 1.65 M |
| Strong full | the whole strong heuristic pool | 2.91 M |
| Strong full + strong 579k | the whole strong pool plus 0.58 M more strong heuristic positions | 3.49 M |
| Strong full + self-play 579k | the whole strong pool plus the 0.58 M self-play positions | 3.49 M |

**How large the network is.** The standard network is a fully connected network (MLP) with two hidden layers of
512 units, written 512×2. Each data recipe is trained at this size with 5 *training seeds* (different random
initial weights and data order, everything else equal), which gives 40 networks. On the data of "Strong full" we
also trained three smaller MLPs and one larger network, with the same training settings: 128×2 (5 seeds), 64×2
(1 seed), 32×2 (1 seed), and a residual network (an MLP whose layers add their output to their input) with four
hidden layers of 1,024 units (3 seeds), 10 networks in all.

## How true strength is measured

**The player.** Every game below is played by the same procedure on both sides, with only the value network
changing. At each decision it:

1. ranks the legal candidates by the strong heuristic player's quick score and keeps the best 10;
2. for each candidate, copies the game, re-deals everything the mover cannot see (the opponent's hand, the deck
   order) and reseeds the dice, so the player never sees hidden information; plays the candidate, lets the strong
   heuristic player complete the rest of the same move and the opponent's replies until the current action round
   has fully resolved, and reads the value network there (the exact result if the game ended);
3. when dice or hidden cards played a part, repeats step 2 with 4 different samples and averages, using the same
   samples for every candidate;
4. drops candidates that this look-ahead shows to lose the game on the spot, and candidates that would leave the
   side with fewer safe cards than it still has to play this turn;
5. plays the remaining candidate with the highest value.

**The tournament.** Each data recipe played every other data recipe, each of its five networks against each of the
other's five; the networks of other sizes played five of the data recipes; and every network played the strong
heuristic player, which serves as the fixed zero point. In all, 67,500 games, with 0 errors and 0 aborted games.
A *game seed* fixes the deal and the dice of one game; every game seed was played twice with the sides swapped,
and the same game seeds recur across all pairs.

**Elo.** We summarise the results with *Elo* ratings, fitted to the games by a Bradley–Terry model (the standard
model in which the expected score of A against B depends only on the difference of their ratings). Only
differences mean something: a difference of 0 is an even match, a network 100 Elo above another scores about 64%
against it (a win counts 1, a draw 0.5), and 200 Elo above about 76%. The strong heuristic player is fixed at 0.
All value networks beat it easily (it scores between 1.7% and 14% against the eight data recipes), so we interpret
only differences between networks.

**Intervals.** Brackets give 95% confidence intervals. They come from a two-level bootstrap that, at the same time,
replays the analysis with a different sample of games and a different sample of training seeds, so an interval
covers both the luck of the games and the luck of training. We call two recipes different only when the interval
of their difference excludes 0.

**Pre-registration.** The game design, the statistics and every decision rule were written down, and the
record's SHA-256 fingerprint logged, before the first game was played. The record is kept on the lab server and is
available on request; its fingerprint and an English translation are in
[`results/final/prereg/`](results/final/prereg/).

| Data recipe | Elo [95%] | Elo of the 5 seeds | sd over seeds (Elo) |
|---|---|---|---|
| Strong full + strong 579k | 658 [623, 695] | 631, 651, 684, 666, 682 | 22 |
| Strong full | 632 [602, 666] | 615, 635, 659, 641, 632 | 16 |
| Strong full + self-play 579k | 614 [580, 650] | 629, 594, 628, 645, 594 | 23 |
| Strong 579k | 580 [540, 623] | 536, 596, 565, 593, 629 | 35 |
| Self-play light 579k | 508 [470, 549] | 554, 509, 527, 489, 475 | 31 |
| Self-play full 579k | 503 [468, 543] | 539, 524, 487, 498, 482 | 24 |
| Weak full | 444 [405, 491] | 502, 452, 407, 427, 443 | 36 |
| Weak 579k | 352 [301, 406] | 399, 326, 296, 327, 413 | 51 |

Details, all pairwise differences and the score matrix: [`results/final/strength_scale.md`](results/final/strength_scale.md).

## Two kinds of cheap metrics

**Kind 1: are the predictions accurate?** A *held-out set* is a collection of positions from games that were not
used for training and whose results are known. On it we measure how well the network's win probabilities match
the results. *Log-loss* is the average of −log(probability the network gave to the result that happened); lower
means more accurate. *AUC* is the probability that a randomly chosen won position gets a higher prediction than a
randomly chosen lost one; higher is better. We also computed the Brier score (the mean squared error of the
probability) and the calibration error (the gap between predicted and observed win rates), which behave the same
way. Using this kind of metric forces a choice: whose games the held-out set comes from. We have
four held-out sets, one per training pool (weak heuristic, strong heuristic, and the two self-play pools; about
640,000 positions in all).

**Kind 2: are the chosen moves right?** We took 20,000 decisions from recorded games between strong value networks.
At each, every candidate is evaluated with the player's own procedure. A *reference* says how good each candidate
is: the average reading of 15 networks from the three strongest data recipes (leaving out the network being
tested). *Per-move regret* is the reference's value of its own best candidate minus the reference's value of the
candidate the tested network chooses, averaged over the decisions. It is measured in win probability and lower is
better: it ranges from about 0.004 per decision for the strongest recipes to about 0.012 for the weakest.

**Cost.** Per network, a held-out metric takes about one GPU-second and per-move regret about one CPU core-minute
(after a one-time rebuild of the decisions of about 10 core-hours). A 2,000-game comparison takes about 31
core-hours, about 2,000 times more ([`results/final/cost.md`](results/final/cost.md)).

## How we judge a metric

A metric is useful if it ranks networks in the same order as their Elo. We measure this with the *Spearman rank
correlation*: +1 when the two orders agree completely, 0 when they are unrelated, −1 when one is the other
reversed. Every metric is signed so that +1 means it points the right way (for log-loss and regret, lower values
must go with higher Elo).

We look at two levels, because they are two different choices a practitioner makes:

- **between recipes**: the 8 recipe means, i.e. "which way of producing training data is best";
- **within recipes**: the 40 networks after subtracting each recipe's mean from both the metric and Elo, i.e.
  "which of five training runs of the same recipe is best".

Elo is itself measured with noise, which caps the correlation that even a perfect metric could reach: 1.00 between
recipes and 0.96 within recipes. We call a metric *usable* at a level when the lower end of its 95% interval is
above 0.

## Answer

No. For the 50 networks and the player studied here, cheap metrics cannot reliably pick out the strongest network.
Each kind works only within a limited range, fails outside it, and both underestimate how large the differences in
strength are.

## Evidence

**(i) The verdict of a kind-1 metric depends on whose games the held-out set comes from.** Between recipes, the
same metric ranks the recipes almost perfectly or almost perfectly backwards depending on the held-out set
([Figure 1](results/final/figures/fig1_between_recipes.png)):

| Held-out log-loss, between recipes | Spearman [95%] |
|---|---|
| on the strong heuristic player's games | +0.98 [+0.90, +1.00] |
| on the weak heuristic player's games | −0.95 [−0.98, −0.88] |
| on all four held-out sets with equal weight | +0.33 [−0.07, +0.83] |

The networks trained on the weak heuristic player's games predict its games best and play worst.

**(ii) Kind-1 metrics cannot tell apart the five networks of one recipe.** The five seeds of a recipe differ in
strength by a standard deviation of 16 to 51 Elo. Within recipes, held-out log-loss on the strong heuristic games
has a Spearman correlation of +0.11 [−0.32, +0.41] and AUC +0.20 [−0.23, +0.53]; every held-out metric's
interval contains 0, and log-loss orders the 80 same-recipe pairs of networks correctly 53% of the time, about the
50% of a coin flip. For example, the five "Strong full" networks have AUC between 0.9040 and 0.9045 and Elo between
615 and 659 ([Figure 2](results/final/figures/fig2_within_recipes.png)).

**(iii) Per-move regret works at both levels.** Between recipes it reaches +0.95 [+0.93, +1.00], about as high as
the best choice of held-out set, without having to make that choice. Within recipes it is the only kind with a
signal, +0.57 [+0.12, +0.82], and orders 64% of the same-recipe pairs correctly. It passed the pre-registered test
against the held-out metrics computed on all four sets with equal weight: on the 30 networks outside the two
weak-heuristic recipes (the pre-registered subset, so that those two recipes do not dominate), its correlation
exceeds that of log-loss by +0.96 [+0.47, +1.28] and that of AUC by +0.26 [+0.06, +0.41]. Compared after
the fact with the best held-out metric (log-loss on the strong heuristic games), its advantage within recipes is
+0.46 [+0.02, +0.78] and between recipes −0.02 [−0.05, +0.07]. Full table:
[`results/final/metric_validity.md`](results/final/metric_validity.md).

**(iv) When the network size changes, per-move regret gets the direction wrong.** We converted each metric into an
Elo prediction with a straight line fitted on the standard-size networks only, predicted the networks of the other
four sizes, and wrote the predictions down, with a timestamp and a hash, before any of their games was analysed.
Values are Elo differences to the standard-size networks trained on the same data:

| Network | Seeds | Predicted by held-out log-loss | Predicted by per-move regret | Measured [95%] |
|---|---|---|---|---|
| 128×2 | 5 | +12 | −1 | +24 [+2, +46] |
| 64×2 | 1 | +12 | −4 | +42 [+18, +66] |
| 32×2 | 1 | +8 | −19 | +46 [+23, +69] |
| residual 1024×4 (larger) | 3 | −21 | −15 | +25 [−1, +52] |

The three smaller networks are clearly stronger than the standard size. Per-move regret predicted all three to be
weaker. Held-out log-loss got their direction right but predicted about a third of the gap (+11 against +37 on
average over the three). For the larger network both metrics predicted it to be weaker; it is not (its interval
reaches from −1 to +52). Both metrics underestimated all four networks
([Figure 3](results/final/figures/fig3_network_size.png); [`results/final/capacity.md`](results/final/capacity.md)).
The 64×2 and 32×2 results rest on one trained network each, so their intervals contain only the luck of the games.

## Why

This section is our reading of the evidence; the two questions it leaves are in Open Questions.

A kind-1 metric measures how accurate the win probability is on average, over many positions from many games.
Most of that accuracy is about telling apart positions that differ a lot, such as who is ahead. The player uses
something else: the ordering of a few candidates inside one position, whose resulting positions are nearly the
same. The differences that decide a move are small (the strongest networks lose about 0.004 win probability per
decision against the reference). A network can be accurate on average and still order these near-ties badly, and
which positions the held-out set contains decides which errors are counted at all. That fits (i) and (ii).

A kind-2 metric measures the ordering directly, which is why it is closer to playing. But it measures agreement
with the reference, not with the truth: a network that orders candidates the way the reference does scores well.
Our reference consists of standard-size networks only, so a network of another size that orders candidates
differently, and in games better, is scored as worse, which fits (iv). Consistent with this, when we read the
same decisions after the fact against a reference made of all other recipes' networks, including the 128×2
networks, per-move regret predicts all four other-size networks to be stronger (+15, +42, +38, +18).

## Where to go

Where no cheap metric is valid, the only way to compare networks is to play them, so the speed of evaluation
becomes the bottleneck. Fields that lack a good cheap metric are in the same position, and there making evaluation
itself faster becomes a research direction of its own.

**(a) Make playing cheaper.** We made the engine's copying of a game state, which the player does about 22 times
per decision, much faster; games are identical step for step before and after. On 15 recorded games, a game took
289 CPU-seconds before and 27 after (10.9 times faster). The 67,500-game tournament then ran in 8 hours (478 minutes, measured) on one machine with 110 processes; before the
change it would have taken about 3.6 days (extrapolated from the speed-up, not measured).

**(b) Use each cheap metric only within its range.** Kind 1 can compare the average strength of recipes, provided
the held-out set comes from the right games (here, the strong heuristic player's); it cannot compare networks of
the same recipe. Kind 2 can compare networks of the same size, both between and within recipes; it cannot compare
networks of different sizes. Everything outside these ranges has to be played.

**(c) Train on what kind 2 measures.** Per-move regret is a ranking of candidates inside one decision. A training
loss that rewards ordering the candidates of a decision correctly (a ranking loss) instead of predicting each
position's result might produce networks that play better.

## Open Questions

Being worked on now:

- **Move-level accuracy against real outcomes.** Instead of comparing with a reference, measure whether a network
  correctly predicts how much a move changes the win probability, using the actual results of games played from
  that point. Does this accuracy track playing strength, at both levels and across network sizes?
- **Why networks of different size, trained on the same data, play so differently that per-move regret fails
  to carry over.** Candidate explanations: some sizes are under-trained or overfit; the reference favours
  networks like its own members; the sizes learn different functions; smaller networks give smoother
  readings that order near-ties better.

Possible next steps:

- **Does a ranking loss make a stronger player?** (Where to go, c.)
- **How should a held-out set be chosen so that it is known in advance to be trustworthy?** Here only hindsight
  showed that the strong heuristic player's games were the right choice.
- **How noisy is the evaluation itself?** At many decisions the differences between candidates are close to the
  sampling error of the look-ahead. How large that noise is, and how much is gained by reducing it (for example
  with more samples or several networks averaged), has not yet been measured for the player used here.
- **Does per-move regret depend on whose games supply the decisions?** All 20,000 decisions come from games
  between strong networks; evidence (i) shows that the source of the positions decides the verdict of kind-1
  metrics, and the same may hold here.
- **Do these ranges hold for other players and other games?** We studied one game, one way of playing with a value
  network (one move of look-ahead) and 50 networks. A deeper search, or a policy network (one that outputs move
  probabilities directly), uses the value network differently and may change which metric is valid.
- **Make playing cheaper still.** After the speed-up the engine still takes most of the CPU time, so a compiled
  engine would pay off; it would have to reproduce every stored game exactly.
- **Toward a stronger player** (briefly): write expert human knowledge into the heuristic player; use a language
  model as a teacher and distil it (train a network to imitate it); self-play with temporal-difference learning
  (updating the network towards its own later predictions); iterate policy, value and search;
  infer the opponent's hand.

## Repository layout

| Path | What |
|---|---|
| `results/final/` | Every number of this README: strength scale, metric validity, network sizes, cost, figures, pre-registration ([index](results/final/README.md)) |
| `results/engine/` | The engine speed-up and its equivalence checks |
| `docs/report/` | Report draft and slide outline (same story, more method detail) |
| `docs/proposal/` | The course proposal (October; earlier engine, earlier framing) |
| `pipeline/` | All code: data generation, training, the player, the tournament runner, the analysis |
| `checkpoints/` | Five trained networks (7.4 to 7.7 MB each, see below) |
| `third_party/ts-env` | The game engine, pinned at commit `544e59a` |
| `third_party/ts-eval` | An earlier project (value networks on an earlier engine); reference only |
| `history/` | Earlier rounds of the project under an earlier question; not cited here ([index](history/README.md)) |
| `runs/` | Your local outputs (git-ignored) |

Shipped networks: `checkpoints/r1_N_s0` (recipe "Strong full", seed 0), `r1_S_s0` ("Weak full", seed 0),
`r2_Nplus_s0` ("Strong full + strong 579k", seed 0), `r2_V2mixf_s0` ("Strong full + self-play 579k", seed 0) and
`r2_V2mix_s0` (the whole strong pool plus light self-play positions; one of the networks of independent reference
B, not on the scale). The other networks, the training pools and the 67,500 game records are too large for the
repository and stay on the lab server; the code regenerates them.

## Reproducing

Tested on Linux with Python 3.12, numpy, torch, scipy and matplotlib (a CPU build of torch is enough for everything
except training). The engine itself needs only numpy.

```bash
git clone git@github.com:bingyang1132/APPML-project-2026.git && cd APPML-project-2026
git submodule update --init third_party/ts-env      # the engine; must be at 544e59a
pip install numpy torch scipy matplotlib pytest
export TS_ENV_DIR=$PWD/third_party/ts-env
```

**From the repository alone (minutes).** Redraw the figures from the shipped tables, run the heuristic player's
unit tests (26 pass), and load the shipped networks:

```bash
python pipeline/analysis/final_scale/make_figures.py
PYTHONPATH=third_party/ts-env python -m pytest pipeline/safe_greedy/tests -q
python pipeline/common.py
```

**The full pipeline (lab scale).** These steps regenerate the training pools, all 50 networks and the game
records, none of which is in the repository. Set `APPML_DATA` (data root, default `runs/data`) and
`APPML_CKPT` (all checkpoints, default `checkpoints`) to absolute paths.

```bash
# 1. data and training: the 8 data recipes x 5 seeds, then the 10 networks of other sizes
bash pipeline/run_full.sh posS; bash pipeline/run_full.sh posN; bash pipeline/run_round1_train.sh main   # heuristic pools, "Weak/Strong full"
# self-play pools and the further strong heuristic games: the generation commands are in the header of
# pipeline/run_round2_train.sh; then the self-play and mixed recipes:
for s in snapshot gen nplus; do bash pipeline/run_round2_train.sh $s; done
for s in cut train; do bash pipeline/run_round2_v1f.sh $s; done
bash pipeline/run_common_scale.sh train                                          # "Weak 579k", "Self-play full 579k"
bash pipeline/run_cap.sh cache; bash pipeline/run_cap.sh train pipeline/train/cap_jobs_final.txt
# 2. inputs of the metric analysis: decision points, held-out predictions
for s in decisions heldout_preds heldout replay_extra metrics elo_boot validity settled; do
  bash pipeline/run_metric_validity.sh $s; done
# 3. the strength scale and the metric analysis, in this order (the pre-registered order)
for s in plans check resolution; do bash pipeline/run_final_scale.sh $s; done
bash pipeline/run_final_scale.sh launch 110; bash pipeline/run_final_scale.sh replay 16
# both run in the background (about 8 hours on 110 cores); wait for them to finish
for s in verify_replay metrics appendix1 scale_only validity appendix2 analyze behavior tables; do
  bash pipeline/run_final_scale.sh $s; done
```

The last step, `tables`, writes `results/final/` and its figures. Checks of this copy of the code (on the lab's
data): replaying stored tournament games with the repository's player, networks and engine gives the same games
action for action, and rerunning the analysis steps reproduces the stored tables exactly. Two limits:
`analyze_final.py` and `validity_final.py` also read the records of earlier strength scales that the
pre-registration compares with, so they do not run on the final games alone; and drawing the 20,000 decision points
needs the recorded games they come from.

## Hardware

One lab server: 128 CPU cores (games, data generation, decision rebuild) and 4 NVIDIA A100 GPUs (training, about
a minute per standard-size network).

## Reused code

`third_party/ts-env` (the engine) and `third_party/ts-eval` (earlier value networks and players) are public, MIT
licensed, and were written by Bingyang before this course. Pipeline files ported from ts-eval name their origin in
their docstrings.
