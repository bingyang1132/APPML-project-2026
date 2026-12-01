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
| weak heuristic player | a hand-written player that scores moves with fixed heuristics; it often loses the game outright through its own blunders |
| strong heuristic player | the same heuristics, but it never makes a move that, from what it can see, loses on the spot |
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
512 units, written 512×2. Each of these networks is trained for 3 *epochs* (passes over the training data) and keeps the
epoch whose predictions are most accurate on games held out of training. Each data recipe is trained at this size
with 5 *training seeds* (different random initial weights and data order, everything else equal), which gives 40
networks. On the data of "Strong full" we also trained three smaller MLPs and one larger network, with the same
training settings: 128×2 (5 seeds), 64×2 (1 seed), 32×2 (1 seed), and a residual network (an MLP whose layers add
their output to their input) with four hidden layers of 1,024 units (3 seeds), 10 networks in all.

**Training-length variants.** To find out why the network size mattered (evidence vi), we later trained networks on
the same data that differ in how long they are trained: the standard 512×2 for 1 epoch (3 seeds), an MLP with two
hidden layers of 2,048 units for 1 epoch (3 seeds; with dropout 0.5, i.e. half of the units switched off at random
during training, where the standard network uses 0.3), and the 128×2 for 6 epochs (1 seed). They are not among the
50 networks and not on the Elo scale below; their strength was measured in separate games against the five "Strong
full" networks.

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
[`results/final/prereg/`](results/final/prereg/). The same holds for the follow-up with the played-out judge and
the training-length variants (evidence v and vi).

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
is. *Per-move regret* is the reference's value of its own best candidate minus the reference's value of the
candidate the tested network chooses, averaged over the decisions. It is measured in win probability and lower is
better. We use two references:

- **The network reference**: the average reading of 15 networks from the three strongest data recipes (leaving out
  the network being tested). With it, per-move regret ranges from about 0.004 per decision for the strongest
  recipes to about 0.012 for the weakest.
- **The played-out judge**: the game itself. Every candidate of every decision is played to the end of the game
  32 times: before each playout everything the mover cannot see is re-dealt and the dice are reseeded, the
  candidate is played, and the strong heuristic player then plays both sides to the end. A candidate's value is
  the mover's average result (win 1, draw 0.5, loss 0); all candidates of a decision get the same 32 deals and
  dice. The judge was added after the main results, with its analysis and decision rule written down before any of
  its values was read ([`results/final/played_out_judge.md`](results/final/played_out_judge.md)). Because the
  playouts are noisy, only differences in this regret between networks mean something, not its absolute value.

**Cost.** Per network, a held-out metric takes about one GPU-second and per-move regret about one CPU core-minute
(after a one-time rebuild of the decisions of about 10 core-hours). A 2,000-game comparison takes about 31
core-hours, about 2,000 times more ([`results/final/cost.md`](results/final/cost.md)). The played-out judge adds a
one-time cost: 4,276,512 playouts, about 253 CPU core-hours, about what 16,000 games between two value networks
cost. It uses no network, so it is built once and serves every later network, which is then scored in under a
minute.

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

A third check is whether a metric predicts the strength of networks that differ in size or training length rather
than in data; its rule is given with evidence (iv).

## Answer

**Accuracy metrics cannot; per-move regret can, provided its reference is the game played out and not other
networks.** For the networks and the player studied here:

- Held-out log-loss, AUC, Brier score and calibration error do not pick out the strongest network. Between recipes
  their verdict depends on whose games the held-out set comes from, and among the networks of one recipe they carry
  no signal.
- Per-move regret with the network reference ranks recipes and, weakly, the networks of one recipe, but it judges
  networks of other sizes backwards.
- Per-move regret with the played-out judge does what the network reference does and also gets the networks of
  other sizes and training lengths right. Building the judge costs about 253 CPU core-hours, once.

So each cheap metric has a range of validity, and what sets the range is what the metric is compared against:

| Choosing between | Accuracy metrics (held-out) | Per-move regret, network reference | Per-move regret, played-out judge |
|---|---|---|---|
| data recipes, one network size | only with the right held-out set (here the strong heuristic player's games), which only playing revealed | yes | yes |
| networks of one recipe | no | weakly | weakly |
| networks of different size or training length | direction only; it predicted about a third of the size gap | wrong for the narrower networks | yes; it overestimates the gaps |

The evidence for the last column has clear limits, listed at the end of Evidence.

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

**(iii) With the network reference, per-move regret works at both levels.** Between recipes it reaches +0.95
[+0.93, +1.00], about as high as the best choice of held-out set, without having to make that choice. Within
recipes it is the only kind with a signal, +0.57 [+0.12, +0.82], and orders 64% of the same-recipe pairs correctly.
It passed the pre-registered test against the held-out metrics computed on all four sets with equal weight: on the
30 networks outside the two weak-heuristic recipes (the pre-registered subset, so that those two recipes do not
dominate), its correlation exceeds that of log-loss by +0.96 [+0.47, +1.28] and that of AUC by +0.26
[+0.06, +0.41]. Compared after the fact with the best held-out metric (log-loss on the strong heuristic games), its
advantage within recipes is +0.46 [+0.02, +0.78] and between recipes −0.02 [−0.05, +0.07]. Full table:
[`results/final/metric_validity.md`](results/final/metric_validity.md).

**(iv) When the network size changes, per-move regret with the network reference gets the direction wrong.** We
converted each metric into an Elo prediction with a straight line fitted on the standard-size networks only,
predicted the networks of the other four sizes, and wrote the predictions down, with a timestamp and a hash, before
any of their games was analysed. Values are Elo differences to the standard-size networks trained on the same data:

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

**(v) With the played-out judge, per-move regret works at both levels and also gets the network size right.**
Between recipes its Spearman correlation is +0.98 [+0.81, +0.98] and within recipes +0.58 [+0.03, +0.74], level
with the network reference (paired difference within recipes +0.01 [−0.42, +0.23]). For the other sizes we used a
stricter form of the rule of (iv), fixed before any judge value was read: a verdict counts only when the 95%
interval of the metric's own difference to the "Strong full" networks excludes 0 (decisions resampled by game).
Predictions are converted to Elo with the same kind of straight line as in (iv); measured values are those of (iv):

| Network | Seeds | Measured [95%] | Played-out judge: predicted | verdict | Network reference: predicted | verdict |
|---|---|---|---|---|---|---|
| 128×2 | 5 | +24 [+2, +46] | +58 | right | −1 | undecided |
| 64×2 | 1 | +42 [+18, +66] | +62 | right | −4 | wrong |
| 32×2 | 1 | +46 [+23, +69] | +62 | right | −19 | wrong |
| residual 1024×4 | 3 | +25 [−1, +52] | +41 | not judged | −15 | not judged |

The judge gets all three smaller networks right, where the network reference got two wrong and could not decide the
third, but it predicts larger gaps than measured (+58 against +24 for the 128×2). The residual
network is not judged because its measured interval contains 0. Full tables, including other metrics against the
same judge: [`results/final/played_out_judge.md`](results/final/played_out_judge.md).

**(vi) The smaller networks were stronger because the standard network is over-trained, and the played-out judge
follows this too.** During its third epoch the held-out log-loss of the standard 512×2 on the strong heuristic games
rises again, so it keeps its second epoch (0.389 to 0.392). Trained for 1 epoch, the same network reaches 0.383, as
low as the 128×2 after 3 epochs. The training-length variants (What we compare) each played the five "Strong full"
networks, 500 games per network on the same grid as the networks of other sizes. Elo differences here come from
these head-to-head scores, on which the 128×2 measures +17 rather than the +24 of the full scale:

| Network (data of "Strong full") | Seeds | Held-out log-loss | Measured Elo vs "Strong full" [95%] | Played-out judge: predicted | Network reference: predicted |
|---|---|---|---|---|---|
| 512×2, 3 epochs (the standard network) | 5 | 0.389 to 0.392 | 0 by definition | | |
| 128×2, 3 epochs | 5 | 0.383 to 0.384 | +17 [+5, +30] | +58 | −1 |
| 512×2, 1 epoch | 3 | 0.383 | +57 [+39, +75] | +63 | +11 |
| 2048×2, 1 epoch | 3 | 0.383 | +68 [+52, +86] | +70 | +15 |
| 128×2, 6 epochs | 1 | 0.387 | −16 [−43, +13] | +25 | −14 |

The 1-epoch 512×2 beats the 128×2 by 40 Elo [+19, +61] (its three seeds score +50, +72 and +49 against "Strong
full"), and training the 128×2 for 6 epochs instead of 3 costs 33 Elo [−62, −4]. With training length controlled,
the 2048×2 is level with the 512×2 (+11 [−11, +35]). So "smaller is better" in (iv) was "less over-trained is
better". The played-out judge gets both 1-epoch networks right, and the loss of the 6-epoch 128×2 against the
3-epoch one (predicted −33, measured −33); against "Strong full" the 6-epoch network's measured interval contains 0,
so it is not judged. The network reference also gets the two 1-epoch networks right, so its failure in (iv) is
specific to the narrower networks. Held-out log-loss points the same way as the games for the 1-epoch networks and
for 6 against 3 epochs ([`results/final/training_length.md`](results/final/training_length.md)).

**What the evidence does not show.**

- 64×2, 32×2 and the 6-epoch 128×2 are one network each, so their intervals contain only the luck of the games,
  not that of training.
- Within recipes the played-out judge is as weak as the network reference: the lower end of its interval is +0.03,
  and with 16 playouts per candidate instead of 32 the interval already contains 0.
- The judge overestimates the gaps between sizes: +58 predicted against +24 measured for the 128×2.
- The judge measures the mover's chance of winning if the strong heuristic player finishes the game for both
  sides, so it can inherit that player's mistakes. Playouts by the value player itself (114 to 339 CPU-seconds
  each) were not tested.
- The judge's analysis was fixed before any of its values was read, but after the size results of (iv) were known.
  Two of the three 2048×2 seeds were trained after the first games of the variants had been read.
- All 20,000 decisions come from games of standard-size networks.
- Everything was measured in one game, with fully connected networks (MLPs, one of them with residual connections)
  and one way of using a value network (one move of look-ahead).
- We have not tested whether accuracy metrics become valid again when the network is trained with a different
  objective.

## Why

This section is our reading of the evidence; what it leaves open is in Open Questions.

A kind-1 metric measures how accurate the win probability is on average, over many positions from many games.
Most of that accuracy is about telling apart positions that differ a lot, such as who is ahead. The player uses
something else: the ordering of a few candidates inside one position, whose resulting positions are nearly the
same. The differences that decide a move are small (the strongest networks lose about 0.004 win probability per
decision against the network reference). A network can be accurate on average and still order these near-ties
badly, and which positions the held-out set contains decides which errors are counted at all. That fits (i) and
(ii). Accuracy fails even when it is measured move by move: how well a network predicts the played-out judge's
differences in value between the candidates of a decision does not rank recipes (Spearman −0.02 [−0.19, +0.17]).
The judge's difference between its two best candidates is typically 0.016 win probability, measured with a
standard error of 0.069, so that prediction error mostly reflects how spread out a network's readings are. What
tracks playing is whether the network picks the right candidate, which is what per-move regret counts.

A kind-2 metric measures that choice directly, which is why it is closer to playing. With the network reference,
though, it measures agreement with other networks, not with the game, and all 15 of those networks are standard
512×2 networks. On the 21% of decisions where the five 128×2 networks and the five "Strong full" networks choose
differently, the network reference prefers the 128×2 choice 38% of the time, while the played-out judge prefers it
52% [50%, 54%] of the time, about even. The two sizes learn nearly the same function: a 128×2 and a 512×2 trained
on the same data choose the same candidate at 64.5% of the decisions, two seeds of the 512×2 at 65.4%
([`results/final/reference_bias.md`](results/final/reference_bias.md)). A real difference that small is outweighed
by the reference's lean towards the choices of its own members, which fits (iv). The played-out judge has no such
lean, nor does a reference made of the three residual networks, and both get the direction right (evidence v;
`reference_bias.md`).

That real difference is the one of (vi): the standard recipe over-trains, and in 3 epochs the smaller networks
over-train less. So the size comparison of (iv) was in effect a comparison of how over-trained networks that learn
nearly the same function are, which is exactly where a reference built from one kind of network decides the verdict.

## Where to go

A cheap metric can be trusted only inside the range where it has been checked against games, and setting or
re-checking that range takes games. So the speed of playing stays the bottleneck. Fields that lack a good cheap
metric are in the same position, and there making evaluation itself faster becomes a research direction of its own.

**(a) Make playing cheaper.** We made the engine's copying of a game state, which the player does about 22 times
per decision, much faster; games are identical step for step before and after. On 15 recorded games, a game took
289 CPU-seconds before and 27 after (10.9 times faster). The 67,500-game tournament then ran in 8 hours (478 minutes, measured) on one machine with 110 processes; before the
change it would have taken about 3.6 days (extrapolated from the speed-up, not measured).

**(b) Use each cheap metric only within its range** (the table under Answer). Held-out accuracy can compare the
average strength of recipes, provided the held-out set comes from the right games. Per-move regret with the network
reference can compare networks of the same size. Per-move regret with the played-out judge also compares networks of
different size and training length; its one-time cost of about 253 core-hours equals about eight 2,000-game
comparisons, so it pays off once more than about eight networks are to be compared. Among the networks of one recipe
every metric is weak, so close calls there still have to be played.

**(c) Train on what per-move regret measures.** Per-move regret is a ranking of candidates inside one decision. A
training loss that rewards ordering the candidates of a decision correctly (a ranking loss) instead of predicting
each position's result might produce networks that play better.

## Open Questions

- **Does a different training objective make accuracy metrics valid again, and does it make a stronger player?**
  For example a ranking loss (Where to go, c), or training on the positions that follow each candidate rather than
  on positions from the data-generating player's games.
- **Does the played-out judge depend on who finishes the game?** Ours is the strong heuristic player; playouts by
  the value player itself cost 114 to 339 CPU-seconds each, too slow for every candidate of 20,000 decisions.
- **How can the within-recipe signal be made reliable?** With 32 playouts per candidate the lower end of its
  interval only just clears 0; more playouts, or decisions where the candidates differ most, might help.
- **Does per-move regret depend on whose games supply the decisions?** All 20,000 decisions come from games
  between strong standard-size networks; evidence (i) shows that the source of the positions decides the verdict of
  kind-1 metrics, and the same may hold here.
- **Do the size and training-length results hold with more seeds?** 64×2, 32×2 and the 6-epoch 128×2 are one
  network each, and training length was varied only on the data of "Strong full".
- **Why does the network reference lean against the narrower networks but not against the 1-epoch 512×2?**
- **How should a held-out set be chosen so that it is known in advance to be trustworthy?** Here only hindsight
  showed that the strong heuristic player's games were the right choice.
- **How noisy is the evaluation itself?** At many decisions the differences between candidates are close to the
  sampling error of the look-ahead. How large that noise is, and how much is gained by reducing it (for example
  with more samples or several networks averaged), has not yet been measured for the player used here.
- **Do these ranges hold for other players and other games?** We studied one game, one way of playing with a value
  network (one move of look-ahead) and fully connected networks. A deeper search, or a policy network (one that
  outputs move probabilities directly), uses the value network differently and may change which metric is valid.
- **Make playing cheaper still.** After the speed-up the engine still takes most of the CPU time, so a compiled
  engine would pay off; it would have to reproduce every stored game exactly.
- **Toward a stronger player** (briefly): write expert human knowledge into the heuristic player; use a language
  model as a teacher and distil it (train a network to imitate it); self-play with temporal-difference learning
  (updating the network towards its own later predictions); iterate policy, value and search;
  infer the opponent's hand.

## Repository layout

| Path | What |
|---|---|
| `results/final/` | Every number of this README: strength scale, metric validity, network sizes, the played-out judge, training length, reference bias, cost, figures, pre-registration ([index](results/final/README.md)) |
| `results/engine/` | The engine speed-up and its equivalence checks |
| `docs/report/` | Report draft and slide outline (same story, more method detail) |
| `docs/presentation_faq.md` | Questions and answers prepared for the final presentation |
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
repository and stay on the lab server; the code regenerates them. All 63 networks that the final tables use (the 50
networks, the five of independent reference B and the eight training-length variants and controls) are packed in
one archive (`appml_networks.zip`, 534 MB, SHA-256
`90771f126029e302e52baf328d8b105919bddf5eab9d3668835f14adc749d548`), available from Bingyang on request.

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
# 4. the follow-up: played-out judge (about 253 core-hours), training-length variants and their games, analysis
for s in truth features train score plans games metrics validity existing analyze tables; do
  bash pipeline/run_why_deeper.sh $s; done
```

The last step, `tables`, writes `results/final/` and its figures. Checks of this copy of the code (on the lab's
data): replaying stored tournament games with the repository's player, networks and engine gives the same games
action for action, and rerunning the analysis steps reproduces the stored tables exactly. Two limits:
`analyze_final.py` and `validity_final.py` also read the records of earlier strength scales that the
pre-registration compares with, so they do not run on the final games alone; and drawing the 20,000 decision points
needs the recorded games they come from. The follow-up scripts (`pipeline/analysis/why_deeper/`, driven by
`pipeline/run_why_deeper.sh`, whose header lists the data they read) were copied from the lab run with only their
paths changed and were not rerun from this copy; `run_why_deeper.sh tables` rewrites the follow-up tables of
`results/final/` from the lab's outputs.

## Hardware

One lab server: 128 CPU cores (games, data generation, decision rebuild) and 4 NVIDIA A100 GPUs (training, about
a minute per standard-size network).

## Reused code

`third_party/ts-env` (the engine) and `third_party/ts-eval` (earlier value networks and players) are public, MIT
licensed, and were written by Bingyang before this course. Pipeline files ported from ts-eval name their origin in
their docstrings.
