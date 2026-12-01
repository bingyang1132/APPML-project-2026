# Pre-registration of the strength scale and of the network-size predictions

The design and the decision rules of the 67,500-game strength scale, and the predictions for the networks of
other sizes, were written down before the games they concern were played or analysed. Each record was frozen as a
snapshot file at the time and its SHA-256 fingerprint was logged. The original records are kept on the lab server
and are available on request; their fingerprints are listed below, so a copy supplied later can be checked against
them. This page is an English translation of everything the README relies on.

## Records and fingerprints

| Record | Frozen | SHA-256 of the original |
|---|---|---|
| Design, statistics and decision rules | 2026-11-27 10:32:59, before the first game started (10:33) | `9dd1319ffba6f93ce8d59a7d2e07e90dfc7d5f6350ae258cf1829b6661273eda` |
| Predictions, part 1: direction of the per-move-regret predictions for the networks of other sizes | 2026-11-27 11:12:09, after the decisions had been re-evaluated with the player; no Elo used, no game read | `0e3480b7daae5c114f96ff040d2f5b6244e6ed40838e108148b9f03f41fdca3d` |
| Predictions, part 2: both metrics' predictions converted to Elo | 2026-11-27 18:35:03, after the 54,500 games among the standard-size networks had been fitted and before any game of the other-size networks was analysed | `148ad88c710d303d1e8896173b56b77b7af38ff6d003bffe6bbb4d6591f0c87f` |

Part 2 was first frozen at 18:34:55 and frozen again at 18:35:03 after a typed time in its text was corrected; the
content is otherwise identical, and the fingerprint above is that of the second file. Together with the design,
the fingerprints of the game plan and of the player and runner code were logged before the first game; that code
is in `pipeline/agent/` of this repository.

## Design

**Question.** All strength numbers for the question "without playing, can cheap metrics tell which value network
plays best?" come from these games.

**Participants.** 50 value networks (8 data recipes × 5 training seeds, plus 10 networks of four other sizes) and
the strong heuristic player SafeGreedy as the anchor (Elo = 0). Both sides of every game use the player described
in the README ("How true strength is measured"): one move of look-ahead, the best 10 candidates, 4 samples per
candidate that involves dice or hidden cards, and the two filters.

**Games (67,500; game seeds 7000 to 7249; each seed played from both sides).**

| Part | Pairs | Seeds per network pair | Games per pair of recipes | Games |
|---|---|---|---|---|
| Seven key recipe pairs (the pre-registered differences below) | 7 | 50 | 2,500 | 17,500 |
| All other pairs of the 8 recipes | 21 | 20 | 1,000 | 21,000 |
| Each recipe against SafeGreedy | 8 | 200 (400 games per network) | 2,000 | 16,000 |
| Other-size networks against five of the recipes ("Strong full" 50 seeds, "Strong full + strong 579k" 20, "Strong full + self-play 579k", "Strong 579k" and "Weak full" 10 each) | 4 networks × 5 recipes | 10 to 50 | - | 10,000 |
| Other-size networks against SafeGreedy (128×2: 200 seeds, the others 100) | 4 | 100 to 200 | - | 3,000 |

Each network of recipe A plays each network of recipe B (5 × 5) on a block of seeds that depends on B's seed
index, so the same game seeds recur across all pairs and the analysis can resample game seeds jointly.

The seven key pairs are: Strong 579k vs Weak 579k; Self-play full 579k vs Strong 579k; Self-play full 579k vs Weak
579k; Strong full vs Weak full; Strong full + strong 579k vs Strong full + self-play 579k; Strong full + strong 579k
vs Strong full; Strong full + self-play 579k vs Strong full.

**Errors.** Zero errors and zero aborted games were expected; a game with an error would have been reported and
left out. None occurred.

## Statistics

- Bradley–Terry (Elo) fits at recipe level (main; only the games among the 8 recipes and SafeGreedy) and at network
  level.
- Every difference gets a two-level 95% bootstrap interval from 2,000 replicates: training seeds resampled inside
  each recipe and game seeds resampled across all games, at the same time.
- Verdict for a difference: lower end above 0 = positive; upper end below 0 = negative; otherwise "the interval
  contains 0". Differences reported: the seven key pairs, Self-play light 579k vs Strong 579k, and Self-play full
  579k vs Self-play light 579k.
- Expected resolution, estimated from earlier games before this run: half-widths of at most 34 to 57 Elo for the
  four main recipe differences, and about 20 to 25 Elo for the other-size networks against the standard size.
- Goodness of fit: recipe-level deviance, and (main test) Pearson X² with the two-level bootstrap variance.

## Decision rules for the metrics

**Metric validity.** The metric definitions, the correlation levels (all networks, without the two weak-heuristic
recipes, between recipes, within recipes), the bootstrap and the rules were fixed before any correlation with Elo
was computed, and were run unchanged on these games:

- a metric is *usable* at a level when the lower end of its Spearman interval is above 0;
- a move-choice metric is *clearly better* than the controls (log-loss and AUC on the four held-out sets with equal
  weight) when, on the 30 networks outside the weak-heuristic recipes, both paired bootstrap differences in
  Spearman correlation have a lower end above 0. This was tested for four pre-registered metrics: per-move regret
  against the strong-network ensemble, per-move regret against independent reference A, agreement with the strong
  ensemble, and choice stability.

**Networks of other sizes (rule B).** The representative of the held-out kind is log-loss on the strong heuristic
held-out set; the representative of the move-choice kind is per-move regret against the strong-network ensemble,
computed with the player's own procedure. A metric's predicted direction for a network is the sign of its
difference to the five standard-size networks trained on the same data ("Strong full"); the predicted size comes
from a least-squares line of Elo on the metric over the 30 standard-size networks outside the weak-heuristic
recipes. Right = the measured two-level interval excludes 0 on the predicted side; wrong = it excludes 0 on the
other side; otherwise undecided. Both predictions had to be frozen before the analysis read any game of these
networks.

## The frozen predictions

Part 1 (11:12): per-move regret against the strong ensemble, difference to "Strong full" in win probability per
decision, signed so that + means stronger: 128×2 −0.00003, residual 1024×4 −0.00062, 64×2 −0.00018, 32×2 −0.00077,
i.e. all four predicted weaker. Held-out log-loss on the strong heuristic set predicted stronger, weaker, stronger,
stronger in the same order.

Part 2 (18:35): predicted Elo difference to "Strong full" [95% prediction interval]:

| Metric | 128×2 | Residual 1024×4 | 64×2 | 32×2 |
|---|---|---|---|---|
| log-loss, strong heuristic held-out set | +12 [−32, +56] | −21 [−74, +33] | +12 [−54, +78] | +8 [−57, +72] |
| AUC, strong heuristic held-out set | +10 [−40, +59] | −6 [−56, +43] | +9 [−59, +78] | +6 [−60, +71] |
| per-move regret, strong ensemble | −1 [−31, +29] | −15 [−51, +20] | −4 [−57, +48] | −19 [−72, +34] |
| agreement with the strong ensemble | −6 [−40, +28] | −25 [−65, +14] | −17 [−71, +37] | −32 [−87, +23] |

The measurements and verdicts are in `../capacity.md`.

## Deviation from the plan

The plan named only the full analysis. One interim reading was made at 16:29 on request, while the games were
still running. It read only the games among the eight recipes (game seeds up to 7149) and no game of the
other-size networks, so the order required for the predictions was kept. No number of the interim reading is used
anywhere in this repository; all numbers are from the full set of games.

## Follow-up: the played-out judge and the training-length variants (2026-11-28)

The follow-up behind evidence (v) and (vi) of the README was pre-registered in the same way. Its record was frozen
after the playouts, the export of the networks' look-ahead inputs and the games of the training-length variants
had been started, but before any of their results was read. A short addition was frozen eight minutes later; by
then only the results that use existing data (the other references and the agreement rates of
`../reference_bias.md`) had been read, no playout and no new game.

| Record | Frozen | SHA-256 of the original |
|---|---|---|
| Questions, the judge, the metrics, the decision rules, the new games | 2026-11-28 00:58 | `120420d763326500513424449ed27d3b2b5a9385676150d6499fa97cf424b2df` |
| Addition: structure of the networks' move-level errors; which side the network reference takes where two ensembles choose differently | 2026-11-28 01:06 | `29863603c901426b66777a7e9b8d8df41d1c6711934c38c286fe539786bca61c` |

**The judge.** The 19,681 decisions of per-move regret (choice pool of at least two candidates). Every candidate of
the choice pool is played out, none is pre-selected by any network. Playout r: re-deal what the mover cannot see
from the mover's point of view (the same method the player uses for its own samples, seeded by the decision and r
but not by the candidate), reseed the dice, play the candidate, then the strong heuristic player plays both sides to
the end. 32 playouts per candidate, the same seeds for every candidate of a decision. The judge value is the mover's
mean result. Value-player playouts were measured at 114 to 339 CPU-seconds each and ruled out.

**Metrics.** Two main metrics: per-move regret against the judge (judge maximum minus the judge value of the
network's choice, the choice made on look-ahead samples 0 to 3 as in play) and the move-value-difference error (the
mean squared difference between the network's and the judge's values of the candidates, each centred on its mean
over the decision). Reported but not used for the verdict: the candidate rank correlation with the judge, the share
of clearly separated candidate pairs ordered right, and the advantage of the move actually played against the
actual game result.

**Statistics.** Spearman correlation with the final-scale Elo between recipes, within recipes and over all 40
standard-size networks, with 1,000 joint bootstrap replicates (decisions resampled by game, Elo draws, networks),
exactly as for the original metrics. Network size: the metric difference of each other-size network to the five
"Strong full" networks, with an interval from resampling the decisions by game. Right = that interval excludes 0 on
the side of the measured difference; wrong = on the other side; otherwise undecided; the residual network, whose
measured interval contains 0, is reported only.

**Decision rule for the answer.** "Holds, and is reliable everywhere tested" if a main metric is usable between and
within recipes (lower ends above 0) and judges at least two of the three smaller networks right and none wrong;
"partly" if only some levels or cases hold; "does not hold" if it is not usable within recipes or judges a size
backwards. Per-move regret against the judge met the first rule.

**New games.** Each training-length variant against the five "Strong full" networks on the grid of the other-size
networks of the final scale (500 games per network): the 512×2 trained for 1 epoch (3 seeds, two of them newly
trained with the unchanged training script), the 128×2 trained for 6 epochs, and the 2048×2 trained for 1 epoch with
dropout 0.5, 2,500 games. Reading rule: if the 1-epoch 512×2 is clearly stronger than "Strong full" and cannot be
told apart from the 128×2, the size effect is a training-length effect; if it cannot be told apart from "Strong
full" and is clearly weaker than the 128×2, it is not; any other outcome is described as it is (it came out clearly
stronger than both). Added after these games had been read (and
marked so in `../training_length.md`): two more seeds of the 2048×2 and a second standard 512×2 as a control, 1,500
games.
