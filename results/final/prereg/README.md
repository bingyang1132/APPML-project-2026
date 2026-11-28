# Pre-registration of the final strength scale

The design and the decision rules of the 67,500-game strength scale, and the predictions for the networks of
other sizes, were written down before the games they concern were analysed. This folder holds the snapshots that
were taken at the time. They are in the lab's working language (Chinese) and are kept verbatim so that their
hashes can be checked; the translation of everything the README relies on is below.

## Files and hashes

| File | Written | SHA-256 recorded at the time | Check |
|---|---|---|---|
| `prereg_snapshot.md` (design, statistics, decision rules) | 2026-11-27 10:32:59, before the first game started (10:33) | `9dd1319ffba6f93ce8d59a7d2e07e90dfc7d5f6350ae258cf1829b6661273eda` | this copy differs from the original in one line (section 0.2: a local directory path replaced by `<engine checkout at 544e59a>`), so its own hash is `ecb0ad60…0782`; everything else is byte-identical |
| `appendix_part1_snapshot.md` (direction of the per-move-regret predictions for the networks of other sizes) | 11:12:09, after the decision points had been re-evaluated with the final player; no Elo used, no game read | `0e3480b7daae5c114f96ff040d2f5b6244e6ed40838e108148b9f03f41fdca3d` | unchanged: `sha256sum -c SHA256SUMS` |
| `appendix_part2_snapshot.md` (the same predictions converted to Elo, plus the log-loss predictions) | 18:35, after the 54,500 games among the standard-size networks had been fitted and before any game of the other-size networks was analysed | `148ad88c710d303d1e8896173b56b77b7af38ff6d003bffe6bbb4d6591f0c87f` (first taken at 18:34:55 and retaken at 18:35:03 after correcting a typed time in the text; content otherwise identical) | unchanged: `sha256sum -c SHA256SUMS` |

The snapshots also hashed the code and the game plan as they were before the first game. The game runner and the
player that played every game are in `pipeline/agent/` of this repository.

## What was fixed in advance (translation of the parts the README uses)

**Question.** All strength numbers for the question "without playing, can cheap metrics tell which value network
plays best?" are produced by the final version of the player.

**Participants.** 50 value networks (8 data recipes × 5 training seeds, plus 10 networks of four other sizes) and
the strong heuristic player SafeGreedy as the anchor (Elo = 0). Both sides of every game are the final player
(one-step look-ahead, top 10 candidates, 4 samples per random candidate, the safety and forced-loss filters; README,
"How the player uses a value network").

**Game design (67,500 games; game seeds 7000-7249, both sides of each seed).**

| Part | Pairs | Seeds per network pair | Games per pair of recipes | Games |
|---|---|---|---|---|
| Seven key recipe pairs (the pre-registered differences) | 7 | 50 | 2,500 | 17,500 |
| All other pairs of the 8 recipes | 21 | 20 | 1,000 | 21,000 |
| Each recipe against SafeGreedy | 8 | 200 (400 games per network) | 2,000 | 16,000 |
| Other-size networks against five of the recipes | 4 networks × 5 recipes | 10 to 50 | - | 10,000 |
| Other-size networks against SafeGreedy | 4 | 100 to 200 | - | 3,000 |

Each network of recipe A plays each network of recipe B (5 × 5) on a block of seeds that depends on B's seed, so
the same game seeds recur across all pairs and the analysis can resample game seeds jointly.

**Statistics.** Bradley-Terry (Elo) fits at recipe level (main) and network level. Every difference gets a
two-level 95% bootstrap interval, 2,000 replicates: training seeds resampled inside each recipe and game seeds
resampled across all games, at the same time. Verdict: lower end above 0 = positive, upper end below 0 = negative,
otherwise "the interval contains 0". Expected resolution before the games: at most ±34 to ±57 Elo for the four main
recipe differences, about ±20 to ±25 for the other-size networks against the standard size.

**Other-size networks (rule B).** For each of the four sizes, a metric's prediction is the sign of its difference to
the standard-size networks trained on the same data; the size of the prediction comes from a least-squares line
of Elo on the metric over the 30 standard-size networks outside the weak-heuristic recipes. Right = the measured
two-level interval excludes 0 on the predicted side; wrong = it excludes 0 on the other side; otherwise undecided.
The representative of the held-out kind is log-loss on the strong-heuristic held-out set; the representative of
the move-choice kind is per-move regret against the strong-network ensemble, recomputed with the final player.
Both predictions are written to the appendix before the analysis reads any game of these networks.

**Metric validity.** The metric definitions, the four correlation levels, the bootstrap and the decision rules
are those fixed earlier for the metric study (before any correlation with Elo was computed), run unchanged on the
final Elo: a metric is usable at a level when the lower end of its Spearman interval is above 0; a move-choice
metric is "clearly better" than the controls (log-loss and AUC on the four held-out sets with equal weight) when,
on the 30 networks outside the weak-heuristic recipes, both paired differences have a lower end above 0.

**Errors.** Zero errors and zero aborted games were expected; any game with an error would have been reported and
left out (none occurred).

## Deviation from the plan

The plan named only the full analysis. One interim reading was made at 16:29 on request, while the games were
still running: it read only the games among the eight recipes (game seeds up to 7149) and no game of the other-size
networks, so the order constraint of the appendix was kept. No number of the interim reading is used anywhere in
this repository; all numbers are from the full set of games.

The snapshot also pre-registers comparisons with two earlier versions of the player. They are recorded in the
lab's notes and are not part of this repository's story.
