# A search-based evaluation opponent

Written 2026-11-26. This page belongs to the measurement side of the project, not to the main question.

## What it is, and why

Every opponent we evaluate against so far is either a hand-written heuristic (greedy, SafeGreedy) or a value
player from our own pipeline. We wanted one more opponent that is stronger in a different way and does not come
out of the training loop. The obvious candidate is the kind of player that game AIs commonly use: a **shallow
look-ahead search with an evaluation function at the leaves**. The computer opponent of the digital edition of the
game belongs to this same class of algorithm. We wrote our own player of this class from scratch
(`pipeline/search/`). It is not a reproduction of any existing program: its tree, budgets and evaluation function
are our own design, and its hand-written evaluation was set from the rules and the scale of a game, with no code or
parameters taken from any other program. It is used **only to evaluate** our value players; nothing is trained on
its games.

## Conclusion

- **The search player is not stronger than the one-step value player.** The final setting (two-ply search, value
  network of the first-generation value player at the leaves) scored **0.525 [0.477, 0.571]** in 400 games against
  the one-step value player with the safety mask, on fresh game seeds (9000 to 9199, both sides); win rate 52.0%
  (Wilson 47.1% .. 56.9%). The lower bound is below 0.5, so the target "95% lower bound above 50%" was not reached.
  Against SafeGreedy it is no better either: 0.943 against the one-step player's 0.953, paired difference −0.010
  [−0.040, +0.020].
- **The 0.59 of the budget scan was mostly small-sample luck.** On the scan's 100 games (seeds 7000 to 7049) the
  two best settings both scored 0.590 ([0.500, 0.680] and [0.500, 0.690]); on 400 new games the final setting
  scored 0.525.
- **The linear-leaf version is as strong without using V.** Replacing V by a hand-written linear evaluation gives
  0.525 [0.477, 0.573] against the one-step value player (difference to the V-leaf search 0.000 [−0.062, +0.064])
  and 0.945 against SafeGreedy. It picks the same card as the one-step value player in only 27% of positions
  (the V-leaf search: 62.5%), but it blows itself up at DEFCON twice as often (10.5% of games against 5.3%).
- **Use.** The V-leaf search is *not* a useful extra opponent: it is not stronger than the value player and
  shares its V and 62.5% of its choices. The **linear-leaf search can serve as an evaluation reference from an
  independent source**: as strong as the value player (0.525 against it, 0.945 against SafeGreedy), with an
  evaluation that comes from no learned model and choices that mostly differ from V's. It is **not a stronger
  opponent**, and it is not fully independent of SafeGreedy (the root candidates and the completion of each action
  round use SafeGreedy).
- In the 7-player cross-play table of round 2 ([round-2 results](../round2/), section 6) both search players sit
  in the top group, within 28 Elo of the best value players.

## The player

One search is run at each of the player's own action-round card plays (other decisions are left to the normal
value player, or for the linear leaf to the search's own first ply).

| Level | What happens | Budget (final setting) |
|---|---|---|
| Root | legal options, ranked by SafeGreedy's static score, top `n_me` kept; with the safety mask, as the value player | 6 own options |
| Hidden information | exactly as the value player: each sample re-deals everything the mover cannot see and reseeds the dice; samples shared by all options | 4 samples |
| Own move | apply the option and finish the action round (own sub-decisions by SafeGreedy, the opponent's by the value player's adversary model); a loss inside the round marks the option lethal | — |
| Opponent reply | if the next decision is the opponent's card play: its (sampled) hand ranked by SafeGreedy's static score from its side, obvious self-losing plays removed, top `m_opp` played out to the end of its action round | 4 replies |
| Opponent node | value = α · min + (1 − α) · mean over the replies | α = 0.5 |
| Leaf | exact result if the game ended, else the evaluation read from the searching player's own side | V of the first-generation value player, or the linear evaluation |

The hand-written linear evaluation (`pipeline/search/linear_eval.py`) is P(win) = sigmoid(z / s(turn)), with z in
victory-point equivalents from the player's legal view: the VP track, a preview of each region's scoring weighted
by how likely its scoring card is to come, battleground and controlled-country counts, a military-operations
penalty, space race, the China Card, hand operations, opponent events held, and a large penalty for holding more
scoring cards than rounds left. The scale s(turn) shrinks from 8.8 in turn 1 to 2.5 in turn 10. All weights were
set by hand from the rules and the typical VP scale of a game; nothing was fitted to game results. The only check
(not used for tuning): on 935 positions from 60 games it has AUC 0.812 and Brier 0.179, against 0.813 and 0.178
for V.

## Correctness

| Test | Size | Result |
|---|---|---|
| `pipeline/search/tests/test_search.py` | legality and determinism (V leaf and linear leaf, 10 positions each over 5 decision types); two games with the same seed identical; non-search decisions bit-identical to the value player; the linear leaf's range, monotonicity and antisymmetry | 6 of 6 pass |
| `pipeline/search/tests/test_search_leak.py` (reduced leak test, the same positions and re-randomisation as `pipeline/tests/test_no_leak.py`) | 122 positions × 2 re-randomisations, both leaves, search at card play, card use and headline | **0 fairness failures**; the cheating control (`oracle_peek`) was detected on 105 of 122 positions (`leak_test_search.json`) |
| All games | every game of the scan and the final runs | 0 exceptions, 0 aborted |

The engine was switched to the fast engine during these runs (2026-11-25, 23:15). Audit: 30 games played before
the switch were replayed on the fast engine and 64 games played after it were replayed on the old engine; all 94
were identical step for step, including the search values of 12,643 decisions ([engine page](../../../results/engine/)).

## Budget scan (against the one-step value player with the mask, seeds 7000 to 7049, both sides)

The same 50 seeds for every setting, so the settings are paired by seed.

| Setting | Games | Score [seed-cluster bootstrap 95%] | Win rate, Wilson 95% |
|---|---|---|---|
| Two-ply, opponent node = min | 100 | 0.590 [0.500, 0.680] | 49.2% .. 68.1% |
| Two-ply, opponent node = ½ min + ½ mean (**final setting**) | 100 | 0.590 [0.500, 0.690] | 49.2% .. 68.1% |
| Two-ply, linear leaf | 100 | 0.565 [0.470, 0.655] | 46.2% .. 65.3% |
| Three-ply (own second move, top 3) | 100 | 0.470 [0.375, 0.560] | 36.6% .. 55.7% |
| Two-ply, opponent replies chosen by the opponent's own value policy | 100 | 0.435 [0.335, 0.535] | 32.8% .. 51.8% |
| Two-ply, also searching how to use a card | 17 | 0.294 [0.056, 0.500] | 13.3% .. 53.1% |

Paired differences: opponent-policy replies − min = **−0.155** [−0.290, −0.015] (sign test p = 0.044);
three-ply − two-ply = −0.120 [−0.245, +0.005]; min − ½ min + ½ mean = 0.000 [−0.120, +0.120]; min − linear leaf =
+0.025 [−0.115, +0.165].

## Final runs: 400 games

| Match | Seeds | Games | Score [seed-cluster 95%] | Win rate, Wilson 95% |
|---|---|---|---|---|
| **Search (V leaf) vs one-step value player** | 9000 to 9199 | 400 | **0.525** [0.477, 0.571] | 52.0% [47.1, 56.9] |
| Search (linear leaf) vs one-step value player | 9000 to 9199 | 400 | 0.525 [0.477, 0.573] | 52.5% [47.6, 57.3] |
| Search (V leaf) vs SafeGreedy | 7000 to 7199 | 400 | 0.943 [0.917, 0.965] | 94.2% [91.5, 96.1] |
| Search (linear leaf) vs SafeGreedy | 7000 to 7099 | 200 | 0.945 [0.915, 0.975] | 94.5% [90.4, 96.9] |
| Reference: one-step value player vs SafeGreedy (round 1, condition b, seed 0) | 7000 to 7199 | 400 | 0.953 [0.931, 0.971] | 95.0% [92.4, 96.7] |

| Paired comparison | Games / seeds | Difference [95%] | Sign test p |
|---|---|---|---|
| V leaf − linear leaf, vs the value player | 400 / 200 | 0.000 [−0.062, +0.064] | 1.00 |
| V-leaf search − value player, vs SafeGreedy | 400 / 200 | −0.010 [−0.040, +0.020] | 0.74 |
| Linear-leaf search − value player, vs SafeGreedy | 200 / 100 | −0.005 [−0.040, +0.030] | 1.00 |

Own immediate losses (all DEFCON): V-leaf search 21 of 400 games against the value player (none on its own move),
linear-leaf search 42 of 400 (12 on its own move, although it also uses the safety mask; not investigated).

## Why the search gains so little

Four explanations were checked against the scan:

| Explanation | Test | Result | Verdict |
|---|---|---|---|
| Defending against the worst reply is too cautious | ½ min + ½ mean; a reply model that matches the real opponent's choice 79% of the time (min: 47%) | no gain (0.000); the better reply model is significantly worse (−0.155) | not supported |
| The opponent node is biased by taking the minimum of noisy estimates | measured: the min is 0.020 below the real reply's value, about half of it from noise | the bias exists, but removing it does not help | bias confirmed, not the cause |
| Deeper search moves leaves away from V's training distribution | three-ply, searching card use | deeper is worse (−0.12, −0.28), but error accumulation in the tree's approximations predicts the same | partly supported, mechanism open |
| The scan's advantage was a small sample | 400 games on new seeds | 0.590 → 0.525 | supported |

The linear leaf ties with the V leaf, so the bottleneck is not V alone: two plies with SafeGreedy completing the
action rounds and ranking the opponent's candidates add only a little over one-step look-ahead at this budget.
That last sentence is an inference.

## Cost (fast engine, loaded server, inferred)

One game of the V-leaf search against the value player takes about 3.4 CPU minutes (400 games: about 22 CPU
hours); the linear leaf about 2.7; three-ply about 10. The search player thinks about 5 times as long per game as
the one-step value player. On the old engine the same 400 games would take about 140 CPU hours.

## Files

| File | What |
|---|---|
| `report.json`, `report.txt` | Every number of the scan and the final runs: per group, paired differences, endings, cost by engine (written by `pipeline/search/final_report.py`) |
| `leak_test_search.json` | The reduced leak test |
| `pipeline/search/` | `search_agent.py` (the player), `linear_eval.py`, `run_search.py` (runner), `analyze_search.py`, `paired.py`, `final_report.py`, `audit_compare.py`, `tests/` |

The exact configurations used for the final runs and the cross-play table must be passed explicitly to
`run_search.py` as seat specs:

```
V leaf:      {"kind": "search", "leaf": "r1_N_s0", "n_me": 6, "m_opp": 4, "k": 4, "depth": 2,
              "search_types": ["play_card"], "opp_alpha": 0.5}
linear leaf: {"kind": "search", "leaf": "linear", "n_me": 6, "m_opp": 4, "k": 4, "depth": 2,
              "search_types": ["play_card"], "sub": "own"}
```

The names registered in `AGENTS` do not reproduce these games: `search:r1_N_s0` uses α = 1 (the plain-min
setting), and the registered players use an empty salt for their samples.
