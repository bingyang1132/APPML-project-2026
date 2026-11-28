# Round 2: does a stronger generator make a stronger V?

Results of 2026-11-25 to 2026-11-26. Round 1 showed that the stronger of two *scripted* generators (SafeGreedy
against the original greedy) gives the stronger value player. Round 2 asks the next question of the project: when
the generator is the **value player itself**, playing against itself, does its data again give a stronger V
(the Iteration hypothesis), and why did round 1's weak pool produce a weak V (the two mechanism hypotheses)?

All numbers are from fair play on the fixed engine (README, "Engine"). Score = win 1, draw 0.5, loss 0, in %.
Every model played 400 games: game seeds 7000 to 7199, each seed once from each side.

## Conclusion

1. **Iteration: no.** Mixing the value player's own self-play positions into the training data does not give a
   stronger V in the main measure (head to head against the first-generation value player); it gives a weaker
   one. With the same number of positions, the model whose extra data came from the full-strength generator scores
   **6.6 points less** than the model whose extra data came from more SafeGreedy-family games (−11.0 .. −2.3,
   conclusive). With a cheaper, weaker setting of the same generator the gap is −3.2 (−6.8 .. +0.2, not
   conclusive). The generator's strength did not reach V; the loop **does not improve after one step**.
2. **The second generation is not stronger than the first.** A same-recipe retrain of the first generation with a
   different training seed scores 52.8 against the first-generation player. None of the second-generation models
   is significantly above that (+3.5, +0.2 and −3.2 points).
3. **Against SafeGreedy the generator data does not hurt.** Without the safety mask the full-generator model is
   3.8 points above the extra-SafeGreedy model (0.1 .. 7.4); with the mask all three are at about 96%, at the
   ceiling. The unmasked and masked players are different players, so this is not a contradiction of one
   strength scale (point 5).
4. **Mechanisms of round 1's gap.** *Label noise:* not supported. Removing every game that ended by an immediate
   loss from pool S changes the score by +1.7 points (−4.6 .. +8.2), and the resulting V blows itself up just as
   often. *Coverage:* supported. Keeping only turns 1 to 4 of pool Nm costs **11.7 points** (−15.8 .. −7.5),
   far more than round 1's cut of pool Nm to a similar size (−2.4), so V needs positions from the later turns.
5. **One strength scale holds.** A 7-player cross-play table (21 pairs × 400 games) is fitted by a Bradley–Terry
   model within sampling error (p = 0.15). Its resolution is about ±5 points per pair; the top five players lie
   within 28 Elo of each other.

No third round was run (decision of 2026-11-26): with no gain from the first iteration there is nothing to
saturate from. What remains open is **why** the generator's data makes V weaker against the generator itself
(section 9, "Inferred").

## Names

This is the only table that uses the internal codes. They appear in file names, group names (`h_` = head to
head, `a_` / `b_` = conditions a / b) and the generated tables in this directory.

| Name used here | Code | What it is |
|---|---|---|
| First-generation value player | `r1_N_s0` (+ `--rules safe`) | Round 1's V trained on pool Nm, seed 0, with the safety mask. The opponent in head to head, and the generator of both self-play pools |
| Same-generation baseline | `N_base` (`r1_N_s1` to `s4`) | The same recipe with training seeds 1 to 4 (4 models) |
| Light self-play pool | pool `V1` | 20,025 self-play games of the first-generation value player with a cheap look-ahead (`--prune 5 --k 1`) |
| Full self-play pool | pool `V1f` | 20,606 self-play games of the same player with the normal look-ahead (`--prune 10 --k 4`) |
| Extra SafeGreedy pool | pool `Nm'` (`Nmp`) | 26,000 new games of the pool-Nm seat mix, other seeds (19,927 of them used) |
| Light-generator model | `V2mix` | all of pool Nm + 579,400 training positions from the light self-play pool |
| Full-generator model | `V2mixf` | all of pool Nm + 579,456 training positions from the full self-play pool |
| Extra-SafeGreedy model | `Nplus` (`N_plus`) | all of pool Nm + 579,430 training positions from the extra SafeGreedy pool (the control) |
| Generator-only model | `V2only` | only the 579,400 light self-play positions |
| Small Nm model | `Nmatch` | 579,424 positions drawn from pool Nm (same size as the generator-only model) |
| Pool S without immediate-loss games | `Snosui` (`S_nosui`) | pool S minus every game that ended by DEFCON 1, the Cuban Missile Crisis or a held scoring card |
| Pool Nm turns 1 to 4 | `Nearly` (`N_early`) | pool Nm, positions of turns 1 to 4 only |
| Round-1 pool-S / pool-Nm models | `V_S`, `V_N` (`r1_S_*`, `r1_N_*`) | as in the README |
| Search player, V leaf | `SA2`, setting A2 | two-ply search with the first-generation V at the leaves ([search page](../search_opponent/)) |
| Search player, linear leaf | `SL`, `search:linear`, setting L | the same search with a hand-written evaluation instead of V |
| Seed-0 models in the cross-play table | `VM0`, `VP0`, `VN0`, `VS0`, `SG` | light-generator s0, extra-SafeGreedy s0, first-generation (pool Nm) s0, round-1 pool-S s0, SafeGreedy; all value players with the mask |
| Main server; CPU nodes | `eda03`; `eda01`, `eda02` | 128 threads; 20 threads each |

Every configuration has 5 training seeds (s0 to s4), except the same-generation baseline (4). The training recipe
is round 1's (MLP 512 × 2, dropout 0.3, weight decay 1e-3, 3 epochs, BCE on the game result). The three main
second-generation models have the same size of training set: 3,485,814 (light generator), 3,485,844 (extra
SafeGreedy) and 3,485,870 (full generator) positions.

Three ways of playing:

| Measure | Player under test | Opponent |
|---|---|---|
| Head to head (main) | with the safety mask | first-generation value player, with the mask |
| Condition a | no mask | SafeGreedy |
| Condition b | with the mask | SafeGreedy |

Head to head is the main measure because SafeGreedy is nearly beaten (condition b is at 93 to 98% per model). 50%
is what a copy of the first-generation player would score.

## 1. Head to head: the main measure

Mean over the trained models of a configuration; interval = two-level bootstrap (models, then game seeds within a
model). "Seed sd" = sd of the per-model scores; "game noise" = the sd expected if all models were equally strong;
Cochran p tests whether the models differ by more than game noise.

| Configuration | Mean | 95% | Seed sd | Game noise | Cochran p | Per model |
|---|---|---|---|---|---|---|
| Extra-SafeGreedy model | **56.3** | 53.9 .. 58.8 | 1.6 | 2.4 | 0.75 | 55.0, 59.0, 55.0, 56.2, 56.2 |
| Light-generator model | **53.1** | 50.5 .. 55.7 | 1.8 | 2.5 | 0.71 | 54.8, 54.6, 52.1, 53.4, 50.5 |
| Full-generator model | **49.6** | 45.9 .. 53.1 | 3.7 | 2.4 | 0.061 | 53.5, 47.2, 51.6, 51.4, 44.5 |
| Same-generation baseline (4 models) | **52.8** | 49.8 .. 55.8 | 2.2 | 2.4 | 0.45 | 53.8, 54.2, 53.9, 49.5 |
| Small Nm model | **44.3** | 41.1 .. 47.4 | 3.1 | 2.4 | 0.13 | 40.4, 44.4, 42.1, 47.4, 47.4 |
| Generator-only model | **36.9** | 32.5 .. 41.3 | 5.0 | 2.4 | 0.002 | 43.8, 35.4, 38.2, 30.0, 36.9 |

Comparisons (points). "Same machine" comparisons are also paired by game seed; the others are unpaired (section 10
explains why). A comparison counts as conclusive when both the two-level bootstrap and Welch's test exclude 0.

| Comparison | Difference | Two-level 95% | Welch 95% | Welch p | Machines | Conclusive |
|---|---|---|---|---|---|---|
| Light generator − extra SafeGreedy | −3.2 | −6.8 .. +0.2 | −5.7 .. −0.7 | 0.018 | same | no (Welch only) |
| **Full generator − extra SafeGreedy** | **−6.6** | **−11.0 .. −2.3** | **−11.1 .. −2.2** | 0.012 | same | **yes** |
| Full generator − light generator | −3.4 | −7.9 .. +0.9 | −7.9 .. +1.1 | 0.11 | same | no |
| Extra SafeGreedy − same-generation baseline | +3.5 | −0.4 .. +7.4 | +0.1 .. +6.8 | 0.046 | different | no (Welch only) |
| Light generator − same-generation baseline | +0.2 | −3.7 .. +4.1 | −3.2 .. +3.6 | 0.87 | different | no |
| Full generator − same-generation baseline | −3.2 | −7.8 .. +1.4 | −7.9 .. +1.6 | 0.15 | different | no |
| Generator-only − small Nm | **−7.5** | **−12.8 .. −2.1** | −13.7 .. −1.2 | 0.026 | same | **yes** |
| Small Nm − same-generation baseline | −8.5 | −12.9 .. −4.1 | −12.8 .. −4.3 | 0.002 | same | yes |
| Generator-only − same-generation baseline | −16.0 | −21.3 .. −10.6 | −22.1 .. −9.9 | 0.001 | same | yes |

What this says:

- **The generator's data is worse than the same amount of SafeGreedy-family data**, at full size (−6.6 for the
  full generator, conclusive; −3.2 for the light one) and at small size (generator-only − small Nm = −7.5,
  conclusive).
- **The stronger setting of the generator gives the weaker V.** The full self-play pool comes from a player that
  is about 6 points stronger against SafeGreedy than the light one (95.2% vs 89.5%, section 6), and its model is
  3.4 points weaker head to head (not conclusive, same direction). So the negative result of the light setting is
  not an artefact of its cheap look-ahead.
- **Data volume, measured against the right reference.** Against 50%, the extra-SafeGreedy model looks 6.3 points
  better than its parent. Against the same-generation baseline it is only +3.5 (Welch only): about 2.8 of the 6.3
  points come from the first-generation seed 0 being a little weaker than its sibling seeds, or from the
  asymmetry of playing against oneself. Cutting the training set from 2.9 M to 0.58 M positions costs about 8.5
  points (small Nm − baseline).
- The generator-only models also differ from each other more than game noise allows (Cochran p = 0.002; about
  4.4 points of spread from the training seed), like round 1's pool-S models.

How the head-to-head games end (% of all games, mean over the models):

| Configuration | Win | Own immediate loss (DEFCON) | Other loss | Draw | Opponent's immediate loss | Mean final turn |
|---|---|---|---|---|---|---|
| Extra-SafeGreedy model | 55.8 | 4.8 (4.8) | 38.3 | 1.1 | 4.8 | 8.10 |
| Light-generator model | 52.5 | 3.4 (3.3) | 43.0 | 1.2 | 5.6 | 8.25 |
| Full-generator model | 49.3 | 3.0 (2.9) | 47.0 | 0.7 | 6.3 | 8.10 |
| Same-generation baseline | 52.3 | 4.5 (4.5) | 42.1 | 1.1 | 5.1 | 8.05 |
| Small Nm model | 44.0 | 6.2 (6.2) | 49.2 | 0.7 | 5.2 | 7.85 |
| Generator-only model | 36.4 | 2.5 (2.5) | 60.2 | 0.9 | 5.7 | 7.94 |

The generator-data models lose *fewer* games by their own immediate loss (3.0 to 3.4% against 4.8%). Their whole
deficit is in "other loss": they are beaten in ordinary play.

## 2. Against SafeGreedy (conditions a and b)

| Configuration | a: mean | a: 95% | a: seed sd / noise | b: mean | b: 95% | b: seed sd / noise |
|---|---|---|---|---|---|---|
| Round-1 pool-S model (round 1) | 53.2 | 49.2 .. 57.6 | 4.7 / 2.5 | 85.2 | 82.3 .. 88.3 | 3.3 / 1.7 |
| Round-1 pool-Nm model (round 1) | 68.8 | 66.2 .. 71.7 | 2.4 / 2.3 | 94.9 | 93.5 .. 96.2 | 1.2 / 1.1 |
| Pool S without immediate-loss games | 55.0 | 50.6 .. 59.9 | 5.3 / 2.4 | 87.0 | 85.0 .. 89.0 | 1.8 / 1.6 |
| Pool Nm turns 1 to 4 | 57.1 | 54.0 .. 60.1 | 2.9 / 2.5 | 83.2 | 80.3 .. 86.1 | 3.0 / 1.9 |
| Light-generator model | 73.9 | 70.7 .. 76.8 | 3.0 / 2.2 | 96.0 | 94.8 .. 97.0 | 0.9 / 1.0 |
| Extra-SafeGreedy model | 72.7 | 70.1 .. 75.3 | 2.3 / 2.2 | 96.2 | 95.0 .. 97.4 | 1.2 / 0.9 |
| Full-generator model | 76.5 | 74.1 .. 79.0 | 2.1 / 2.1 | 95.6 | 94.7 .. 96.5 | 0.5 / 1.0 |

| Comparison | Condition a | Condition b |
|---|---|---|
| Full generator − extra SafeGreedy | **+3.8** (0.1 .. 7.4; Welch p 0.023) | −0.6 (−2.1 .. +1.0) |
| Full generator − light generator | +2.6 (−1.2 .. +6.6) | −0.3 (−1.8 .. +1.2) |
| Light generator − extra SafeGreedy | +1.2 (−2.8 .. +5.2) | −0.3 (−1.9 .. +1.4) |
| Second generation − round-1 pool-Nm model (unpaired) | +5.2 / +4.0 / +7.8 (light / extra SafeGreedy / full), all conclusive | +1.0 / +1.3 / +0.7, none conclusive |

- In condition a the full-generator model is ahead, the opposite direction from head to head. Its advantage is
  fewer own immediate losses: 21.9% of games (DEFCON 16.1, held scoring card 5.8) against 25.8% for the
  extra-SafeGreedy model and 29.8% for the round-1 pool-Nm model.
- Condition a plays the player without the mask, head to head plays it with the mask: different players. Among
  the masked comparisons (condition b and head to head) no pair of results points in opposite directions with
  both significant.
- Every second-generation model is stronger than the round-1 pool-Nm model against SafeGreedy without the mask
  (+4 to +8), so a larger training set helps there; with the mask the ceiling hides it.

Endings in condition a (% of games):

| Configuration | Win | Own immediate loss (DEFCON / held scoring card) | Other loss | Opponent's immediate loss |
|---|---|---|---|---|
| Round-1 pool-S model | 53.2 | 42.8 (25.6 / 17.1) | 4.0 | 3.6 |
| Round-1 pool-Nm model | 68.8 | 29.8 (21.8 / 8.0) | 1.4 | 8.6 |
| Pool S without immediate-loss games | 54.9 | 42.2 (32.3 / 9.9) | 2.8 | 6.1 |
| Pool Nm turns 1 to 4 | 56.9 | 36.9 (26.6 / 10.2) | 5.9 | 6.7 |
| Light-generator model | 73.9 | 24.6 (18.8 / 5.9) | 1.4 | 7.8 |
| Extra-SafeGreedy model | 72.7 | 25.8 (19.5 / 6.3) | 1.5 | 8.1 |
| Full-generator model | 76.5 | 21.9 (16.1 / 5.8) | 1.5 | 8.7 |

In condition b, own immediate losses are 1.4 to 7.7% (highest: pool S without immediate-loss games, 7.7%; round-1
pool-S model 5.0%). "Other loss" in b: pool Nm turns 1 to 4 11.8%, round-1 pool-S model 9.5%, all others ≤ 5.2%.

## 3. Mechanisms: why round 1's pool S made a weak V

Both groups are compared with their round-1 parent on the same game seeds (condition a on the same machine,
paired; condition b on the CPU nodes, unpaired).

| Comparison | Condition a | Condition b |
|---|---|---|
| Pool S without immediate-loss games − round-1 pool-S model | +1.7 (−4.6 .. +8.2, p 0.61) | +1.8 (−2.0 .. +5.2) |
| Pool Nm turns 1 to 4 − round-1 pool-Nm model | **−11.7** (−15.8 .. −7.5, p < 0.001) | **−11.8** (−14.8 .. −8.6) |

- **Label noise (not supported).** 63.2% of pool S's games end by an immediate loss (62,125 by DEFCON, 961 by the
  Cuban Missile Crisis, 65 by a held scoring card). Dropping all of them leaves 36,849 games and 732,336 training
  positions (45% of the pool). The resulting V is no worse than the full pool S model, but it is not better
  either, and it does not lose fewer games by its own immediate loss (42.2% vs 42.8% without the mask; DEFCON
  rises from 25.6% to 32.3%, held scoring cards fall from 17.1% to 9.9%). Pool S's problem is not that it holds
  too many suicide games; taking them out does not teach V how to avoid suicide.
- **Coverage (supported).** Turns 1 to 4 of pool Nm are 1,576,204 training positions, 54% of the pool, and the
  model loses about 12 points. Round 1 cut pool Nm to 57% of its positions at random and lost only 2.4 (README,
  conclusion 2). So the loss comes from missing turns 5 to 10, not from fewer positions. In condition b it shows
  as games lost the ordinary way (11.8% against 2.2%). Position values of the later turns are necessary for
  strength. This matches round 1's observation that pool S's games are short (mean final turn 4.5).

## 4. The two self-play pools

Both pools were generated by the first-generation value player with the safety mask, in the pool-Nm seat mix with
the value player as the base seat (value player 0.40, value player with 10% / 30% random safe moves 0.25 / 0.20,
safe random 0.15). The full pool was cut by a rule fixed in advance (`pipeline/datagen/r2_v1f_cut.py`): each
machine's contiguous seed range is cut at the same fraction so that the training positions reach 579,400.

| | Light self-play pool | Full self-play pool | Extra SafeGreedy pool (reference) |
|---|---|---|---|
| Games | 20,025 | 20,606 (of 22,000 generated) | 26,000 (19,927 used) |
| Endings: VP / final scoring / DEFCON / Wargames / held card / Europe / draw (%) | 59.7 / 21.4 / 7.1 / 5.7 / 4.3 / 1.4 / 0.5 | 60.1 / 21.1 / 7.05 / 5.6 / 4.3 / 1.3 / 0.5 | 49.9 / 30.9 / 2.9 / 7.2 / 7.8 / 0.7 / 0.7 |
| DEFCON losses per seat-game, pure value seat | **3.3%** | **3.5%** | SafeGreedy seat **0.7%** |
| Same, 10% / 30% random / safe random seats | 4.4 / 4.3 / 1.5% | 4.1 / 4.4 / 1.5% | 1.4 / 2.4 / 2.2% |
| Mean final turn | 6.97 | 6.80 | 7.51 |
| USSR wins | 52.4% | 49.9% | 58.1% |
| Generator vs SafeGreedy (with mask) | 89.5% (200 games) | 95.2% (400 games; round 1's condition b, seed 0) | — |

The two self-play pools look almost the same. Looking at 4 samples instead of 1 does not change how often the pure
value seat loses by DEFCON (3.5% vs 3.3%); in self-play it is about 5 times SafeGreedy's rate. The earlier
suspicion that the light setting's single sample made the pool worse is therefore ruled out: the two generator
experiments differ only in the strength of the generator, and the stronger generator gave the weaker V.

Files: `V1_stats.json` (light), `V1f_cut.json` (full, after the cut), `Nmp_stats.json` (extra SafeGreedy pool).

## 5. Offline metrics (held-out positions, mean over 5 seeds)

| Model | Log-loss on Nm | Log-loss on light pool | Log-loss on full pool | AUC on full pool | ECE on full pool |
|---|---|---|---|---|---|
| Full-generator model | 0.389 | 0.412 | **0.405** | 0.899 | 0.017 |
| Light-generator model | 0.389 | 0.413 | 0.411 | 0.897 | 0.022 |
| Extra-SafeGreedy model | 0.388 | 0.424 | 0.431 | 0.890 | 0.039 |
| First-generation value player (seed 0 only) | 0.392 | 0.431 | 0.437 | 0.888 | 0.040 |

On the generator's own positions the generator-data models have the better offline metrics, as expected, and
they are the weaker players head to head. This repeats round 1 (README, conclusion 6): offline metrics tell the
training distributions apart but do not predict playing strength. Full tables: `offline_v1f.csv` (the three main
second-generation models and the first-generation player on pools S, Nm, light and full), `offline_r2.csv`
(round-1 and the other round-2 models on S, Nm and the light pool), `offline_mech_SNm.csv` (the two mechanism
groups on S and Nm).

## 6. Cross-play table: is there one strength scale?

Seven players, every pair 400 games on seeds 7000 to 7199 × both sides, all on the main server. All four value
players use the mask. Some pairs reuse earlier games with identical settings (round 1's condition b, the head to
head of section 1, the search player's own runs); 16 groups (6,200 games) were played to complete the table. Five
reused games were replayed with the current code and matched bit for bit.

Cell = score of the row player against the column player, % [Wilson 95%]:

| Row \ column | Light-gen s0 | Search, linear | Extra-SG s0 | Search, V | Gen-1 Nm s0 | Round-1 S s0 | SafeGreedy |
|---|---|---|---|---|---|---|---|
| Light-generator s0 | — | 48.5 [43.6, 53.4] | 55.6 [50.7, 60.4] | 52.4 [47.5, 57.2] | 54.8 [49.9, 59.6] | 64.1 [59.3, 68.7] | 97.0 [94.8, 98.3] |
| Search, linear leaf | 51.5 [46.6, 56.4] | — | 47.5 [42.7, 52.4] | 55.6 [50.7, 60.4] | 55.4 [50.5, 60.2] | 68.4 [63.7, 72.7] | 93.8 [90.9, 95.7] |
| Extra-SafeGreedy s0 | 44.4 [39.6, 49.3] | 52.5 [47.6, 57.3] | — | 51.6 [46.7, 56.5] | 55.0 [50.1, 59.8] | 65.2 [60.5, 69.8] | 95.2 [92.7, 96.9] |
| Search, V leaf | 47.6 [42.8, 52.5] | 44.4 [39.6, 49.3] | 48.4 [43.5, 53.3] | — | 50.7 [45.9, 55.6] | 64.8 [59.9, 69.3] | 94.2 [91.5, 96.1] |
| First-generation (pool Nm) s0 | 45.2 [40.4, 50.1] | 44.6 [39.8, 49.5] | 45.0 [40.2, 49.9] | 49.2 [44.4, 54.1] | — | 69.2 [64.6, 73.6] | 95.2 [92.7, 96.9] |
| Round-1 pool-S s0 | 35.9 [31.3, 40.7] | 31.6 [27.3, 36.3] | 34.8 [30.2, 39.5] | 35.2 [30.7, 40.1] | 30.8 [26.4, 35.4] | — | 90.5 [87.2, 93.0] |
| SafeGreedy | 3.0 [1.7, 5.2] | 6.2 [4.3, 9.1] | 4.8 [3.1, 7.3] | 5.8 [3.9, 8.5] | 4.8 [3.1, 7.3] | 9.5 [7.0, 12.8] | — |

Bradley–Terry model: P(i beats j) = σ(r_i − r_j), draws as half a win, SafeGreedy fixed at Elo 0, intervals from
2,000 bootstrap resamples of game seeds within each pair.

| Player | Elo | 95% | Mean score against the other six |
|---|---|---|---|
| Light-generator s0 | 527 | 497 .. 560 | 62.1 |
| Search, linear leaf | 526 | 497 .. 560 | 62.0 |
| Extra-SafeGreedy s0 | 517 | 487 .. 551 | 60.7 |
| Search, V leaf | 501 | 471 .. 535 | 58.4 |
| First-generation (pool Nm) s0 | 499 | 468 .. 533 | 58.1 |
| Round-1 pool-S s0 | 396 | 365 .. 430 | 43.1 |
| SafeGreedy | 0 | — | 5.7 |

Goodness of fit:

| Test | Statistic | p |
|---|---|---|
| Deviance G² (15 df = 21 pairs − 6 parameters), χ² | 20.7 | 0.148 |
| Same, parametric bootstrap | — | 0.152 |
| Pearson X², binomial variances | 20.5 | 0.153 |
| Pearson X², seed-bootstrap variances (accounts for the two games of a seed) | 22.5 | 0.095 |

- Largest residual: round-1 pool-S s0 against first-generation s0, −4.8 points (z = −2.0). The next are +4.2 and
  +3.9 points (z = +1.7); every other pair has |z| ≤ 1.6 (binomial standard errors).
- One intransitive triple on point estimates: light-generator s0 > extra-SafeGreedy s0 (55.6) > linear-leaf search
  (52.5) > light-generator s0 (51.5). Two of its three edges have intervals that cover 50%. No triple has all
  three intervals above 50% (Wilson or seed bootstrap).
- **Answer:** on these seven players a single strength scale holds; nothing deviates from it beyond sampling
  error. With 400 games per pair the 95% interval is about ±4.9 points, so intransitive effects smaller than about
  5 points cannot be excluded. The top five are within 28 Elo (about 54% to 46%); their internal order is not
  resolved.
- The cross table has one seed per model, and seed 0 happens to be the strongest light-generator model (54.8 in
  section 1). Its 55.6% against extra-SafeGreedy s0 does not stand for the configurations; the configuration-level
  comparison is section 1 (−3.2).
- The two search players (same budget, different leaves) are in the top group. The linear leaf uses no V and
  still ties with the V-leaf search (55.6% head to head). See the [search page](../search_opponent/).

Files: `cross.md` (all 21 pairs with predicted values and residuals, source files), `cross.json`.

## 7. What is verified, what is inferred, what was not audited

**Verified (measured on the games):**

- Every score, interval and test in this page (`r2_final.md` / `.json`, `cross.md` / `.json`, regenerated by
  `pipeline/analysis/analyze_r2_final.py` and `pipeline/analysis/cross_r2.py` from the game rows).
- 37,800 evaluation games (plus 22,000 games generated for the full self-play pool) with 0 exceptions and 0
  aborted games.
- The engine switch in the middle of the round changed no game (section 10 and the
  [engine page](../../../results/engine/)): 809 round-2 games sampled after the switch were replayed on the old engine and
  matched step for step, and a separate check replayed 3,998 recorded games, 2,000 SafeGreedy games and 2,800
  data-generation games with identical results.
- The two self-play pools have the same DEFCON-loss rate for the value seat (3.5% vs 3.3%).
- The Bradley–Terry fit and the absence of significant intransitive triples (section 6).

**Inferred (consistent with the data, not tested):**

- *Why the generator's data hurts against the generator.* One possible mechanism: self-play positions concentrate
  where two copies of the same value player go, and what V learns there does not help against that player,
  whereas the SafeGreedy-family pool is more spread out. A direct test: play the full-generator models against
  the same-generation baseline (first-generation seeds 1 to 4) and check whether the deficit appears only against
  seed 0 itself. Not run.
- That about 2.8 of the 6.3 points of the extra-SafeGreedy model come from seed 0 being weak or from playing
  against oneself (section 1); the two cannot be separated with these data.
- That V "learned more of what not to do" from the generator's games, as an explanation of the condition-a
  advantage (section 2).
- That late-turn positions are what the coverage group lacks (section 3): the comparison with round 1's random
  cut supports it, but the size of the two cuts is not identical (54% and 57%).

**Not audited step by step** (covered only by the general engine evidence, not by a replay of these games):

- Games started on the main server after the in-run audit was stopped (2026-11-26 02:18): condition a of the two
  mechanism groups after the switch (2,030 games) and the full-generator head to head (2,000 games).
- The full-generator model's conditions a and b on the CPU nodes.
- In the cross-play groups played by the search runner, value-player seats do not log their per-decision values,
  so those audited games were compared by history and result only.

## 8. Scale, machines, engine

| Block | Groups × games | Where | Engine |
|---|---|---|---|
| Head to head: light-generator, extra-SafeGreedy | 10 × 400 | main server | old engine for the first 593 games, then the fast engine |
| Head to head: full-generator | 5 × 400 | main server | fast |
| Full-generator: conditions a, b | 10 × 400 | CPU nodes, seeds split | fast |
| Mechanism groups: condition a | 10 × 400 | main server | old engine for the first 1,970 games, then fast |
| Mechanism groups: condition b | 10 × 400 | CPU nodes, seeds split | fast |
| Light-generator and extra-SafeGreedy vs SafeGreedy: a, b | 20 × 400 | CPU nodes, seeds split | fast |
| Generator-only, small Nm, same-generation baseline | 14 × 400 | CPU nodes, seeds split | fast |
| Cross-play: new pairs | 16 groups, 6,200 games | main server | fast |
| Full self-play pool | 22,000 games, 20,606 kept | all three machines | fast |

- **Engine.** On 2026-11-25 at 23:18 the running jobs were stopped between games and resumed on the fast engine
  (ts-env `544e59a`, now ts-env main; same results, about 11 times faster for the value player). Every game row
  records its engine commit. See the [engine page](../../../results/engine/).
- **Machines.** Value-network outputs on the CPU nodes and the main server differ by 1 to 2 ulp. The value player
  often has exact ties between options; when the set of tied options changes, the game diverges. So games are
  only statistically equivalent across machines. Rules used: every remote block splits its seeds between the two
  nodes in the same way for every configuration (seeds 7000 to 7099 on one, 7100 to 7199 on the other); paired
  statistics are computed only between games of the same machine; comparisons between a main-server group and a
  remote group are unpaired (marked "different" above). The per-machine means of a configuration agree (e.g.
  condition b, extra-SafeGreedy 95.9 vs 96.6, full generator 96.0 vs 95.2; full table in `r2_final.md`).
- **Not used:** 31 early games of the same-generation baseline on the main server (seeds 7000 to 7007), so that
  every remote configuration has the same seed split.
- **Round-1 rows.** The first 60 rows of round 1 lack one derived field; "own immediate loss" is recomputed for
  all rows from the loser and the reason (DEFCON, Cuban Missile Crisis or held scoring card). This changes the
  attribution of 9 rows (8 in condition a, 1 in c) against the old field; the round-1 ending table in the README
  already used this rule, and its values agree with `r2_final.md`.
- **Cost on the fast engine** (main server, fully loaded, wall seconds per game): head to head 66 (old engine
  about 1,000 to 1,100), condition a 12 to 13 (old 204 to 257), full-generator head to head 45, cross-play
  including search players 101. Generating the full self-play pool cost 25 to 34 CPU seconds per game.

## Files

| File | What |
|---|---|
| `r2_final.md`, `r2_final.json` | Per group, per configuration, all comparisons, endings, per-machine means (written by `pipeline/analysis/analyze_r2_final.py`) |
| `cross.md`, `cross.json` | Cross-play table, Bradley–Terry fit, residuals, sources (`pipeline/analysis/cross_r2.py`) |
| `offline_v1f.csv`, `offline_r2.csv`, `offline_mech_SNm.csv` | Offline metrics (section 5) |
| `V1_stats.json`, `V1f_cut.json`, `Nmp_stats.json` | Pool statistics (section 4) |

Game rows, logs and position shards stay on the lab server (about 18 MB of rows for the analysis, several GB of
positions). Commands: `pipeline/run_round2_train.sh` (training), `pipeline/run_round2_fast.sh` and
`pipeline/run_round2_v1f.sh` (games, the full self-play pool, its cut and training), `pipeline/remote/` (CPU
nodes). Checkpoints of seed 0 of the three main second-generation models are in `checkpoints/`.
