# Same AUC, Different Player (APPML 2026 course project)

We let scripted players of the board game Twilight Struggle play each other, fit a value function
V(s) = P(win | position) to the results, and turn V into a player by one-step look-ahead. The project studies one
question about that loop:

> **How does the strength of the player that generates the training data (the *generator*) carry over, through
> one step of policy improvement, to the value player built from V? If we repeat the loop, with the value player
> generating the next training pool, does strength keep growing or does it saturate?**

How we work: run the real pipeline (engine → generated data → trained V → value player), find the step that does
badly, turn it into a scientific question, state hypotheses, and test them. **The MVP ends when the hypotheses are
tested.** Fixes that follow from the answer are proposed in the report, not built. We concentrate on this one
contribution; ranking losses are a secondary add-on and hybrid rule + V players are outside the MVP. Readers of
the earlier version of this README: the old questions Q1 to Q5 are mapped to their new place in
[Old question numbers](#old-question-numbers).

> **Engine.** Everything here needs the rules-fixed ts-env, commit **`dd93090`** (main after the rules fix of
> 2026-11-25) or a descendant. The submodule `third_party/ts-env` is pinned to **`544e59a`**, ts-env main since
> 2026-11-26: the same rules with a faster `Game.clone()`, about 11 times faster for the value player and
> step-for-step identical in every check ([`results/engine/`](results/engine/)). Round 1 and the first part of
> round 2 ran on `dd93090`, the rest of round 2 on `544e59a`. Older results in `docs/project-intro.md` and the
> proposal were produced on the pre-fix engine (`6791b34`, tag `pre-rules-fix-6791b34`) and are not comparable
> with the numbers below. The pipeline refuses to run on an engine that does not contain `dd93090`.

## The loop

```
 generator plays itself ──> positions + game results ──> MLP fits V ──> value player (V + one-step look-ahead)
        ^                                                                              │
        └──────────── round 2 onwards: the value player becomes the next generator ────┘
```

1. **Generate.** The generator (a fixed mix of scripted seats, guide section 6) plays 100,000 games; positions are
   recorded with the game's result as the label.
2. **Fit V.** An MLP (512 × 2) is trained with BCE on those labels (guide section 7).
3. **Play.** At each decision the value player simulates each option, scores the resulting position with V and
   picks the best (guide section 4).

V estimates how positions turn out under the generator's own play, and choosing the option with the best estimate
is one step of policy improvement. So the value player is usually stronger than its generator. The question is how
much of the generator's strength reaches the value player, and what happens when the improved player generates the
next pool.

| Hypothesis | Prediction | Test | Status |
|---|---|---|---|
| **Transfer** | a stronger generator gives a stronger value player | pool S (greedy) vs pool Nm (SafeGreedy), round 1 | **supported** for the two scripted generators, in all three conditions and head to head (conclusions 1 to 3) |
| **Iteration** | the improvement continues for at least one more round; the alternative is saturation | the value player's self-play positions added to the training data, round 2 | **not supported**: the generator's data gives a *weaker* V head to head (−6.6 against the same amount of SafeGreedy-family data, conclusive) and no second-generation model beats a retrained first generation (conclusion 9). Round 3 not run |
| **Label noise** (mechanism) | suicide endings make pool S's labels noisy; removing those games recovers much of the gap | V trained on pool S without immediate-loss games, round 2 | **not supported**: +1.7 (−4.6 .. +8.2), and the model blows itself up as often (conclusion 11) |
| **Coverage** (mechanism) | pool S's games are short and cover few later positions; restricting Nm to early turns loses much of its advantage | V trained on pool Nm positions from turns 1 to 4 only, round 2 | **supported**: −11.7 (−15.8 .. −7.5), against −2.4 for a random cut of similar size (conclusion 11) |
| **Data volume** (control) | the gap is not just Nm's larger number of positions | V_Na: pool Nm subsampled to pool S's number of positions | **answered in round 1**: largely ruled out; volume explains at most about 6 of the 15.5 points (conclusion 2) |

## Status on 2026-11-26

| Part | Status |
|---|---|
| Pipeline on the fixed engine: data generation, training, fair value player, leak test, analysis | done |
| Round 1: two generators, 5 training seeds each, three evaluation conditions | **done** (results below) |
| Round 1: d (V_Na, data volume) and f (V_S vs V_N head to head) | **done** (results below) |
| Round 1: e (variance decomposition) | stopped after 5 of 13 groups; one partial conclusion (below) |
| Why the problem is hard to see: offline metrics of the round-1 models | done (below) |
| Measurement validity: which opponent to evaluate against | done (below) |
| Round 2: the value player's self-play pools, second-generation V (3 configurations + 2 small-data controls + a retrained first generation), head to head and against SafeGreedy | **done** ([`results/round2/`](results/round2/), conclusions 9 and 10) |
| Round 2: label-noise and coverage hypotheses | **done** (conclusion 11) |
| Round 2: 7-player cross-play table, one strength scale | **done** (conclusion 12) |
| Search-based evaluation opponent | **done** ([`results/search_opponent/`](results/search_opponent/), conclusion 13) |
| Fast engine (about 11×, identical results), merged into ts-env main | **done** ([`results/engine/`](results/engine/)) |
| Round 3 (a further generation) | **not run**: the first iteration gave no gain (decision of 2026-11-26) |
| Mechanism of the Iteration result (why the generator's data hurts against the generator) | open; one direct test is proposed, not decided |
| Ranking losses (pointwise vs RankNet / ListNet / LambdaRank) | secondary, not started |
| Hybrid rules + V | outside the MVP; proposed only |

The open work, in priority order, is in [`docs/next-steps.md`](docs/next-steps.md). Deadlines: experiments close
2026-11-28/29, presentation 2026-12-03, report 2026-12-07.

## Round-1 results

Two training pools, each 100,000 generated games: **pool S** (the original greedy family; 62% of its games end
by a player triggering DEFCON 1 on itself) and **pool Nm** (the same seat mix with every greedy replaced by
SafeGreedy, which does not do that; 2.8% DEFCON endings). Same recipe for both (MLP 512 × 2 on the 3,081-dim
observation, BCE on the game result), **5 training seeds per pool**. Every model played 400 games (200 seeds ×
both sides) with the fair look-ahead (no hidden information, see the guide). Score = win 1, draw 0.5, loss 0.

| Condition | V_S mean (sd) | V_N mean (sd) | V_N − V_S | two-level bootstrap 95% |
|---|---|---|---|---|
| a: no safety mask, vs SafeGreedy | 53.2 (4.7) | 68.8 (2.4) | +15.5 | 10.3 .. 20.5 |
| b: safety mask, vs SafeGreedy | 85.2 (3.3) | 94.9 (1.2) | +9.7 | 6.3 .. 12.9 |
| c: no safety mask, vs original greedy | 91.0 (2.3) | 95.5 (1.5) | +4.5 | 1.9 .. 7.1 |

Mean and sd are over the 5 trained models (unit = model). The bootstrap resamples models, then game seeds inside
each model. Welch p = 0.001 / 0.002 / 0.009.

Two more groups of round 1, both without the safety mask:

| Group | What | Result |
|---|---|---|
| d: data volume | V_Na (pool Nm subsampled to pool S's 1.65 M positions, 5 seeds) vs SafeGreedy, as in a | 66.3 (sd 1.9); V_Na − V_S = +13.1 (7.9 .. 18.0, Welch p = 0.002); V_Na − V_N = −2.4 (−6.2 .. 1.3, Welch p = 0.12, not significant) |
| f: head to head | V_S s_i vs V_N s_i for i = 0 to 4, both sides without the mask, 200 games per pair (100 seeds × both sides) | V_S scores 42.4% (two-level bootstrap over pairs, then seeds: 38.9 .. 46.1); all 5 pairs below 50% (38.5 to 46.5) |

Round 1 played 16,775 games in all (a, b, c, d: 35 groups × 400; e: 1,775; f: 1,000) with 0 exceptions and 0
aborted games.

Full tables, all in [`results/round1/`](results/round1/): `games_summary.md` (per model, by side and by cause of
the game's end; configuration comparisons; seed spread; e; f; old Q1 / Q2), `groups.csv` (the per-group table),
`comparisons.json`, `heterogeneity.json` (seed spread vs game noise), `q1.json` (offline metrics vs playing
strength), `endings.md` (how the games end, per configuration; it counts wins, so a draw counts 0 there and 0.5 in
the score) and `offline_r1.md` (offline metrics of all 28 round-1 models on both held-out sets). All of
`games_summary.md`, `groups.csv`, the three JSON files and `endings.md` are regenerated exactly by
`pipeline/analysis/analyze_r1.py --min-n 200` and `pipeline/analysis/endings_r1.py --min-n 200` from the round-1
game files (kept on the lab server, not in this repository).

## Round-2 results

The generator is now the best round-1 player: V_N s0 with the safety mask (the *first-generation value player*),
playing itself. Its self-play games were generated twice, with a cheap look-ahead (20,025 games) and with the
normal one (20,606 games). Each second-generation model is trained on all of pool Nm plus 579,400 extra positions,
5 training seeds per configuration, and plays 400 games with the mask **head to head against the
first-generation value player** (50% = as strong as it). Full results, names and the comparison of every pair:
[`results/round2/`](results/round2/).

| Extra 579k training positions from | Head to head | 95% | Difference to the SafeGreedy control | 95% |
|---|---|---|---|---|
| more SafeGreedy-family games (the control) | 56.3 | 53.9 .. 58.8 | — | — |
| the generator, cheap look-ahead | 53.1 | 50.5 .. 55.7 | −3.2 | −6.8 .. +0.2 (Welch only) |
| the generator, normal look-ahead | 49.6 | 45.9 .. 53.1 | **−6.6** | **−11.0 .. −2.3** (conclusive) |
| (none: first generation retrained with seeds 1 to 4) | 52.8 | 49.8 .. 55.8 | | |

| Other groups | Measure | Score | Difference | 95% |
|---|---|---|---|---|
| only the 579k generator positions vs 579k positions of pool Nm | head to head | 36.9 vs 44.3 | −7.5 | −12.8 .. −2.1 |
| pool S without immediate-loss games vs V_S (label noise) | condition a | 55.0 vs 53.2 | +1.7 | −4.6 .. +8.2 |
| pool Nm turns 1 to 4 only vs V_N (coverage) | condition a | 57.1 vs 68.8 | −11.7 | −15.8 .. −7.5 |
| generator (normal) vs SafeGreedy control | condition a (no mask) | 76.5 vs 72.7 | +3.8 | 0.1 .. 7.4 |
| generator (normal) vs SafeGreedy control | condition b (mask) | 95.6 vs 96.2 | −0.6 | −2.1 .. +1.0 |

Intervals are two-level bootstraps (models, then game seeds). Round 2 played 37,800 evaluation games (plus 22,000
self-play games for the second pool) with 0 exceptions and 0 aborted games.

## Current conclusions

**1. Generator strength carries over (Transfer).** The two generators differ clearly in strength: SafeGreedy
beats greedy 96.0% (400 games, `results/round1/safe_greedy_validation/summary.txt`). The V trained on SafeGreedy's
pool is the stronger player in all three conditions, by +15.5, +9.7 and +4.5 points (table above). Played
directly against each other (f), V_S scores 42.4% (38.9 .. 46.1) against V_N, and each of the 5 pairs is below
50%.

**2. Not a data-volume effect (Data volume, answered).** Pool Nm has 2.91 M training positions against pool S's
1.65 M. V_Na, trained on pool Nm cut to 1.65 M positions, scores 66.3 ± 1.9: 13.1 points above V_S (7.9 .. 18.0)
and 2.4 points below V_N (−6.2 .. 1.3, not significant). The interval bounds the volume effect at about 6 of the
15.5 points; most of the gap comes from what the training pool contains, not how big it is.

**3. Where the gap comes from.** Mean over the 5 models of each configuration, % of all games
(`results/round1/endings.md`):

| Condition | Configuration | Win | Own immediate loss (DEFCON / held scoring card) | Other losses |
|---|---|---|---|---|
| a | V_S | 53.2 | 42.8 (25.6 / 17.1) | 4.0 |
| a | V_N | 68.8 | 29.8 (21.8 / 8.0) | 1.4 |
| b | V_S | 84.9 | 5.0 (5.0 / 0.0) | 9.5 |
| b | V_N | 94.8 | 2.8 (2.8 / 0.0) | 2.2 |

"Own immediate loss" is a game the model's side loses at once by DEFCON 1, the Cuban Missile Crisis (0 here) or a
held scoring card, as the engine assigns the blame. In a, about 13 of the 15.5 points come from fewer own
immediate losses (42.8% → 29.8% of games). In b the safety mask removes most of those, and V_N is still 9.7
points ahead, mainly by losing fewer games the ordinary way (9.5% → 2.2%). So V_N's advantage is not only that it
avoids suicide.

**4. The value player already beats its generator by a wide margin.** V_N scores 68.8% against SafeGreedy without
the safety mask and 94.9% with it. V_S scores 91.0% against the original greedy. This is the policy-improvement
step the iteration builds on, and it is why round 2 cannot measure progress against SafeGreedy any more (b is at
93 to 96% per model).

**5. Seed-to-seed spread is a symptom of bad data, not a separate problem.** The previous version of this README
listed large training-seed spread as its own finding. It is not: only the models trained on pool S spread more
than game noise allows. On pool Nm the seeds spread about as much as the games alone would make them. The p value
is Cochran's Q test of "all models of the family are equally strong" (`results/round1/heterogeneity.json`).

| Condition | V_S: sd over 5 seeds | game noise | p | V_N: sd over 5 seeds | game noise | p |
|---|---|---|---|---|---|---|
| a | 4.7 | 2.5 | 0.004 | 2.4 | 2.3 | 0.33 |
| b | 3.3 | 1.7 | 0.002 | 1.2 | 1.1 | 0.36 |
| c | 2.3 | 1.4 | 0.019 | 1.5 | 1.0 | 0.056 |

V_Na (d) behaves like V_N: sd 1.9 against 2.3 game noise, p = 0.60. Adding the three e models that change only the
init or the order seed (below) to the 5 V_N seeds gives 8 models of the V_N recipe with sd 2.5 against 2.4, p =
0.45. "Game noise" is the sd across models expected if all were equally strong (from each model's own games;
`games_summary.md`). See the guide, section 7, for what "seed" means here.

**6. Why this is hard to see: offline metrics look normal.** Scored on its own held-out games, V_S looks like a
healthy classifier (AUC 0.736 to 0.738, ECE 0.014 to 0.017 over the 5 seeds) and still plays worst. Offline
metrics separate the training recipes, but only when they are computed on the right held-out set. Four recipes
were played in condition a, d or e: V_N (8 models, mean score 69.5), N_sub (2 models trained on 80% of pool Nm,
68.1), V_Na (66.3) and V_S (53.2). On pool-Nm held-out positions, AUC, log-loss and Brier rank the four recipes
exactly in that order (Spearman ρ = ±1 between recipe means). On pool-S held-out positions the overall metrics
rank them backwards or not at all: V_S has the best AUC (0.736 to 0.738 vs 0.722 to 0.726) and the best
log-loss (0.599 to 0.601 vs 0.75 to 0.83); log-loss ρ = +1 (wrong direction), AUC ρ = −0.2. Inside a recipe no
offline metric predicts playing strength: AUC on the model's own pool differs by at most 0.0015 between the 5 seeds (V_S 0.7360
to 0.7375, V_N 0.9040 to 0.9045) while condition a spans 12.5 points for V_S (47.9 to 60.4), and over all 20
models, after removing each recipe's mean, none of the 21 metric variants has a permutation p below 0.05 (the
smallest: log-loss on Nm, ρ = −0.47, p = 0.06). Details: `results/round1/q1.json` and the Q1 block of
`games_summary.md`.

**7. Measurement: why the yardstick is SafeGreedy.** Against the original greedy every model scores 88 to 97%,
and about two thirds of the value players' wins (61 to 71% per model) are games greedy loses by its own DEFCON 1,
on average in turn 3.2. That compresses the gap between models (+4.5 in c against +15.5 in a), so SafeGreedy is
the main opponent. On the new engine the sign of V_N − V_S is the same against both opponents; no flip between
configurations. Ranking all 10 models against SafeGreedy (a) and greedy (c) gives Spearman ρ = 0.61 (bootstrap
over models and games −0.21 .. 0.92), and that agreement comes mostly from the difference between configurations.
Inside a configuration the seed order does not carry over between a and c (ρ = −0.30 for V_S, −0.60 for V_N), but
in c the seeds differ by little more than game noise (table in point 5), so this is not evidence that the order
reverses.

**8. Variance decomposition (e): only partly done.** The plan was 13 models around V_N s0, each changing one
source of training randomness (init seed, data order, or which 80% of pool Nm), in condition a. It was stopped
after 5 groups (1,775 games) when the cores were given to round 2:

| Model | Varied | Games | Score % |
|---|---|---|---|
| V_N s0 (base, the a group) | — | 400 | 68.5 |
| N_init1 | init seed | 400 | 68.5 |
| N_init2 | init seed | 200 | 73.0 |
| N_order1 | data order | 400 | 71.0 |
| N_sub0 | 80% subset, subset seed 0 | 400 | 65.4 |
| N_sub1 | 80% subset, subset seed 1 | 375 | 70.9 |

The only conclusion it supports: inside the V_N recipe the effect of the init seed and the data order is too small
to measure (the 8-model family of point 5, p = 0.45). The two subset models differ by 5.5 points (p = 0.11),
which is not conclusive, and how much each of the three sources contributes is not answered. The 8 groups that
never started (init3–4, order2–4, sub2–4) will not be run.

**9. Iteration: the generator's strength does not reach V after one more step.** Replacing the 579k extra
positions from SafeGreedy-family games with the first-generation value player's own self-play positions makes V
weaker head to head, not stronger: −6.6 points (−11.0 .. −2.3) when the generator uses its normal look-ahead,
−3.2 (−6.8 .. +0.2) with a cheap one. The stronger setting of the generator (95.2% against SafeGreedy, against
89.5%) gave the weaker V. No second-generation model is significantly stronger than the first generation retrained
with another seed (52.8; differences +3.5, +0.2, −3.2), so the loop does not improve after the first step. The
generator-data models do not lose by blowing themselves up (3.0 to 3.4% of games, against 4.8% for the control);
they lose more ordinary games. With small data the same holds: 579k generator positions alone score 36.9, 579k
pool-Nm positions 44.3 (−7.5, −12.8 .. −2.1). Why the generator's data hurts against the generator is not
known; a possible mechanism and a direct test are in `results/round2/`, section 7.

**10. Against SafeGreedy the generator data does not hurt, and offline metrics favour it.** Without the safety
mask the normal-look-ahead model beats the control by +3.8 (0.1 .. 7.4), mainly through fewer own immediate
losses; with the mask all second-generation models are at 95.6 to 96.2%, the ceiling. On the generator's own
held-out positions the generator-data models have better log-loss and calibration than the control (0.405 vs 0.431
log-loss), while playing worse head to head: the same pattern as conclusion 6.

**11. Mechanisms of round 1's gap: coverage, not label noise.** Pool S without its 63.2% of immediate-loss games
(36,849 games left) gives a V that is no better than V_S (+1.7, −4.6 .. +8.2) and loses by its own immediate loss
just as often (42.2% against 42.8% of games). Pool Nm restricted to turns 1 to 4 (54% of its positions) loses
11.7 points (−15.8 .. −7.5) without the mask and 11.8 with it, while round 1's random cut to 57% lost only 2.4. V
needs the later turns; pool S's games end on turn 4.5 on average.

**12. One strength scale holds on seven players.** A cross-play table of SafeGreedy, four value players (round 1
S and Nm, two second-generation models; seed 0, with the mask) and two search players, 21 pairs × 400 games, is
fitted by a Bradley–Terry model within sampling error (deviance 20.7 on 15 df, p = 0.15; largest residual 4.8
points). No intransitive triple is significant. The resolution is about ±5 points per pair, and the top five
players are within 28 Elo of each other (SafeGreedy = 0, the top player 527).

**13. A search player is not a stronger opponent.** A two-ply search with V at the leaves, our own player of the
same class of algorithm as the digital edition's computer opponent (shallow search plus an evaluation function),
scores 0.525 [0.477, 0.571] against the one-step value player in 400 games: not stronger. The same search with a
hand-written linear evaluation scores the same (0.525) and makes mostly different choices, so it can serve as an
evaluation reference from an independent source ([`results/search_opponent/`](results/search_opponent/)).

## Limitations

- **The framing came after the data.** Round 1 was designed around the old questions Q1 to Q3; the Transfer
  hypothesis was named after seeing its results. The Iteration and mechanism hypotheses are stated before their
  results.
- **No cross experiments between the steps of the loop.** Every V is played by the same player (`--prune 10 --k 4`)
  with the same network recipe; we have not varied the look-ahead or the model together with the generator.
- **Three points of generator strength, one iteration.** Greedy, SafeGreedy and the first-generation value player
  (in two look-ahead settings). That is a direction, not a curve, and the Iteration result rests on one step.
- **Mixed, not replaced, data in the main iteration test.** The second-generation models add the generator's
  positions to all of pool Nm (17% of their training set); only the small-data control (36.9 vs 44.3) uses the
  generator's positions alone. A full-size pool of self-play games was not generated.
- **The head-to-head opponent is the generator itself.** The main measure plays each second-generation model
  against the very player whose games it was trained on. That is the natural test of the loop, but it may be the
  reason for the negative result (conclusion 9); the retrained first generation was not used as an opponent.
- **Round 2 ran on three machines.** Tiny floating-point differences between machines make games diverge, so
  comparisons across machines are unpaired (`results/round2/`, section 8).
- **The pools differ in more than strength.** Pool S games are shorter (mean final turn 4.5 vs 7.5) and end
  differently; the label-noise and coverage groups of round 2 separate two of these differences (coverage
  matters, label noise does not).
- **The value player is not a pure improvement of its generator.** It prunes options with SafeGreedy's static
  score and lets SafeGreedy finish the clicks of a card (guide section 4), also when V comes from pool S. And V
  estimates the value of the pool's whole seat mix (40% of seats are the named generator, the rest noisier
  variants), not of the generator alone.
- **Each pool was generated once.** Data-set variation is only partly probed: 5 models were trained on 80% subsets
  of pool Nm, and only two of them were played (conclusion 8).

## Old question numbers

The previous README and the result files of round 1 (`games_summary.md`, `q1.json`, `analyze_r1.py`) use Q1 to
Q5.

| Old | Question | Now |
|---|---|---|
| Q1 | Do offline metrics predict playing strength? | "Why this is hard to see" (conclusion 6), part of the main line; the model zoo is optional |
| Q2 | Does the ranking of models depend on the opponent? | Measurement validity (conclusion 7) |
| Q3 | Does the pool that generated the training data matter? | First evidence for the core question (Transfer, conclusions 1 to 3) |
| Q4 | Pointwise vs RankNet / ListNet / LambdaRank | Secondary add-on experiment; answers the advisor's "time permitting" suggestion |
| Q5 | Hybrid player: hand-written rules + V | Outside the MVP; proposed as an optimisation in the report |

**Name clash.** In round 2, "pool V1" is the pool generated by V_N s0 with the safety mask, and V2 / V3 are the
next generations trained in this project. They are not the ts-eval networks V1 to V3 that the proposal and
`project-intro.md` describe (old engine).

## Repository layout

| Path | What |
|---|---|
| `docs/mvp-guide.md` | **Start here.** The question, the game, the player, the opponents, the data, the seeds, the leak test, the engine fix |
| `docs/next-steps.md` | Open work in priority order (input, output, acceptance, compute) |
| `docs/project-intro.md`, `docs/proposal/` | October project intro and the proposal (pre-fix engine numbers) |
| `pipeline/` | All code of rounds 1 and 2, the search player and the CPU-node scripts (see the file map in the guide) |
| `checkpoints/r1_N_s0`, `checkpoints/r1_S_s0` | Two round-1 value networks (7.4 MB each), seed 0 of each pool |
| `checkpoints/r2_V2mix_s0`, `r2_V2mixf_s0`, `r2_Nplus_s0` | Seed 0 of the three main second-generation models (7.4 to 7.7 MB each; names in `results/round2/`) |
| `results/round1/` | Round-1 result tables (md / csv / json) |
| `results/round2/` | Round-2 results: the write-up (`README.md`) and its tables |
| `results/search_opponent/` | The search-based evaluation opponent |
| `results/engine/` | The fast engine and its equivalence checks |
| `third_party/ts-env` | Game engine, pinned at `544e59a` (rules fix `dd93090` + fast clone) |
| `third_party/ts-eval` | Prior project (oracles, V2, LLM training); pinned at the pre-fix engine, reference only |
| `runs/` | Your local outputs (git-ignored) |

## Quick start

Tested on Linux with Python 3.12, numpy 2.3 and torch 2.13 (a CPU build of torch is enough for everything except
full-size training). The engine itself only needs numpy.

```bash
git clone git@github.com:bingyang1132/APPML-project-2026.git
cd APPML-project-2026
git submodule update --init third_party/ts-env       # the engine at 544e59a; ts-eval is not needed
git -C third_party/ts-env log -1 --format=%h         # must print 544e59a

python -m venv .venv && source .venv/bin/activate     # or any env with Python >= 3.11
pip install numpy torch pytest
export TS_ENV_DIR=$PWD/third_party/ts-env             # the default; set it if your engine lives elsewhere
```

All commands below run from the repository root, keep their output under `runs/`, and use few cores (the
`--workers` value). Timings were measured on a heavily loaded 128-core server.

```bash
# 1. load the shipped value networks and score a few positions (seconds)
python pipeline/common.py

# 2. SafeGreedy unit tests (seconds)
PYTHONPATH=third_party/ts-env python -m pytest pipeline/safe_greedy/tests -q

# 3. play: both shipped models vs the original greedy, 1 seed x both sides each (about 4 min on 4 workers)
GAMES=1 python pipeline/agent/mkplan.py runs/quick/plan.json c:N:s0 c:S:s0
python pipeline/agent/run_games_r1.py --plan runs/quick/plan.json --workers 4 --out-dir runs/quick/games
python pipeline/analysis/analyze_r1.py --games runs/quick/games --out-dir runs/quick/analysis

# 4. data + training in miniature: 200 games of pool Nm, a 2-epoch CPU model, offline metrics
python pipeline/datagen/gen_positions2.py --pool Nm --seed 5000000 --games 200 --p 0.04 \
    --games-per-job 50 --workers 4 --out-dir runs/data/positions/Nm_small
python pipeline/train/train_value2.py --shards 'runs/data/positions/Nm_small/pos_*.npz' \
    --out runs/checkpoints/small_N --epochs 2 --device cpu
python pipeline/train/eval_offline_r1.py --pool Nm=runs/data/positions/Nm_small \
    --models runs/checkpoints/small_N checkpoints/r1_N_s0 --out runs/small_offline.csv --cache runs/cache

# 5. leak test, small version (12 positions x 2 rerandomizations instead of 320 x 5)
python pipeline/tests/test_no_leak.py --positions 12 --rerand 2 --workers 4 --out runs/leak_smoke.json
```

What "passed" means: step 2 prints `26 passed`; step 3 writes 4 games and `runs/quick/analysis/games_summary.md`.
The games are deterministic: seed 7000 replays the round-1 games of `c_N_s0` / `c_S_s0` action for action (same
winners, same lengths). Step 4's shards are bit-identical to the round-1 pool Nm shards of the same seeds. Step 5
prints a summary in which `fair_fail` and `feat_fail` must be 0 and `peek_differs` must be above 0.

Measured from a fresh clone on the old engine `dd93090` (guide, section 10): steps 1 and 2 take seconds, step 3
about 4 minutes, step 4 under 2 minutes, step 5 about 2 minutes. Re-run on the pinned fast engine `544e59a`
(2026-11-26, 4 workers): step 3 takes 12 seconds and its 4 games are identical, action for action, to the stored
round-1 games; step 5 takes 15 seconds with the same result (`fair_fail` 0, `feat_fail` 0, `peek_differs` 10). On
the fast engine one game costs about 8 to 9 CPU-seconds in condition c, 16 to 17 in a, 27 to 29 in b, and about
1 CPU-minute for value player against value player (head to head).

To play a trained model of your own, pass its directory as `--value` to `pipeline/agent/value_agent2.py`, or set
`APPML_CKPT=runs/checkpoints` before `mkplan.py`. Full-scale commands (100,000-game pools, the 5-seed training,
400-game evaluations) are in `pipeline/run_full.sh` and `pipeline/run_round1_train.sh`; round 2's in
`pipeline/run_round2_train.sh`, `pipeline/run_round2_v1f.sh` and `pipeline/run_round2_fast.sh` (plans from
`pipeline/agent/mkplan_r2.py`, games through `pipeline/agent/run_queue.py`), the search player's in
`pipeline/search/run_search.py`.

## Hardware

Round 1 ran on one lab server: 128 CPU cores (games and data generation) and 4 × NVIDIA A100 (training; about
one minute per model). Round 2 used the same server plus two CPU nodes with 20 cores each (games and part of the
second self-play pool; `pipeline/remote/`). The proposal says 4 × A6000; that was wrong.

## Reused code

`third_party/ts-env` (engine) and `third_party/ts-eval` (prior value networks and players) are public, MIT
licensed, and written by Bingyang before this course. The pipeline ports several ts-eval scripts to the fixed
engine; each ported file names its origin in its docstring.
