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

> **Engine.** Everything here needs ts-env commit **`dd93090`** (main after the rules fix of 2026-11-25). The
> submodule `third_party/ts-env` is pinned to exactly that commit. Older results in `docs/project-intro.md` and the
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
| **Transfer** | a stronger generator gives a stronger value player | pool S (greedy) vs pool Nm (SafeGreedy), round 1 | supported in all three conditions and head to head (below) |
| **Iteration** | the improvement continues for at least one more round; the alternative is saturation | pool V1 → second-generation V, then pool V2 → V3 | round 2 running; round 3 planned |
| **Label noise** (mechanism) | suicide endings make pool S's labels noisy; removing those games recovers much of the gap | V trained on pool S without suicide-ended games | running |
| **Coverage** (mechanism) | pool S's games are short and cover few later positions; restricting Nm to early turns loses much of its advantage | V trained on pool Nm positions from turns 1 to 4 only | running |
| **Data volume** (control) | the gap is not just Nm's larger number of positions | V_Na: pool Nm subsampled to pool S's number of positions | **answered in round 1**: largely ruled out; volume explains at most about 6 of the 15.5 points (conclusion 2) |

## Status on 2026-11-25

| Part | Status |
|---|---|
| Pipeline on the fixed engine: data generation, training, fair value player, leak test, analysis | done |
| Round 1: two generators, 5 training seeds each, three evaluation conditions | **done** (results below) |
| Round 1: d (V_Na, data volume) and f (V_S vs V_N head to head) | **done** (results below) |
| Round 1: e (variance decomposition) | stopped after 5 of 13 groups; one partial conclusion (below) |
| Why the problem is hard to see: offline metrics of the round-1 models | done (below) |
| Measurement validity: which opponent to evaluate against | done (below) |
| Round 2: pool V1 from V_N s0 + safety mask, second-generation V, head to head | running; do not quote |
| Round 2: label-noise and coverage hypotheses | running; do not quote |
| Round 3: pool V2, V3 (saturation) | planned after round 2 |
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

Round 2 is running; its code and results are not in this repository yet.

## Limitations

- **The framing came after the data.** Round 1 was designed around the old questions Q1 to Q3; the Transfer
  hypothesis was named after seeing its results. The Iteration and mechanism hypotheses are stated before their
  results.
- **No cross experiments between the steps of the loop.** Every V is played by the same player (`--prune 10 --k 4`)
  with the same network recipe; we have not varied the look-ahead or the model together with the generator.
- **Two to three points of generator strength.** Greedy and SafeGreedy now, V_N s0 + mask after round 2. That is a
  direction, not a curve.
- **The pools differ in more than strength.** Pool S games are shorter (mean final turn 4.5 vs 7.5) and end
  differently; the label-noise and coverage hypotheses exist to separate these.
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
| `pipeline/` | All code of round 1 (see the file map in the guide) |
| `checkpoints/r1_N_s0`, `checkpoints/r1_S_s0` | Two round-1 value networks (7.4 MB each), seed 0 of each pool |
| `results/round1/` | Round-1 result tables (md / csv / json) |
| `third_party/ts-env` | Game engine, pinned at `dd93090` |
| `third_party/ts-eval` | Prior project (oracles, V2, LLM training); pinned at the pre-fix engine, reference only |
| `runs/` | Your local outputs (git-ignored) |

## Quick start

Tested on Linux with Python 3.12, numpy 2.3 and torch 2.13 (a CPU build of torch is enough for everything except
full-size training). The engine itself only needs numpy.

```bash
git clone git@github.com:bingyang1132/APPML-project-2026.git
cd APPML-project-2026
git submodule update --init third_party/ts-env       # the engine at dd93090; ts-eval is not needed
git -C third_party/ts-env log -1 --format=%h         # must print dd93090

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

Measured from a fresh clone: steps 1 and 2 take seconds, step 3 about 4 minutes, step 4 under 2 minutes, step 5
about 2 minutes (guide, section 10). Condition c is the cheapest
to play (about 1 CPU-minute per game); a and b take 3 to 6 CPU-minutes per game.

To play a trained model of your own, pass its directory as `--value` to `pipeline/agent/value_agent2.py`, or set
`APPML_CKPT=runs/checkpoints` before `mkplan.py`. Full-scale commands (100,000-game pools, the 5-seed training,
400-game evaluations) are in `pipeline/run_full.sh` and `pipeline/run_round1_train.sh`.

## Hardware

Round 1 ran on one lab server: 128 CPU cores (games and data generation) and 4 × NVIDIA A100 (training; about
one minute per model). The proposal says 4 × A6000; that was wrong.

## Reused code

`third_party/ts-env` (engine) and `third_party/ts-eval` (prior value networks and players) are public, MIT
licensed, and written by Bingyang before this course. The pipeline ports several ts-eval scripts to the fixed
engine; each ported file names its origin in its docstring.
