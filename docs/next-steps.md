# Next steps: open work in priority order

Revised 2026-11-25, after the project was narrowed to one question (README): **how does the generator's strength
carry over, through one step of policy improvement, to the value player, and does repeating the loop keep
improving or saturate?** Packages are ordered by that question:

1. **Main line (the MVP):** the iterated pools and the mechanism hypotheses. These get compute first.
2. **Secondary:** ranking losses (the advisor's suggestion), and an optional model zoo. Only on compute the main
   line does not need.
3. **Outside the MVP:** the hybrid rules + V player. Proposed in the report, not built.
4. **Report and slides.**

Nobody is assigned. Put your name next to a package in the team chat before you start, and open a branch per
package. Readers of the previous version: the old WP numbers are mapped at the end.

## Dates

| Date | What |
|---|---|
| 2026-11-25 | Question fixed; round 2 running |
| **2026-11-28/29** | Experiments close: every main-line table is under `results/`; nothing new is launched after this |
| **2026-12-03** | Presentation |
| **2026-12-07** | Report |

Round 3 (M3) has to fit between the end of round 2 and 11-29; it is the first package to shrink if round 2 runs
late (see M3).

## Shared rules for every package

- Engine `dd93090` (`third_party/ts-env`), fair look-ahead (never `--oracle-peek` for a reported number).
- Held-out split by game (seed % 10 == 0); never train on held-out games.
- **5 training seeds per configuration**, model as the unit, compared with `analysis/analyze_r1.py`'s two-level
  bootstrap. A single-seed comparison is not a result (guide, section 7, which also explains the four meanings of
  "seed").
- Games: 200 game seeds × both sides = 400 per model, seed 7000, salt `a`, `--prune 10 --k 4`. Same game seeds for
  every model, so comparisons are paired. The opponent is stated per package: condition a (`safe_greedy_static`,
  rules none) for round-1-style comparisons, head to head against V_N s0 with `--rules safe` for the iteration.
- Put result tables (md / csv / json) under `results/<package>/`, never game logs or position data.
- Do not quote a number from a run that is still going.

Compute we have: one server with 128 cores (another job is often running; ask before using more than 64) and 4 ×
A100. Costs below are core-hours (CPU) unless marked GPU. Reference points (guide, section 10): one model × 400
games costs about 23 core-hours in condition a and 37 in condition b. A game between two value players with the
safety mask is estimated at about 11 core-minutes (twice condition b; not measured yet), so 400 head-to-head games
cost about 73 core-hours per model.

| Package | Topic | Tier | Status | Depends on | Compute |
|---|---|---|---|---|---|
| M0 | Regenerate the round-1 pools | support | open | — | 35 core-h |
| M1 | Round 2: pool V1, second-generation V, head to head | main | running | — | pool + ~1,100 core-h of games + GPU minutes |
| M2 | Mechanisms: label noise, coverage; data volume (V_Na) | main | running (data volume: answered in round 1) | M0 for re-runs | ~115 to 185 core-h per hypothesis |
| M3 | Round 3: pool V2, V3, saturation | main | planned | M1 | as M1, or less |
| M4 | Offline metrics of every main-line model ("why it is hard to see") | main | open once M1 / M2 models exist | M1, M2 | GPU minutes |
| S1 | Ranking losses (decision sets, then pointwise vs RankNet / ListNet / LambdaRank) | secondary | not started | M0 | ~170 + ~460 core-h |
| S2 | Model zoo | secondary, optional | not planned | M0 | ~700 core-h |
| X1 | Hybrid rules + V | outside the MVP | proposal only | — | none |
| R1 | Report and slides | deliverable | open | all | none |

---

## Main line

### M0. Regenerate the round-1 pools (support)

The position shards are not in the repository (1 to 1.5 GB per pool). Every package that retrains on pool S or Nm
needs them on the machine where it trains.

- **Input:** `pipeline/run_full.sh` blocks `posS` and `posN` (`NPOOL=Nm`). Seeds 5,000,000 to 5,099,999,
  `--p 0.04`.
- **Output:** `runs/data/positions/{S,Nm}/pos_*.npz` plus `S_stats.json`, `Nm_stats.json`.
- **Acceptance:** the stats match `results/round1/{S,Nm}_stats.json` exactly (games, endings, positions).
  Generation is deterministic: the quick-start shards are bit-identical to the round-1 shards for the same seeds.
- **Compute:** about 11 (S) + 22 (Nm) core-hours; 1 to 2 hours wall on 24 workers.

### M1. Round 2: the iterated pool V1 and the second-generation V (running)

Tests the **Iteration** hypothesis: does a better generator, now a value player, again give a better V?

- **Input:** V_N s0 with `--rules safe` (round 1's best setup: 95.2% against SafeGreedy in b) as the generator,
  playing itself; pool Nm for the mixed and control configurations.
- **Work (running):** (1) generate pool V1 from V_N s0 + mask self-play; (2) train three second-generation
  configurations, 5 seeds each: on pool V1 only; on Nm + V1; and on a random subset of Nm with as many positions as
  V1 (the control, which separates "new data" from "less data"); (3) play each model head to head against V_N s0
  with the safety mask, 200 game seeds × both sides. Head to head is the main measure because SafeGreedy is nearly
  beaten (b is 93 to 96% per model); condition b against SafeGreedy is a secondary column if time allows.
- **Open for a teammate:** the analysis and figures once the games finish. Head-to-head groups run through
  `run_games_r1.py` with `opponent: value:<model>` and `opponent_rules: safe` (write the plan entry by hand;
  `mkplan.py`'s `f` spec uses rules none). The per-group tables of `analyze_r1.py` work for these groups; the
  configuration comparison is against 50% (the score a copy of the generator would expect) and between the three
  configurations.
- **Output:** `results/round2/`: pool V1 statistics (games, endings, mean final turn, positions; same fields as
  `Nm_stats.json`), per-model head-to-head scores, configuration means with two-level bootstrap intervals,
  cause-of-end tables.
- **Acceptance:** every model has 400 head-to-head games on the same game seeds; each configuration is compared
  with 50% and with the control, with 95% intervals. The conclusion is one of: "continues" (interval above 50% and
  above the control), "no gain" (interval covers 50%), or "regression", stated with the interval.
- **Compute:** pool V1: about 11 core-minutes per self-play game (estimate), so N games cost about N × 0.18
  core-hours; the size is set by the running job and will be stated with the results. Training: GPU minutes per
  model. Games: 15 models × 73 ≈ 1,100 core-hours (about 9 hours on 120 workers).

### M2. Mechanism hypotheses: why pool S makes a weaker V (running)

Round 1 shows that the generator matters and has already answered the control: the gap is not a data-volume
effect (below). It also shows where the gap appears in the games: in condition a about 13 of the 15.5 points are
fewer self-inflicted immediate losses (42.8% → 29.8% of games), and with the safety mask (b) V_N is still 9.7
points ahead (README, conclusion 3). Two mechanisms remain open:

| Hypothesis | Intervention | Prediction if it holds |
|---|---|---|
| Label noise | train on pool S without the games that end in a self-inflicted loss (63.1% of pool S, almost all DEFCON 1) | much of the V_N − V_S gap closes |
| Coverage | train on pool Nm positions from turns 1 to 4 only (pool S: mean final turn 4.5, 64.5% of positions in turns 1 to 3) | V_N loses much of its advantage |
| Data volume (control, **done in round 1**) | V_Na: Nm subsampled to pool S's 1.65 M positions (round-1 group d, `run_round1_train.sh`) | V_Na stays close to V_N. Held: V_Na 66.3 ± 1.9, V_Na − V_S = +13.1 (7.9 .. 18.0), V_Na − V_N = −2.4 (−6.2 .. 1.3, not significant); volume explains at most about 6 points |

- **Input:** M0 shards (or the existing ones on the lab server); `train_value2.py` (`--train-frac` for size
  matching; the turn and ending filters are not in this repository's `train_value2.py` yet); the per-game endings
  in each shard's `.games.jsonl` and the turn column of `meta` (guide, section 6).
- **Work:** 5 seeds per intervention; condition a first, condition b if time allows. Both interventions also shrink
  the training set, so each needs a size reference: a random subset of the same pool with the same number of
  positions (or, for coverage, V_Na).
- **Output:** `results/m2/`: per-model scores, comparisons with V_S, V_N and the size reference (two-level
  bootstrap), the offline metrics of the new models (feeds M4).
- **Acceptance:** 5 seeds × 400 games per configuration on the round-1 game seeds; for each hypothesis one
  sentence saying whether the prediction held, with the interval. A null result is a result.
- **Compute:** training GPU minutes; games 5 × 23 ≈ 115 core-hours per configuration in condition a, plus 5 × 37
  ≈ 185 in b.

### M3. Round 3: pool V2, V3, saturation (planned)

The second iteration step. Two points of improvement cannot tell "keeps improving" from "saturates"; three can
give a direction.

- **Input:** M1's results. The generator is a second-generation model with the safety mask; which configuration
  and seed is chosen when M1 is in, and the choice is stated in the report.
- **Work:** generate pool V2 by self-play as in M1; train V3 (the M1 configuration that won, 5 seeds); play V3
  head to head against the pool-V2 generator, and the pool-V2 generator against V_N s0 if not already done in M1.
- **Output:** `results/round3/`, same tables as M1; one figure of the score against the previous generation for
  V_N → V2 → V3.
- **Acceptance:** as M1. If round 2 finishes too late for 5 seeds by 11-29, run fewer seeds and label the result as
  a pilot in the report; do not mix it with the 5-seed results.
- **Compute:** as M1 for one configuration: pool plus 5 × 73 ≈ 370 core-hours of games.

### M4. Offline metrics of the main-line models: why the problem is hard to see

Round 1 found that V_S looks healthy on its own held-out games (AUC 0.736 to 0.738, ECE 0.014 to 0.017) and
plays worst. Across the four round-1 recipes (V_N, N_sub, V_Na, V_S), AUC, log-loss and Brier on pool-Nm held-out
positions rank the recipes correctly, while the same metrics on pool-S held-out positions rank them backwards
(log-loss) or not at all (AUC). Inside a recipe no offline metric predicts playing strength (20 models, smallest
permutation p = 0.06). M4 checks whether that still holds for the round-2 and round-3 models, and which held-out
pool ranks them correctly.

- **Input:** all M1 to M3 checkpoints and the round-1 ones; `train/eval_offline_r1.py`; the held-out games of
  pools S, Nm, V1 (and V2).
- **Work:** offline metrics of every model on every held-out pool (overall and by turn band); table next to the
  win rates; within-configuration and across-configuration Spearman as in round 1 (`analyze_r1.py`, Q1 block).
- **Output:** `results/m4/`: model × held-out pool × metric table with the playing scores; one AUC vs score
  scatter.
- **Acceptance:** every main-line model appears; the report paragraph says, with numbers, whether a model trained
  on a weaker generator's pool still looks as good offline as one from a stronger generator.
- **Compute:** minutes on one GPU.

---

## Secondary

### S1. Ranking losses vs pointwise BCE (the advisor's suggestion)

The value player only ever compares sibling options of one decision. BCE trains V to tell games apart; a ranking
loss trains it to order siblings. Does that make a stronger player at similar AUC? This answers the advisor's
"time permitting, considering another ranking based approach will be nice". It is not part of the core question.

- **Input:** decision sets with sibling options: `pipeline/datagen/gen_decisions2.py` (written, dry-run tested,
  never run at full size), `run_full.sh decisions` and `replay`. It scores every option with the 10 round-1 models:
  two are in `checkpoints/`, the other eight come from M0 + `run_round1_train.sh main`, or ask for the files.
  Outcome labels exist only for the option actually played, so the targets come from a teacher: the option values
  of V_N (all 5 seeds averaged). State the teacher in the report.
- **Work:** (1) sibling train / validation sets from pools S and Nm, and the replay gate; (2) four students with the same
  network and data, changing only the loss: pointwise (MSE or BCE to the teacher's value), pairwise (RankNet on
  all sibling pairs), listwise (ListNet, softmax cross-entropy over siblings), LambdaRank (optional). Save with
  `common.save_mlp`. 5 seeds each; condition a.
- **Output:** `results/s1/`: offline table, win rates, each loss against pointwise with the two-level bootstrap.
- **Acceptance:** the replay gate (`check_replay2.py`) passes on a 5% sample; 3 or 4 losses × 5 seeds × 400 games
  on the same game seeds; one paragraph on whether the ranking losses move AUC and win rate in the same direction.
  If it cannot finish by 11-29, it is reported as not done, or as a labelled pilot.
- **Compute:** decision sets about 16 (S) + 48 (Nm) core-hours, plus about 100 for an on-policy test set
  (optional). Training GPU minutes. Games 20 × 23 ≈ 460 core-hours (3 losses: about 350). Start only when the main
  line does not need the cores.

### S2. Model zoo (optional)

The proposal's zoo (logistic regression, LightGBM, MLP sizes, ensemble, training size) was the old Q1 study. The
point it was meant to make is now carried by M4 on the main-line models, so the zoo runs only if cores are idle.

- **Input:** M0 shards; `common.py` already loads MLPs, ensembles, LightGBM, sklearn and linear models.
- **Work / output / acceptance:** as in the previous version of this file: 12 to 20 value functions on pool Nm,
  offline metrics on both held-out pools, condition a, `results/s2/` with Spearman of each metric with win rate.
- **Compute:** games 20 × 23 ≈ 460 core-hours, plus about 240 for extra seeds.

---

## Outside the MVP

### X1. Hybrid player: rules + V (proposal only)

Condition b already is one hybrid (safety mask + V) and adds 26 to 32 points over condition a (configuration
means: V_N 68.8 → 94.9, V_S 53.2 → 85.2). Finding which rules carry that, and whether rules are worth more than
better data, is an optimisation of the player, not part of the question about generators. The report proposes it
as future work and describes the design: split `--rules safe` into its parts ((i) scoring-card rule, (ii) static
SafeGreedy mask, (iii) look-ahead lethal mask) and evaluate each alone, with `none` and `safe` reproducing round 1
bit for bit. No runs are planned; the round-1 a / b numbers are the only evidence quoted.

---

## Report and slides

### R1. Report and slides

- **Input:** README, the guide, `results/`. The proposal and the project intro for background.
- **Slides for 2026-12-03** (10 to 12 minutes): the loop and the question; round-1 evidence for Transfer
  (including V_S vs V_N head to head); not data volume (V_Na); where the gap comes from; V beats its generator; seed spread as a symptom; why offline metrics hide it; measurement (why SafeGreedy, then
  head to head); round 2 (and 3) for Iteration; mechanisms; limitations; proposed optimisations (hybrid, ranking
  losses if not done).
- **Report for 2026-12-07** (course template), same structure.
- **Figures:** a / b / c bars with model dots (5 per configuration), with V_Na next to a; seed sd against game
  noise per configuration; the a / b ending decomposition (`results/round1/endings.md`); the V_S vs V_N head-to-head
  scores (f); AUC vs score scatter; head-to-head score per generation (V_N → V2 → V3) with intervals; mechanism bars against
  their size references.
- **Must state:** engine `dd93090` and what the rules fix changed; that older numbers (proposal, ts-eval) are on
  the old engine; fair look-ahead and the leak test; 5 training seeds and the two-level bootstrap, and the four
  meanings of "seed"; that the framing was settled after round 1, that the steps of the loop were not varied
  together, and that generator strength has only two to three points; that the value player prunes and completes
  with SafeGreedy; reused code (ts-env, ts-eval, MIT, written before the course); hardware (128 cores, 4 × A100).
- **Acceptance:** every number in the slides and report traces to a file under `results/`.
- **Advisor's question on LLM post-training** ("will you be exploring that aspect much?"): not decided yet. The
  draft answer is that this project studies value functions and the data that trains them, LLM post-training
  stays with ts-eval (old engine), and the ranking losses (S1) are our take on the suggested ranking-based
  approach. Agree on the answer as a team before the presentation.

---

## Old package numbers

| Old | Topic | Now |
|---|---|---|
| WP0 | Regenerate the two training pools | M0 (support) |
| WP1 | Ranking losses (Q4) | S1, secondary |
| WP2 | Hybrid rules + V (Q5) | X1, outside the MVP, proposal only |
| WP3 | Model zoo and the offline-metric study (Q1) | M4 for the main-line models; the zoo itself is S2, optional |
| WP4 | Decision sets and decision-level metrics | first step of S1 |
| WP5 | On-policy data, round 2 | replaced by M1 (self-play of the value player instead of games against SafeGreedy) |
| WP6 | V vs V and opponent dependence (Q2) | round 1 played V_S vs V_N head to head (f, done); head to head is M1's main measure; the opponent question is the measurement section of the README; no round-robin planned |
| WP7 | Report and slides | R1 |
