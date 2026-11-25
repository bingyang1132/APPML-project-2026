# Next steps: open work as claimable packages

Written 2026-11-25. Presentation **2026-12-03**, report **2026-12-07**. Each package below can be taken by one
person without waiting for another, except where "Depends on" says otherwise. Nobody is assigned yet: put your
name next to a package in the team chat before you start, and open a branch per package.

Shared rules for every package:

- Engine `dd93090` (`third_party/ts-env`), fair look-ahead (never `--oracle-peek` for a reported number).
- Held-out split by game (seed % 10 == 0); never train on held-out games.
- **5 training seeds per configuration**, model as the unit, compared with `analysis/analyze_r1.py`'s two-level
  bootstrap. A single-seed comparison is not a result (guide, section 7).
- Games: 200 seeds × both sides = 400 per model, seed 7000, salt `a`, `--prune 10 --k 4`, opponent
  `safe_greedy_static` (condition a) unless the package says otherwise. Same seeds for every model, so
  comparisons are paired.
- Put result tables (md / csv / json) under `results/<package>/`, never game logs or position data.

Compute we have: one server with 128 cores (another job is often running; ask before using more than 64) and 4 ×
A100. Costs below are core-hours (CPU) unless marked GPU. Reference: one model × 400 games in condition a is
about 23 core-hours (guide, section 10).

| Package | Topic | Depends on | Compute | For the report |
|---|---|---|---|---|
| WP0 | Regenerate the two training pools | — | 35 core-h | needed by WP2, WP3, WP4 |
| WP1 | Pairwise / listwise ranking losses (Q4) | WP0, WP4a | GPU hours + ~460 core-h | core result (advisor) |
| WP2 | Hybrid rules + V (Q5) | — | ~450 core-h first pass | core result |
| WP3 | Model zoo and the offline-metric study (Q1) | WP0 | GPU minutes + ~700 core-h | core result |
| WP4 | Decision sets with sibling options; decision-level metrics | — | ~170 core-h | needed by WP1, WP3 |
| WP5 | On-policy data, round 2 | — | ~60 core-h + training + games | extension of Q3 |
| WP6 | V vs V and opponent dependence (Q2) | — | ~120 core-h (5 pairings) | Q2 |
| WP7 | Report and slides | results of the others | none | deliverable |

---

## WP0. Regenerate the two training pools

The position shards are not in the repository (1 to 1.5 GB per pool). Everything that trains needs them.

- **Input:** `pipeline/run_full.sh` blocks `posS` and `posN` (`NPOOL=Nm`). Seeds 5,000,000 to 5,099,999,
  `--p 0.04`.
- **Output:** `runs/data/positions/{S,Nm}/pos_*.npz` plus `S_stats.json`, `Nm_stats.json`.
- **Acceptance:** the stats match `results/round1/{S,Nm}_stats.json` exactly (games, endings, positions). Generation
  is deterministic: the quick-start shards are bit-identical to the round-1 shards for the same seeds.
- **Compute:** about 11 (S) + 22 (Nm) core-hours; 1 to 2 hours wall on 24 workers.

## WP1. Ranking losses vs pointwise BCE (Q4)

The value player only ever compares sibling options of one decision. BCE trains V to tell games apart; a ranking
loss trains it to order siblings. Does that make a stronger player at similar AUC?

- **Input:** sibling training data from WP4a (for each decision: the after-state features of every evaluated
  option, and a target per option). Outcome labels exist only for the option actually played, so the targets
  come from a teacher: the option values of a round-1 model (start with V_N, all 5 seeds averaged) or, better,
  rollout-based values if time allows. State the teacher in the report.
- **Work:** train four students with the same network and data, changing only the loss:
  pointwise (MSE or BCE to the teacher's value), pairwise (RankNet on all sibling pairs), listwise (ListNet,
  softmax cross-entropy over siblings), LambdaRank (RankNet weighted by the change in NDCG; optional). Save with
  `common.save_mlp` so every tool loads them. 5 seeds each.
- **Output:** `results/wp1/`: offline table (held-out AUC on positions, plus the WP4 decision-level metrics),
  win rates in condition a, comparison of each loss against pointwise with the two-level bootstrap.
- **Acceptance:** 4 losses × 5 seeds × 400 games, all on the same seeds; a table with differences and 95%
  intervals; one paragraph on whether the ranking losses change AUC and win rate in the same direction.
- **Compute:** training is small (GPU minutes per model). Games: 20 models × 23 core-hours ≈ 460 core-hours (about
  8 hours on 64 workers). With 3 losses instead of 4: about 350.

## WP2. Hybrid player: rules + V (Q5)

Condition b already is one hybrid (safety mask + V) and adds 26 to 32 points over condition a (configuration means). Q5 asks which rules
carry that, and whether rules are worth more than better data.

- **Input:** `ValueGreedyAgent2` (`allowed()`, `choice_pool()`); the 10 round-1 models (two are in
  `checkpoints/`; the others after WP0 + `run_round1_train.sh main`, or ask for the files).
- **Work:** split `--rules safe` into its parts and add each alone: (i) scoring-card rule only, (ii) static
  SafeGreedy mask only, (iii) look-ahead lethal mask only, (iv) all (= b). Optionally the old ts-eval rules
  (`--rules legacy`) for comparison. Add the options to `RULES` without changing what `none` and `safe` do.
- **Output:** `results/wp2/`: win rate per rule set for V_S and V_N (5 seeds each), cause-of-loss tables.
- **Acceptance:** `none` and `safe` reproduce round 1 exactly on the same seeds (bit-identical games); each new
  rule set evaluated on 10 models × 400 games.
- **Compute:** 400 games cost 23 (no look-ahead mask) to 37 (with it) core-hours per model; 3 new rule sets × 2
  configurations × 5 seeds = 30 models ≈ 700 to 1,100 core-hours. First pass with seeds 0 and 1 only (12 models,
  ≈ 300 to 450 core-hours), then decide.

## WP3. Model zoo and the offline-metric study (Q1)

Ten models from one recipe cannot say whether AUC predicts strength. The proposal's zoo does.

- **Input:** WP0 shards; `common.py` already loads MLPs, ensembles, LightGBM, sklearn and linear models.
- **Work:** train 12 to 20 value functions on pool Nm varying one factor at a time: logistic regression (153
  global features; all 3,081), LightGBM, MLP in 3 sizes, an ensemble of the 5 V_N seeds, training size (3K,
  10K, 30K, 100K games with `--train-games`). Compute offline metrics with `train/eval_offline_r1.py` on both
  held-out pools (plus WP4's decision-level metrics if ready). Play condition a.
- **Output:** `results/wp3/`: one table (model × metrics × win rate), Spearman of each metric with win rate
  across the zoo and within families, scatter plots.
- **Acceptance:** at least 12 models with 400 games each; correlations with bootstrap intervals; the models that
  score well offline and play badly are named and inspected (cause-of-loss table).
- **Compute:** training minutes each (LightGBM on CPU: about an hour). Games: 20 × 23 ≈ 460 core-hours; with 2
  seeds for the cheapest families add about 240.

## WP4. Decision sets and decision-level metrics

Needed for WP1 (training data) and for the "within-decision" metrics of WP3.

- **Input:** `pipeline/datagen/gen_decisions2.py` (written, dry-run tested, never run at full size);
  `run_full.sh decisions` and `replay`. It plays its own games (no shards needed) but scores every option with the
  10 round-1 models: two are in `checkpoints/`, the other eight come from WP0 + `run_round1_train.sh main`.
- **Work:** (a) sibling train / validation sets from pools S and Nm; (b) a decision test set from held-out
  scripted games and from on-policy games of a value player. Then implement metrics in a small module: top-1
  agreement with a reference player, pairwise sibling accuracy, NDCG of the option ranking, and a
  stakes-weighted version (weight = spread of sibling values).
- **Output:** `runs/data/decisions/*.npz` (not committed) and `pipeline/metrics/decision_metrics.py` with tests;
  `results/wp4/` with the metrics of the 10 round-1 models.
- **Acceptance:** the replay gate (`check_replay2.py`) passes on a 5% sample; metrics reproduce on two runs; the
  metric module has a unit test on a hand-made decision.
- **Compute:** extrapolated from the dry runs: sibling sets about 16 (S) + 48 (Nm) core-hours for 11,600 games
  each, the on-policy test set about 100 core-hours (2,000 value-player games); about 170 core-hours in all.

## WP5. On-policy data, round 2

The training pools contain only scripted players. A value player reaches positions they never do.

- **Input:** `run_full.sh onpolicy` (value player vs SafeGreedy, positions recorded on both sides).
- **Work:** generate 2,000 or more on-policy games with V_N s0 (and optionally V_S s0), measure the round-1
  models' AUC on them (is the gap between V_S and V_N visible there?), then train V_N2 on pool Nm + on-policy
  positions, 5 seeds, and play condition a.
- **Output:** `results/wp5/`: on-policy offline metrics of the round-1 models; win rate of V_N2 vs V_N.
- **Acceptance:** on-policy shards pass the position replay gate; V_N2 vs V_N with two-level bootstrap.
- **Compute:** on-policy games are value-player games: about 3.5 core-minutes each, 2,000 games ≈ 120
  core-hours (run with `--rules safe` and they cost more). Then 5 × 23 core-hours of evaluation.

## WP6. V vs V, and opponent dependence (Q2)

Round 1 found that the ranking of seeds changes between opponents. Group f (V_S vs V_N head to head) is running
now; this package finishes the Q2 analysis.

- **Input:** round-1 group f when it finishes (`run_games_r1.py` with `opponent: value:<model>`, plan spec
  `f:S_s0:N_s0`); `analysis/analyze_r1.py`.
- **Work:** a small round-robin among the 10 models (or 5 + 5 across configurations) in addition to the two
  scripted opponents; Bradley-Terry or Elo ratings; Spearman between rating orders.
- **Output:** `results/wp6/`: pairwise score matrix, ratings with intervals, rank correlations across opponents.
- **Acceptance:** each pairing at least 100 seeds × both sides, same seeds across pairings.
- **Compute:** V vs V games run two value players: about 7 core-minutes per game; 25 cross pairings × 200 games ≈
  580 core-hours, so start with 5 pairings (≈ 120).

## WP7. Report and slides

- **Input:** README, this guide, `results/`. The proposal and the project intro for background.
- **Work:** slides for 2026-12-03 (10 to 12 minutes: question, setup, the three round-1 findings, Q4 / Q5 status)
  and the report for 2026-12-07 (course template). Figures: a/b/c bars with model dots (5 per configuration);
  AUC vs win rate scatter; rank-agreement plot for Q2.
- **Must state:** engine `dd93090` and what the rules fix changed; that older numbers (proposal, ts-eval) are on
  the old engine; fair look-ahead and the leak test; 5 seeds and the two-level bootstrap; reused code (ts-env,
  ts-eval, MIT, written before the course); hardware (128 cores, 4 × A100).
- **Acceptance:** every number in the slides and report traces to a file under `results/`.
- **Advisor's question on LLM post-training** ("will you be exploring that aspect much?"): not decided yet. No
  package covers it; the draft answer is that this project studies value functions, LLM post-training stays with
  ts-eval (old engine), and Q4 is our take on the suggested ranking-based approach. Agree on the answer as a team
  before the presentation.
