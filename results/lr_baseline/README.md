# Logistic-regression baseline: offline metrics and online win percentage

First model of the "different learning sets and regularization" study: a plain logistic regression V(s) = P(win | position)
on the 3,081-dimensional observation, trained on a small pool-Nm sample, then played as a value-greedy player.
Run on 2026-11-25/26 by Nicholas Watanabe on a laptop (12 logical cores, 7.7 GB RAM, no GPU), engine ts-env `dd93090`.

## Headline

| | Result |
|---|---|
| Offline, held-out AUC / log-loss / Brier / ECE | **0.846 / 0.478 / 0.160 / 0.014** (19,482 positions from the roughly 600 held-out games) |
| Online, vs SafeGreedy (condition a, main yardstick) | **73.5%** score, 95% CI 67.5 to 79.5 (200 games: 147 W, 0 D, 53 L) |
| Online, vs original greedy (condition c) | 99.5%, CI 98.5 to 100 (199 W, 1 L). Weak yardstick: greedy kills itself with DEFCON 1 in 134 of 200 games |

Score = win 1, draw 0.5, loss 0 (the repo's "win rate"). Both sides are played for every game seed, so 100 seeds = 200 games.
The CI is a bootstrap over the 100 game seeds (2,000 resamples). It covers game noise only, not training-seed or data-set variation:
**this is one model, one seed, one data sample.**

## The model and how it was made

| Item | Value |
|---|---|
| Model | logistic regression = `train_value2.py --depth 0` (one linear layer on standardized inputs, BCE loss on the game result) |
| Optimizer | AdamW, lr 1e-3 OneCycle, batch 2,048, **weight decay 1e-3**, 3 epochs, best epoch by held-out log-loss (epoch 3 was best, so it may be under-trained) |
| Seeds | subset / init / order all 0 |
| Training data | pool **Nm** (SafeGreedy family seat mix), game seeds 5,000,000 to 5,005,999: 6,000 games, 203,924 positions including terminal ones |
| Train / held-out | held-out = game seed % 10 == 0 (never trained on). Train 172,442 positions from 5,395 games; held-out 19,482 positions |
| Why only 6,000 games | the full 100,000-game pool is about 36 GB as float32; this machine has 7.7 GB RAM. Full pool Nm has 2.9 M training positions, this sample has 6% of that |
| Checkpoint | `checkpoints/lr_Nm6k_wd1e-3_s0/` (44 KB; load with `pipeline/common.py: load_model('lr_Nm6k_wd1e-3_s0')`) |

Pool statistics (`pool_Nm_6k_stats.json`): mean final turn 7.46, 0 aborted games; games end by victory points 3,028, final scoring 1,867,
held scoring card 478, Wargames 388, DEFCON 169, Europe control 36, draw 34.

## Offline metrics in detail

All on the same 19,482 held-out positions of pool Nm. `r1_N_s0` is the round-1 MLP (512 x 2, full pool Nm), shown for scale. Its
held-out set is the same games, because pool generation is deterministic from the seeds.

| Metric | Logistic regression | Round-1 MLP `r1_N_s0` |
|---|---|---|
| AUC | 0.8463 | 0.9032 |
| Log-loss | 0.4779 | 0.3846 |
| Brier | 0.1601 | 0.1273 |
| ECE (15 bins) | 0.0141 | 0.0142 |
| AUC, turns 1-3 (8,216 pos.) | 0.8191 | 0.8628 |
| AUC, turns 4-7 (7,678 pos.) | 0.8777 | 0.9203 |
| AUC, turns 8-10 (3,588 pos.) | 0.8393 | 0.9412 |
| ECE, turns 1-3 / 4-7 / 8-10 | 0.025 / 0.027 / 0.042 | 0.022 / 0.016 / 0.030 |

Full table with log-loss, Brier and ECE per turn band: `offline_metrics.csv`. Per-epoch training curve: `training_report.json`
(held-out AUC 0.842, 0.846, 0.846 and train log-loss 0.580, 0.463, 0.453 over the 3 epochs).

## Online results in detail

Value-greedy player (`--prune 10 --k 4`, fair look-ahead, no safety mask, `rules none`), game seeds 7000 to 7099, both sides.

| | vs SafeGreedy (a) | vs greedy (c) |
|---|---|---|
| Score | 73.5% (67.5 to 79.5) | 99.5% (98.5 to 100) |
| Score as USSR / USA | 76.0 / 71.0 | 100.0 / 99.0 |
| Wins / draws / losses | 147 / 0 / 53 | 199 / 0 / 1 |
| Games the model lost by its own move (DEFCON 1, Cuban Missile Crisis, held scoring card) | 45 | 1 |
| Games the opponent lost by its own move | 18 | 134 |
| Mean final turn | 6.3 | 3.5 |
| How games ended | VP 112, DEFCON 47, final scoring 20, held scoring card 16, Wargames 4, Europe 1 | DEFCON 134, VP 65, held scoring card 1 |

45 of the model's 53 losses against SafeGreedy are self-inflicted immediate losses. This is the same weakness the round-1 docs describe for
models without the safety mask. Per-game rows: `online_games.csv`.

## How this compares with round 1 (read with care)

Round-1 MLP trained on the full pool, condition a vs SafeGreedy: V_N s0 scored 68.5% on 400 games; the 5-seed V_N mean was 68.8 (sd 2.4); V_S
mean 53.2. The logistic regression's 73.5% (CI 67.5 to 79.5, 200 games, one seed) is therefore **not clearly different from the MLP**, although its offline
metrics are clearly worse (AUC 0.846 vs 0.903). That is the offline-vs-online gap the project studies. It is one data point. The comparison is not
paired exactly (200 vs 400 games per model, game seeds 7000 to 7099 are the first half of the round-1 seeds). Do not call the logistic model "better".

## Data-quality notes (what happened during the run)

- The first condition-a run lost 33 games to the **laptop going to sleep**. The games' wall-clock cap (3,600 s) expired while the machine was suspended
  and they were marked `aborted`. Aborted games count as losses in some analyses, so those 33 rows were deleted and all of them were replayed with sleep
  prevented and `--max-seconds 14400`. The final files have 0 aborted and 0 error games. Because games are deterministic given the seed, the replays
  are the games that should have been played.
- Condition c had no such problem.
- A game takes about 1 CPU-minute in condition c and about 3.5 CPU-minutes in condition a. 200 games of condition a take about 1 hour on 11 workers.

## Files in this folder

| File | What |
|---|---|
| `README.md` | this file |
| `online_summary.json` | all online numbers above, machine-readable |
| `online_games.csv` | one row per game (condition, seed, side, winner, score, how it ended, ...) |
| `offline_metrics.csv` | offline metrics of this model and `r1_N_s0`, overall and per turn band |
| `training_report.json` | per-epoch held-out metrics and training set sizes |
| `pool_Nm_6k_stats.json` | statistics of the 6,000-game training sample |
| `summarize_lr_baseline.py` | rebuilds the five data files above from `runs/` |
| `../../checkpoints/lr_Nm6k_wd1e-3_s0/` | the trained model |

Not included (too large, git-ignored under `runs/`): the position shards (90 MB), the raw game logs with full action histories.

## Reproduce

```bash
export TS_ENV_DIR=$PWD/third_party/ts-env
python pipeline/datagen/gen_positions2.py --pool Nm --seed 5000000 --games 6000 --p 0.04 --games-per-job 100 \
    --workers 11 --no-history --out-dir runs/data/positions/Nm_6k
python pipeline/train/train_value2.py --shards 'runs/data/positions/Nm_6k/pos_*.npz' \
    --out runs/checkpoints/lr_Nm6k_wd1e-3_s0 --depth 0 --epochs 3 --wd 1e-3 --seed 0 --device cpu
python pipeline/train/eval_offline_r1.py --pool Nm=runs/data/positions/Nm_6k \
    --models runs/checkpoints/lr_Nm6k_wd1e-3_s0 checkpoints/r1_N_s0 --out runs/offline_lr.csv --cache runs/cache
# plan: two groups (conditions a and c), "games": 100, "seed": 7000, "rules": "none", opponents safe_greedy_static / greedy
python pipeline/agent/run_games_r1.py --plan runs/plan_lr.json --workers 11 --out-dir runs/games/lr_Nm6k_wd1e-3_s0 --max-seconds 14400
python results/lr_baseline/summarize_lr_baseline.py
```

On Windows use a Python that has torch (here `Python313`), and keep the machine awake during the game runs.
