# Same AUC, Different Player (APPML 2026 course project)

We train value functions V(s) = P(win | position) for the board game Twilight Struggle, turn each one into a
player by one-step look-ahead, and ask how well offline metrics (AUC, log-loss, calibration) predict how strongly
that player actually plays.

**Status on 2026-11-25: round 1 is done on the rules-fixed engine.** The pipeline (data generation, training,
fair value-greedy player, leak test, analysis) runs end to end, and the first results already answer part of Q1
to Q3. Q4 (ranking losses) and Q5 (hybrid rules + V) are not started. The open work is split into claimable
packages in [`docs/next-steps.md`](docs/next-steps.md).

> **Engine.** Everything here needs ts-env commit **`dd93090`** (main after the rules fix of 2026-11-25). The
> submodule `third_party/ts-env` is pinned to exactly that commit. Older results in `docs/project-intro.md` and the
> proposal were produced on the pre-fix engine (`6791b34`, tag `pre-rules-fix-6791b34`) and are not comparable
> with the numbers below. The pipeline refuses to run on an engine that does not contain `dd93090`.

## Questions

| # | Question | Status |
|---|---|---|
| Q1 | Do offline metrics (AUC, log-loss, ECE, Brier) predict playing strength? | first answer (below); zoo still to build |
| Q2 | Does the ranking of models depend on the opponent? | first answer (below) |
| Q3 | Does the opponent pool that generated the training data matter? | answered for two pools (below) |
| Q4 | Pointwise (BCE) vs pairwise (RankNet), listwise (ListNet), LambdaRank | not started |
| Q5 | Hybrid player: hand-written rules + V | not started |

Q4 answers the advisor's feedback on the proposal ("time permitting, considering another ranking based approach
will be nice").

## Round-1 results

Two training pools, each 100,000 generated games: **pool S** (the original greedy family; 62% of its games end
by a player triggering DEFCON 1 on itself) and **pool Nm** (the same seat mix with every greedy replaced by
SafeGreedy, which does not do that; 2.8% DEFCON endings). Same recipe for both (MLP 512 × 2 on the 3,081-dim
observation, BCE on the game result), **5 training seeds per pool**. Every model played 400 games (200 seeds ×
both sides) with the fair look-ahead (no hidden information, see the guide). Score = win 1, draw 0.5, loss 0.

| Condition | V_S mean (sd) | V_N mean (sd) | V_N − V_S | two-level bootstrap 95% |
|---|---|---|---|---|
| a: no safety mask, vs SafeGreedy | 53.2 (4.7) | 68.8 (2.4) | +15.5 | 10.3 .. 20.5 |
| b: safety mask, vs SafeGreedy | 85.2 (3.3) | 94.9 (1.2) | +9.7 | 6.2 .. 12.9 |
| c: no safety mask, vs original greedy | 91.0 (2.3) | 95.5 (1.5) | +4.5 | 1.8 .. 7.2 |

Mean and sd are over the 5 trained models (unit = model). The bootstrap resamples models, then game seeds inside
each model. Welch p = 0.001 / 0.002 / 0.009.

What this says so far:

- **Q3.** Training on games without self-inflicted DEFCON losses gives a clearly stronger player in all three
  conditions, by 4.5 to 15.5 points.
- **Q1.** Offline metrics do not separate models of the same recipe. Within a configuration, held-out AUC on the
  model's own pool differs by at most 0.0015 between the 5 seeds (V_S 0.7360 to 0.7375, V_N 0.9040 to 0.9045),
  while the win rate in condition a spans 12.5 points for V_S (47.9 to 60.4) and 6.0 for V_N. Across the two pools the sign of the
  correlation depends on which held-out set you score on: V_S has the higher AUC on pool-S positions (0.736 vs
  0.725) and still plays worse. Ten models are not a zoo; see `results/round1/q1.json` and next-steps WP3.
- **Q2.** Ranking the 10 models against SafeGreedy (a) and against greedy (c) gives Spearman ρ = 0.61 (bootstrap
  over models and games −0.15 .. 0.92). Inside a configuration the seed-to-seed ranking does not carry over at
  all (ρ = −0.30 for V_S, −0.60 for V_N): which seed is "best" depends on the opponent.

**In progress (do not quote yet):** d (V_Na: pool Nm subsampled to the same number of positions as S), e
(variance decomposition: init seed vs data order vs data subset), f (V_S vs V_N head to head).

Full tables: [`results/round1/games_summary.md`](results/round1/games_summary.md) (per model, by side and by
cause of the game's end) and [`results/round1/offline_r1.md`](results/round1/offline_r1.md) (offline metrics of
all 28 round-1 models on both held-out sets).

## Repository layout

| Path | What |
|---|---|
| `docs/mvp-guide.md` | **Start here.** The game, the player, the opponents, the data, the leak test, the engine fix |
| `docs/next-steps.md` | Open work as independent packages (input, output, acceptance, compute) |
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
