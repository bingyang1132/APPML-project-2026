#!/bin/bash
# APPML v2 full pipeline on the rules-fixed engine: the planned full-scale blocks (launch one block at a time).
# Round 1 itself was run with posS / posN below, run_round1_train.sh (training) and agent/run_games_r1.py with
# plans from agent/mkplan.py (games); see the top-level README.
# Engine = TS_ENV_DIR (ts-env dd93090 or a descendant, pinned 544e59a; default ../third_party/ts-env); SafeGreedy v2 = APPML_SG_DIR (default
# ./safe_greedy). Every entry script asserts twilight.__file__ is under TS_ENV_DIR and writes the engine HEAD into
# its run.json / <out>.run.json.
# Environment: PY (python with numpy + torch, default `python`), APPML_DATA (default ../runs/data),
#              APPML_CKPT_OUT (where trained checkpoints go, default ../runs/checkpoints), WORKERS (default 12).
# Usage: bash run_full.sh <block>   blocks: leak posS posN train train_aligned onpolicy decisions replay games
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env}
export APPML_SG_DIR=${APPML_SG_DIR:-$H/safe_greedy}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=${PY:-python}
D=${APPML_DATA:-$H/../runs/data}
CK=${APPML_CKPT_OUT:-$H/../runs/checkpoints}
mkdir -p "$D" "$CK"
W=${WORKERS:-12}
NPOOL=${NPOOL:-Nm}       # pool N = Nm (eps moves and safe_random restricted by SafeGreedy's safety); N = unrestricted
SG=safe_greedy_static    # completer / scorer / mask opponent / evaluation opponent
AG="--rules safe --prune 10 --k 4 --completer $SG --scorer $SG --mask-opponent $SG"
cd $H

case "${1:-}" in
leak)   # acceptance test: 320 positions x 5 rerandomizations, ~18 min on 12 cores
  $PY -m pytest tests/test_no_leak.py -q -s -p no:cacheprovider ;;
posS)   # pool S = round-1b mixture with the original greedy: 100k games, seeds 5,000,000+, p 0.04 (~0.45 h wall)
  $PY datagen/gen_positions2.py --pool S --seed 5000000 --games 100000 --p 0.04 --games-per-job 500 --workers $W \
      --out-dir $D/positions/S --resume
  $PY datagen/merge2.py pstats --dirs $D/positions/S --out $D/positions/S_stats.json ;;
posN)   # pool N: SAME seeds as S (paired seat draws: greedy<->safe_greedy_static, eps10<->sg_eps10_m, ...) (~1.1 h)
  $PY datagen/gen_positions2.py --pool $NPOOL --seed 5000000 --games 100000 --p 0.04 --games-per-job 500 --workers $W \
      --out-dir $D/positions/$NPOOL --resume
  $PY datagen/merge2.py pstats --dirs $D/positions/$NPOOL --out $D/positions/${NPOOL}_stats.json ;;
train)  # game-aligned: both pools 100k games; 5 seeds per configuration (GPU, a few minutes each)
  for cfg in S $NPOOL; do for s in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=${GPU:-0} $PY train/train_value2.py --shards "$D/positions/$cfg/pos_*.npz" \
        --out $CK/${cfg}_s$s --subset-seed $s --init-seed $s --order-seed $s \
        --hidden 512 --depth 2 --dropout 0.3 --wd 1e-3 --epochs 3
  done; done
  # variance decomposition on pool S: vary one source at a time, the other two fixed at 0 (s0 is the shared corner)
  for s in 1 2 3 4; do
    for src in init order; do
      a="--subset-seed 0 --init-seed 0 --order-seed 0"; a=${a/--$src-seed 0/--$src-seed $s}
      CUDA_VISIBLE_DEVICES=${GPU:-0} $PY train/train_value2.py --shards "$D/positions/S/pos_*.npz" --out $CK/S_${src}$s $a
    done
  done ;;
train_aligned)  # position-aligned: pool N subsampled (by game, --subset-seed) to the number of S training positions
  # S has ~19 positions / game, Nm ~34 (dry run): N with --train-frac F, F = S positions / N positions (stats.json)
  F=${F:-0.57}
  for cfg in S $NPOOL; do for s in 0 1 2 3 4; do
    frac=1.0; [ $cfg = $NPOOL ] && frac=$F
    CUDA_VISIBLE_DEVICES=${GPU:-0} $PY train/train_value2.py --shards "$D/positions/$cfg/pos_*.npz" \
        --out $CK/${cfg}_posaligned_s$s --subset-seed $s --init-seed $s --order-seed $s --train-frac $frac
  done; done ;;
onpolicy)  # on-policy positions: value-greedy v2 (MODEL, rules safe) vs safe_greedy_static, 2,000 games, seeds 5,200,000+
  M=${MODEL:-S_s0}
  $PY datagen/gen_positions2.py --pool onpolicy --value $CK/$M --opponent $SG --seed 5200000 --games 2000 \
      --p 0.08 --games-per-job 5 --workers $W $AG --salt appml-v2 --out-dir $D/positions/onpolicy_$M --resume ;;
decisions)  # sibling train / val (pool S and N, paired seeds), decision test (scripted + on-policy)
  M=${MODEL:-S_s0}; VS=""; for c in S $NPOOL; do for s in 0 1 2 3 4; do VS="$VS $CK/${c}_s$s"; done; done
  for p in S $NPOOL; do
    $PY datagen/gen_decisions2.py scripted --pool $p --seed 6000000 --games 11600 --p 0.02 --value $VS $AG \
        --salt appml-v2 --workers $W --out-dir $D/decisions/shards/train_$p --resume
  done
  $PY datagen/gen_decisions2.py scripted --pool S --seed 6100000 --games 600 --p 0.02 --split test --value $VS $AG \
      --salt appml-v2 --workers $W --out-dir $D/decisions/shards/test_S --resume
  $PY datagen/gen_decisions2.py onpolicy --play-value $CK/$M --value $VS --opponent $SG --seed 6200000 --games 2000 \
      --games-per-job 5 --p-dec 0.015 --p-pos 0.08 --split test $AG --salt appml-v2 --workers $W \
      --out-dir $D/decisions/shards/onpolicy_$M --resume
  for p in S $NPOOL; do $PY datagen/merge2.py decisions --name sibling_$p --dirs $D/decisions/shards/train_$p --out-dir $D/decisions; done
  $PY datagen/merge2.py decisions --name decision_test --dirs $D/decisions/shards/test_S $D/decisions/shards/onpolicy_$M \
      --out-dir $D/decisions --force-split test
  $PY datagen/rules_audit.py --dirs $D/decisions/shards/train_S $D/decisions/shards/train_$NPOOL --out $D/decisions/rules_audit.json ;;
replay)  # consistency gates (decisions: a fraction; positions: a fraction of rows of every shard)
  M=${MODEL:-S_s0}
  for s in train_S train_$NPOOL test_S onpolicy_$M; do
    $PY datagen/check_replay2.py decisions --dir $D/decisions/shards/$s --frac ${FRAC:-0.05} --workers $W --out $D/decisions/replay_$s.json
  done
  for p in S $NPOOL onpolicy_$M; do
    $PY datagen/check_replay2.py positions --dir $D/positions/$p --frac ${FRAC:-0.02} --workers $W --out $D/positions/replay_$p.json
  done ;;
games)  # full-game runner: each of the 10 models vs safe_greedy_static and vs greedy, 500 seeds x 2 sides
  mkdir -p $D/games
  for cfg in S $NPOOL; do for s in 0 1 2 3 4; do for opp in $SG greedy; do
    $PY agent/value_agent2.py --value $CK/${cfg}_s$s --opponent $opp --games 500 --seed 7000 --workers $W $AG --salt a \
        --out $D/games/${cfg}_s${s}_vs_$opp.jsonl --log $D/games/${cfg}_s${s}_vs_$opp.log.jsonl --resume
  done; done; done ;;
*) echo "usage: $0 leak|posS|posN|train|train_aligned|onpolicy|decisions|replay|games"; exit 1 ;;
esac
