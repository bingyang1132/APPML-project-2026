#!/bin/bash
# Follow-up to the final results (2026-11-28; pre-registered before any result was read): (A) per-move regret with a
# played-out judge instead of the network reference, and (B) why the networks of other sizes played differently
# (training length, reference bias, learned function, smoothness, endings). Results: results/final/played_out_judge.md,
# training_length.md, reference_bias.md (written by the `tables` step).
#   bash run_why_deeper.sh truth [w] | features [w] | score | train | plans | games [w] | metrics | validity |
#        existing | analyze | tables
#
# Needs the outputs of run_final_scale.sh, none of which is in the repository (lab-scale data):
#   $APPML_DATA/final_scale/replay/chunk_*.pkl              the 20,000 decision points re-evaluated by the final player
#   $APPML_DATA/final_scale/metric_final/decision_metrics.npz, final_scale/analysis/{elo_boot_final.npz,final.json}
#   $APPML_DATA/final_scale/games/                          the final-scale game records (capacity cells)
#   $APPML_DATA/games_r2/, analysis_directions/replay/sample.json   the recorded games the decision points come from
#   $APPML_CKPT                                             the 50 networks plus the capacity-sweep variants
#                                                           (cap_mlp512x2_e1_s0, cap_mlp128x2_e6_s0, cap_mlp2048x2_*, ...)
#   $APPML_CKPT_WHY                                         the four networks trained here (m512e1_s1/s2, m2048e1d05_s1/s2);
#                                                           default: $APPML_CKPT
# It writes $APPML_DATA/why_deeper/: truth_sg/ (4,276,512 playouts), features/ (5.3 GB of feature rows), analysis/,
# b_existing/, b1_games/, b1_analysis/, newnet/. The 63 networks of all final tables are in appml_networks.zip (ask
# Bingyang); their followup_not_in_50/ folder holds the training-length variants.
#
# Environment as in run_final_scale.sh (PY, PA, TS_ENV_DIR, APPML_DATA, APPML_CKPT). The original run used one
# 128-core machine: the playouts took about 253 core-hours (80 workers, about 3 hours), the 4,000 new games 22
# workers for about 3 hours, the training one GPU for seconds per network.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
PA=${PA:-$PY}
W=${APPML_DATA:-$H/../runs/data}/why_deeper
CKW=${APPML_CKPT_WHY:-${APPML_CKPT:-$H/../checkpoints}}
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env} CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p $W/logs $W/analysis
cd $H
X=analysis/why_deeper
case "${1:-}" in
truth)    $PY $X/run_truth.py --out $W/truth_sg --r0 0 --n 32 --workers ${2:-80} > $W/logs/truth.log 2>&1 ;;
features) $PY $X/replay_features.py --out $W/features --workers ${2:-12} ;;
score)    $PY $X/score_new.py --feat $W/features --out $W/features/new_raw.npz ;;
train)
  # the four training-length variants trained here, on the data of "Strong full", with the unchanged capacity-sweep
  # trainer and the caches of run_cap.sh (seed 0 of each, cap_mlp512x2_e1_s0 and cap_mlp2048x2_e1d05_s0, and
  # cap_mlp128x2_e6_s0 come from the capacity sweep: the same command with --seed 0, or --hidden 128 --epochs 6)
  D=${APPML_DATA:-$H/../runs/data}
  for s in 1 2; do
    for spec in "m512e1 --hidden 512 --dropout 0.3" "m2048e1d05 --hidden 2048 --dropout 0.5"; do
      set -- $spec
      $PY train/train_value_cap.py --train-cache $D/offline_cap/cache/Nm_train --heldout Nm=$D/offline_r1/cache/Nm \
          --heldout S=$D/offline_r1/cache/S --arch mlp --depth 2 --wd 1e-3 --epochs 1 --seed $s "${@:2}" \
          --out $CKW/${1}_s$s > $W/logs/train_${1}_s$s.log 2>&1
    done
  done ;;
plans)    $PY $X/mkplan_b1.py; $PY $X/mkplan_b1b.py ;;
games)
  for p in plan plan_b; do
    $PY agent/run_games_defcon_cap.py --plan $W/b1_games/$p.json --out-dir $W/b1_games/games${p#plan} \
        --workers ${2:-22} --resume > $W/logs/games_$p.log 2>&1
  done ;;
metrics)  $PA $X/truth_metrics.py --truth $W/truth_sg --out $W/analysis/truth_metrics.npz --procs 16 ;;
validity)
  $PA $X/truth_validity.py --tm $W/analysis/truth_metrics.npz --out $W/analysis --boot 1000
  $PA $X/b3_truth.py --tm $W/analysis/truth_metrics.npz --out $W/analysis
  $PA $X/error_structure.py --tm $W/analysis/truth_metrics.npz --out $W/analysis
  $PY $X/eyeball.py --tm $W/analysis/truth_metrics.npz --out $W/analysis/eyeball10.txt
  $PA $X/t1_followup.py ;;
existing) $PA $X/b_existing.py --out $W/b_existing; $PA $X/b_existing_post.py ;;
analyze)
  $PA $X/b1_analyze.py --out $W/b1_analysis
  # newnet/tm_vonly.npz: newnet_r1.py uses only the networks' readings in it. The original was made by truth_metrics.py
  # while the playouts were still running; rebuilding it from an empty --truth directory should give the same
  # readings (not re-checked)
  mkdir -p $W/newnet/no_truth
  [ -f $W/newnet/tm_vonly.npz ] || $PA $X/truth_metrics.py --truth $W/newnet/no_truth --out $W/newnet/tm_vonly.npz --procs 16
  $PA $X/newnet_r1.py --tm $W/newnet/tm_vonly.npz --out $W/newnet ;;
tables)   $PA $X/export_followup.py --src $W --out $H/../results/final ;;
*) echo "usage: $0 truth [w]|features [w]|score|train|plans|games [w]|metrics|validity|existing|analyze|tables"; exit 1 ;;
esac
