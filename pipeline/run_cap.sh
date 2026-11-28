#!/bin/bash
# Capacity models (2026-11-25): value nets of other sizes, all trained on the full pool Nm (no games here).
# Usage: bash run_cap.sh cache | train <job spec file> | offline
#   cache    train/cap_cache.py: the training rows of pool Nm as one float32 .npy (needs $D/positions/Nm and the
#            held-out cache $D/offline_r1/cache from train/eval_offline_r1.py --cache)
#   train    one job per line: <name> <train_value_cap.py args...> ('#' comments); checkpoints $CK/cap_<name>
#            (skipped if report.json exists). The jobs of the final scale: train/cap_jobs_final.txt
#   offline  train/eval_offline_cap.py: held-out metrics of the trained capacity nets
# Environment: PY (python with torch), GPU (default 0), APPML_DATA (default ../runs/data),
#              APPML_CKPT_OUT (default ../runs/checkpoints)
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
T=${THREADS:-8}
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
PY=${PY:-python}
D=${APPML_DATA:-$H/../runs/data}
CK=${APPML_CKPT_OUT:-$H/../runs/checkpoints}
L=$D/offline_cap/logs
HO=$D/offline_r1/cache
cd $H
mkdir -p $L $D/offline_cap/cache "$CK"
case "${1:-}" in
cache)
  $PY train/cap_cache.py --shards "$D/positions/Nm/pos_*.npz" --out $D/offline_cap/cache/Nm_train --workers 8 ;;
train)
  while read -r name rest; do
    [ -z "$name" ] || [ "${name:0:1}" = "#" ] && continue
    if [ -f $CK/cap_$name/report.json ]; then echo "skip $name"; continue; fi
    $PY train/train_value_cap.py --train-cache $D/offline_cap/cache/Nm_train --heldout Nm=$HO/Nm --heldout S=$HO/S \
        --out $CK/cap_$name $rest > $L/train_cap_$name.log 2>&1 && echo "trained $name" || echo "FAILED $name"
  done < "${2:?job spec file}"
  echo "JOBS $2 DONE" ;;
offline)
  $PY train/eval_offline_cap.py --cache $HO --models $CK/cap_* --out $D/offline_cap/offline_cap.csv ;;
*) echo "usage: $0 cache | train <job spec> | offline"; exit 1 ;;
esac
