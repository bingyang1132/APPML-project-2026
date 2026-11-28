#!/bin/bash
# Training of the two equal-size recipes that are not trained by run_round1_train.sh / run_round2_train.sh /
# run_round2_v1f.sh (2026-11-26). Only the `train` step of the original script is kept here; its game steps played
# the scale with an earlier player and are not part of the final results (the final scale is run_final_scale.sh).
# Recipe = rounds 1 / 2: MLP 512x2, dropout 0.3, wd 1e-3, 3 epochs, best held-out epoch; --seed s sets
# subset = init = order = s, as for r2_Nmatch:
#   cs_Smatch_s0-4   pool S, training games drawn in a --subset-seed random order until 579,400 training positions
#                    (= the r2_Nmatch rule, `--train-positions 579400`, applied to pool S)
#   cs_V1fonly_s0-4  the full self-play pool V1f only, the cut used by r2_V2mixf (--include-seeds V2mixf_seeds.npy,
#                    from run_round2_v1f.sh cut; 579,456 training positions)
# Usage: bash run_common_scale.sh train
# Environment: PY (python with torch), GPUS (default "0 1 2 4"), APPML_DATA (default ../runs/data),
#              APPML_CKPT_OUT (default ../runs/checkpoints)
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
D=${APPML_DATA:-$H/../runs/data}
P=$D/positions_r2
CK=${APPML_CKPT_OUT:-$H/../runs/checkpoints}
L=$D/cs_logs
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env} CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p $L "$CK"
cd $H
case "${1:-}" in
train)
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  RECIPE="--hidden 512 --depth 2 --dropout 0.3 --wd 1e-3 --epochs 3"
  GPUS=(${GPUS:-0 1 2 4}); J=()
  for s in 0 1 2 3 4; do
    J+=("cs_Smatch_s$s --shards $D/positions/S/pos_*.npz --train-positions 579400 --seed $s"
        "cs_V1fonly_s$s --shards $P/V1f/*/pos_???????.npz --include-seeds $P/V2mixf_seeds.npy --seed $s")
  done
  i=0
  for j in "${J[@]}"; do
    set -- $j; n=$1; shift
    g=${GPUS[$((i % ${#GPUS[@]}))]}
    if [ -f $CK/$n/report.json ]; then echo "skip $n"; else
      ( CUDA_VISIBLE_DEVICES=$g $PY train/train_value2.py --out $CK/$n $RECIPE "$@" > $L/train_$n.log 2>&1 \
          && echo "trained $n" || echo "FAILED $n" ) &
      i=$((i+1)); [ $((i % ${#GPUS[@]})) -eq 0 ] && wait
    fi
  done; wait; echo "TRAIN DONE" ;;
*) echo "usage: $0 train"; exit 1 ;;
esac
