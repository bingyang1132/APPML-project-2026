#!/bin/bash
# Round 1 (2026-11-25 night) V training. Usage: bash run_round1_train.sh <phase> ; phases:
#   main   V_S s0-4 (pool S) and V_N s0-4 (pool Nm), all three seeds = s           (GPUs 0 1 2 4, round robin)
#   rest   V_Na s0-4 (pool Nm, --train-frac $F position-aligned to S), variance decomposition on pool Nm around
#          V_N s0: init1-4, order1-4 (full data), sub0-4 (--train-frac 0.8, subset seed s, init/order 0)
# Needs the position shards of `run_full.sh posS` / `posN` (NPOOL=Nm) under $APPML_DATA/positions/{S,Nm}.
# Checkpoints: $CK/r1_<name>; logs: $L/train_r1_<name>.log
# Environment: PY (python with torch), APPML_DATA (default ../runs/data), APPML_CKPT_OUT (default ../runs/checkpoints)
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env}
T=${THREADS:-8}
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=${PY:-python}
D=${APPML_DATA:-$H/../runs/data}
CK=${APPML_CKPT_OUT:-$H/../runs/checkpoints}
L=$D/round1_logs
mkdir -p "$CK" "$L"
GPUS=(${GPUS:-0 1 2 4})
cd $H
run() {  # gpu name pool args...
  local g=$1 n=$2 p=$3; shift 3
  if [ -f $CK/r1_$n/report.json ]; then echo "skip $n"; return; fi
  CUDA_VISIBLE_DEVICES=$g $PY train/train_value2.py --shards "$D/positions/$p/pos_*.npz" --out $CK/r1_$n \
      --hidden 512 --depth 2 --dropout 0.3 --wd 1e-3 --epochs 3 "$@" > $L/train_r1_$n.log 2>&1 \
      && echo "trained $n" || echo "FAILED $n"
}
jobs_main=(); jobs_rest=()
for s in 0 1 2 3 4; do jobs_main+=("S_s$s S --seed $s" "N_s$s Nm --seed $s"); done
F=${F:-0.57}
for s in 0 1 2 3 4; do jobs_rest+=("Na_s$s Nm --seed $s --train-frac $F"); done
for s in 1 2 3 4; do jobs_rest+=("N_init$s Nm --subset-seed 0 --init-seed $s --order-seed 0"
                                 "N_order$s Nm --subset-seed 0 --init-seed 0 --order-seed $s"); done
for s in 0 1 2 3 4; do jobs_rest+=("N_sub$s Nm --subset-seed $s --init-seed 0 --order-seed 0 --train-frac 0.8"); done
jobs_S=(); jobs_N=()
for s in 0 1 2 3 4; do jobs_S+=("S_s$s S --seed $s"); jobs_N+=("N_s$s Nm --seed $s"); done
case "${1:-}" in main) J=("${jobs_main[@]}");; S) J=("${jobs_S[@]}");; N) J=("${jobs_N[@]}");; rest) J=("${jobs_rest[@]}");;
  *) echo "usage: $0 main|S|N|rest"; exit 1;; esac
i=0
for j in "${J[@]}"; do
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  run $g $j &
  i=$((i+1))
  if [ $((i % ${#GPUS[@]})) -eq 0 ]; then wait; fi
done
wait
echo "PHASE $1 DONE"
