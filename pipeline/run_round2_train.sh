#!/bin/bash
# Round 2 (2026-11-25 night) V training; same recipe as round 1 (run_round1_train.sh): 512x2, dropout 0.3, wd 1e-3,
# 3 epochs, --seed s (subset = init = order = s), held-out = seed % 10 == 0.
# Usage: bash run_round2_train.sh <phase> [TAG]
#   snapshot  freeze the finished pool-V1 shards (.done) into $P/V1_list_$TAG.txt (+ counts)
#   gen       V2only (V1 only), V2mix (Nm + V1), Nmatch (Nm random games, training positions = V1's), s0-4, on the TAG
#             snapshot; checkpoints $CK/r2_<cfg>_s<s> for TAG=full, $CK/r2_<TAG>_<cfg>_s<s> otherwise
#   p1        V2mix + Nplus s0-4 (the P1 comparison; run before gen, which then skips them)
#   nplus     Nplus (Nm + Nm' prefix, datagen/r2_nplus.py; same training positions as V2mix), s0-4
#   mech      Snosui (pool S without self-inflicted endings, datagen/r2_subsets.py), Nearly (Nm turns <= 4), s0-4
# GPUs round robin over ${GPUS:-0 1 2 4}; logs $L/train_<name>.log; a checkpoint with report.json is skipped.
# The two round-2 pools these phases read were generated (from <repo>/pipeline, as recorded in their run.json) by
#   pool V1 (r1_N_s0 + mask, Vm seat mixture, light setting):
#     $PY datagen/gen_positions2.py --pool selfplay --mix Vm --value <checkpoints>/r1_N_s0 --seed 6000000 --games 20000 \
#         --games-per-job 5 --p 0.04 --rules safe --prune 5 --k 1 --salt v1 --out-dir $P/V1 --resume --workers N
#     (and the same from --seed 6020000; the training snapshot is the `snapshot` phase below)
#   pool Nm' (SafeGreedy family, same settings as Nm, other seeds):
#     $PY datagen/gen_positions2.py --pool Nm --seed 5200000 --games 26000 --p 0.04 --games-per-job 500 \
#         --out-dir $P/Nmp --resume --workers N
#   then datagen/r2_nplus.py (N_plus seed list) and datagen/r2_subsets.py (S_nosui seed list, N_early counts).
# Environment: PY (python with torch), APPML_DATA (default ../runs/data; pools under positions/ and positions_r2/),
#              APPML_CKPT_OUT (default ../runs/checkpoints), GPUS, THREADS.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env}
T=${THREADS:-4}
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=${PY:-python}
D=${APPML_DATA:-$H/../runs/data}
P=$D/positions_r2
CK=${APPML_CKPT_OUT:-$H/../runs/checkpoints}
L=$D/round2_logs
mkdir -p "$CK"
GPUS=(${GPUS:-0 1 2 4})
TAG=${2:-full}
PRE=r2_; [ "$TAG" != full ] && PRE=r2_${TAG}_
RECIPE="--hidden 512 --depth 2 --dropout 0.3 --wd 1e-3 --epochs 3"
cd $H
mkdir -p $L
run() {  # gpu name args...
  local g=$1 n=$2; shift 2
  if [ -f $CK/$n/report.json ]; then echo "skip $n"; return; fi
  CUDA_VISIBLE_DEVICES=$g $PY train/train_value2.py --out $CK/$n $RECIPE "$@" > $L/train_$n.log 2>&1 \
      && echo "trained $n" || echo "FAILED $n"
}
LIST=$P/V1_list_$TAG.txt
case "${1:-}" in
snapshot)
  ls $P/V1/pos_*.done | sed 's/\.done$/.npz/' > $LIST
  $PY - "$LIST" <<'EOF'
import sys, json, numpy as np
fs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
tr = ho = g = 0
for f in fs:
    with np.load(f) as z:
        m = z['meta']
    nt = m[:, 7] == 0; h = m[:, 0] % 10 == 0
    tr += int((nt & ~h).sum()); ho += int((nt & h).sum()); g += len(np.unique(m[:, 0]))
r = {'shards': len(fs), 'games': g, 'train_positions': tr, 'heldout_positions': ho}
json.dump(r, open(sys.argv[1].replace('.txt', '.json'), 'w'), indent=1); print(r)
EOF
  ;;
gen)
  [ -f $LIST ] || { echo "no snapshot $LIST"; exit 1; }
  NTR=$($PY -c "import json; print(json.load(open('${LIST%.txt}.json'))['train_positions'])")
  J=()
  for s in 0 1 2 3 4; do
    J+=("${PRE}V2only_s$s --shard-list $LIST --seed $s"
        "${PRE}V2mix_s$s --shards $D/positions/Nm/pos_*.npz --shard-list $LIST --seed $s"
        "${PRE}Nmatch_s$s --shards $D/positions/Nm/pos_*.npz --train-positions $NTR --seed $s")
  done ;;
p1)  # P1 models first: V2mix s0-4 and Nplus s0-4 (needs the TAG snapshot and datagen/r2_nplus.py's seed list)
  J=()
  for s in 0 1 2 3 4; do
    J+=("${PRE}V2mix_s$s --shards $D/positions/Nm/pos_*.npz --shard-list $LIST --seed $s"
        "${PRE}Nplus_s$s --shards $D/positions/Nm/pos_*.npz $P/Nmp/pos_???????.npz --include-seeds $P/N_plus_seeds.npy --seed $s")
  done ;;
nplus)  # N_plus = Nm all + the Nm' prefix (datagen/r2_nplus.py) with as many training positions as V1 (TAG snapshot)
  J=()
  for s in 0 1 2 3 4; do
    J+=("${PRE}Nplus_s$s --shards $D/positions/Nm/pos_*.npz $P/Nmp/pos_???????.npz --include-seeds $P/N_plus_seeds.npy --seed $s")
  done ;;
mech)
  J=()
  for s in 0 1 2 3 4; do
    J+=("r2_Snosui_s$s --shards $D/positions/S/pos_*.npz --include-seeds $P/S_nosui_seeds.npy --seed $s"
        "r2_Nearly_s$s --shards $D/positions/Nm/pos_*.npz --max-turn 4 --seed $s")
  done ;;
*) echo "usage: $0 snapshot|p1|gen|nplus|mech [TAG]"; exit 1 ;;
esac
i=0
for j in "${J[@]}"; do
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  run $g $j &
  i=$((i+1))
  if [ $((i % ${#GPUS[@]})) -eq 0 ]; then wait; fi
done
wait
echo "PHASE $1 $TAG DONE"
