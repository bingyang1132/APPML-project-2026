#!/bin/bash
# Round-2 de-confounding redo (2026-11-26): pool V1f = the V1 generator setting but with the
# FULL value player (r1_N_s0, --prune 10 --k 4 --rules safe; Vm seat mixture, p 0.04, games-per-job 5, salt v1) on
# seeds 6,100,000+ over three machines (fast engine 544e59a, the engine pinned in third_party/ts-env):
#   eda03 6,100,000-6,105,999   eda01 6,106,000-6,114,999   eda02 6,115,000-6,121,999
# (eda03: datagen/gen_positions2.py directly, log round2_logs/genV1f_eda03.log; nodes: remote/gen_v1f_node.sh)
# Steps (bash run_round2_v1f.sh <step>):
#   collect   rsync the node shards to positions_r2/V1f/<host>/
#   cut       datagen/r2_v1f_cut.py: equal-fraction prefix of every range to 579,400 training positions
#             -> positions_r2/V2mixf_seeds.npy, V1f_cut.json, V1f_shards.json
#   train     V2mixf s0-4 = Nm (all) + the V1f cut, round-1/2 recipe, GPUs 0 1 2 4
#   offline   S / Nm / V1 / V1f held-out (V1f held-out = held-out games of the cut only)
#   plans     games: h_V2mixf_s0-4 on eda03 (vs r1_N_s0, both masked, seeds 7000-7199 x 2); a/b vs SafeGreedy split
#             over eda01 (7000-7099) / eda02 (7100-7199)
# Environment: PY, APPML_DATA (default ../runs/data), APPML_CKPT_OUT (default ../runs/checkpoints; must also hold
#              r1_N_s0 for the offline and plans steps), APPML_NODE_DIR (node work dir, default $HOME/appml-node).
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
D=${APPML_DATA:-$H/../runs/data}
P=$D/positions_r2
CK=${APPML_CKPT_OUT:-$H/../runs/checkpoints}
L=$D/round2_logs
N=${APPML_NODE_DIR:-$HOME/appml-node}
mkdir -p "$L"
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env} CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $H
case "${1:-}" in
collect)
  for h in eda01 eda02; do
    mkdir -p $P/V1f/$h
    rsync -a -e "ssh -o BatchMode=yes -o LogLevel=ERROR" $h:$N/out/V1f_$h/ $P/V1f/$h/
    echo "$h: $(ls $P/V1f/$h/*.done 2>/dev/null | wc -l) shards done"
  done
  echo "eda03: $(ls $P/V1f/eda03/*.done 2>/dev/null | wc -l) shards done" ;;
cut)
  $PY datagen/r2_v1f_cut.py --v1f-dir $P/V1f --target 579400 --out-dir $P ;;
train)
  GPUS=(0 1 2 4); i=0
  for s in 0 1 2 3 4; do
    n=r2_V2mixf_s$s
    [ -f $CK/$n/report.json ] && { echo "skip $n"; continue; }
    CUDA_VISIBLE_DEVICES=${GPUS[$((i % 4))]} $PY train/train_value2.py --out $CK/$n --hidden 512 --depth 2 --dropout 0.3 \
        --wd 1e-3 --epochs 3 --shards $D/positions/Nm/pos_*.npz $P/V1f/*/pos_???????.npz --include-seeds $P/V2mixf_seeds.npy \
        --seed $s > $L/train_$n.log 2>&1 && echo "trained $n" || echo "FAILED $n" &
    i=$((i+1)); [ $((i % 4)) -eq 0 ] && wait
  done; wait ;;
offline)
  C=$D/offline_r2/cache
  $PY - <<EOF
import glob, json, numpy as np
sel = set(np.load('$P/V2mixf_seeds.npy').tolist())
Xs, ys, ms = [], [], []
for f in sorted(glob.glob('$P/V1f/*/pos_???????.npz')):
    with np.load(f) as z:
        m = z['meta']; s = (m[:, 0] % 10 == 0) & (m[:, 7] == 0) & np.isin(m[:, 0], list(sel))
        if s.any():
            Xs.append(z['X'][s]); ys.append(z['y'][s]); ms.append(m[s])
np.save('$C/V1f_heldout_X.npy', np.concatenate(Xs).astype(np.float32)); np.save('$C/V1f_heldout_y.npy', np.concatenate(ys))
np.save('$C/V1f_heldout_meta.npy', np.concatenate(ms)); print('V1f held-out', sum(len(y) for y in ys))
EOF
  CUDA_VISIBLE_DEVICES=0 $PY train/eval_offline_r1.py --pool S=$D/positions/S --pool Nm=$D/positions/Nm --pool V1=$P/V1 \
      --pool V1f=$P/V1f_unused --models $CK/r2_V2mixf_s? $CK/r2_V2mix_s? $CK/r2_Nplus_s? $CK/r1_N_s0 \
      --out $D/offline_r2/offline_v1f.csv --cache $C > $L/offline_v1f.log 2>&1; tail -1 $L/offline_v1f.log ;;
plans)
  $PY - <<EOF
import json
CK = '$CK'; REF = CK + '/r1_N_s0'
h = [{'name': f'h_V2mixf_s{s}', 'value': f'{CK}/r2_V2mixf_s{s}', 'games': 200, 'seed': 7000, 'rules': 'safe',
      'opponent': 'value:' + REF, 'opponent_rules': 'safe'} for s in range(5)]
json.dump(h, open('$D/games_r2/plans/h_V2mixf_400.json', 'w'), indent=1)
for host, s0 in (('eda01', 7000), ('eda02', 7100)):
    g = []
    for c, rules in (('a', 'none'), ('b', 'safe')):
        g += [{'name': f'{c}_V2mixf_s{s}', 'value': f'{CK}/r2_V2mixf_s{s}', 'rules': rules, 'opponent': 'safe_greedy_static',
               'games': 100, 'seed': s0} for s in range(5)]
    json.dump(g, open(f'$D/remote_plans_r2/v1f_{host}_main.json', 'w'), indent=1)
print('plans written')
EOF
  ;;
*) echo "usage: $0 collect|cut|train|offline|plans"; exit 1 ;;
esac
