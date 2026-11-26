#!/usr/bin/env bash
# Pool V1f on a CPU node (2026-11-26): datagen/gen_positions2.py, unchanged, detached on the node, fast engine.
#   remote/gen_v1f_node.sh <host> <first seed> <games> <workers>
# Output on the node: <node>/out/V1f_<host>/ (shards + run.json + host.json); log <node>/run/V1f_<host>.log
# Collect: run_round2_v1f.sh collect (rsync <host>:<node>/out/V1f_<host>/ to $APPML_DATA/positions_r2/V1f/<host>/)
# Node dir = $APPML_NODE_DIR (default $HOME/appml-node); checkpoint r1_N_s0 = <node>/repo/checkpoints/r1_N_s0.
set -euo pipefail
H=$1 S=$2 G=$3 W=$4
N=${APPML_NODE_DIR:-$HOME/appml-node}
ssh -o BatchMode=yes -o LogLevel=ERROR "$H" bash -s -- "$H" "$S" "$G" "$W" "$N" <<'EOF'
H=$1 S=$2 G=$3 W=$4 N=$5
export APPML_NODE_DIR=$N
source $N/repo/pipeline/remote/node_env.sh
OUT=$N/out/V1f_$H; mkdir -p $OUT $N/run
python3 - "$OUT" "$H" "$S" "$G" <<'PY'
import json, sys, platform
o, h, s, g = sys.argv[1:]
cpu = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
json.dump({'host': h, 'cpu': cpu, 'seed_range': [int(s), int(s) + int(g) - 1], 'engine': 'ts-env 544e59a (fast engine)'},
          open(f'{o}/host.json', 'w'), indent=1)
PY
cd $N/repo/pipeline
setsid nohup $PY datagen/gen_positions2.py --pool selfplay --mix Vm --value $N/repo/checkpoints/r1_N_s0 \
  --seed $S --games $G --games-per-job 5 --workers $W --p 0.04 --rules safe --prune 10 --k 4 --salt v1 \
  --out-dir $OUT --resume > $N/run/V1f_$H.log 2>&1 < /dev/null &
sleep 20; tail -2 $N/run/V1f_$H.log; grep -o '"twilight_file": "[^"]*"\|"engine_commit": "[^"]*"' $OUT/run.json
EOF
