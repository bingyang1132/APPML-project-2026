#!/bin/bash
# Round 2 on the fast engine (switch at 2026-11-25 23:18:44, when the original P1 / P2 runners, agent/run_games_r1.py
# on dd93090, were stopped between games and resumed here).
#   queue  one agent/run_queue.py pool on the fast engine 544e59a (TS_ENV_DIR, default ../third_party/ts-env),
#          --resume, priority:
#          P1 (h_V2mix / h_Nplus, 200 seeds) -> cross-play (games_r2/cross, 200 seeds per pair) -> P2 condition a
#          (a_Snosui / a_Nearly, 200 seeds; paired with round 1 on eda03). Since 2026-11-25 23:45 P2 condition b,
#          gen-2 vs SafeGreedy (a + b) and P3 run on eda01 / eda02 (data/appml_v2/remote_plans_r2/, seeds 7000-7099 on
#          eda01, 7100-7199 on eda02, results in remote_in/; remote/); they were removed from this queue (restart 23:45).
#          games in flight = games_r2/cross/workers.txt (edit to change; read every 20 s)
#   audit  agent/audit_engine.py on the reference engine (ts-env dd93090, TS_ENV_REF_DIR = a checkout of that commit):
#          5% (>= 5 per group) of the fast-engine games replayed with the same seeds and compared step by step;
#          games_r2/audit/
# Environment: PY, APPML_DATA (default ../runs/data; plans under games_r2/plans and games_r2/cross/plans),
#              TS_ENV_DIR (fast engine), TS_ENV_REF_DIR (audit only).
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
D=${APPML_DATA:-$H/../runs/data}
G=$D/games_r2; PL=$G/plans
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $D/round2_logs
cd $H
case "${1:-}" in
queue)
  [ -f $G/cross/workers.txt ] || echo ${QW:-56} > $G/cross/workers.txt
  TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env} nohup $PY agent/run_queue.py \
      --section r1:$PL/h_P1_400.json:$G \
      --section search:$G/cross/plans/cross_400.json:$G/cross \
      --section r1:$PL/a_mech.json:$G \
      --max-workers 110 --workers ${QW:-56} --workers-file $G/cross/workers.txt --resume \
      >> $D/round2_logs/games_queue_fast.log 2>&1 & ;;
audit)
  [ -n "${TS_ENV_REF_DIR:-}" ] || { echo "set TS_ENV_REF_DIR to a ts-env checkout of dd93090" >&2; exit 1; }
  TS_ENV_DIR=$TS_ENV_REF_DIR nohup $PY agent/audit_engine.py --dirs $G $G/cross --out $G/audit \
      --workers ${WA:-24} --loop --every 300 >> $D/round2_logs/audit_fast.log 2>&1 & ;;
*) echo "usage: $0 queue|audit"; exit 1 ;;
esac
