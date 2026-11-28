#!/bin/bash
# SafeGreedy v2 validation on the fixed engine (ts-env dd93090 or a descendant = TS_ENV_DIR, default ../../third_party/ts-env).
# Results of the original run: <repo>/history/results/round1/safe_greedy_validation/summary.txt
# 400 games per pairing (200 seeds x both sides, seeds 5000-5199), 1000-game self-play (seeds 8000-8499), 12 workers.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
export TS_ENV_DIR=${TS_ENV_DIR:-$(pwd)/../../third_party/ts-env}
export PYTHONPATH=$TS_ENV_DIR
mkdir -p results
git -C "$TS_ENV_DIR" log -1 --format='engine %h %s' > results/ENGINE
for pair in "safe_greedy greedy" "safe_greedy safe_random" "safe_greedy safe_greedy" "greedy safe_random" \
            "safe_greedy_nopunish greedy" "safe_greedy_static greedy" "safe_greedy_static_nopunish greedy" \
            "safe_greedy:milops=0 greedy"; do
  set -- $pair
  $PY run_matches.py --a $1 --b $2 --games 200 --seed 5000 --workers 12 --out "results/${1//[:=]/_}_vs_${2}.jsonl"
done
$PY run_matches.py --a safe_greedy --b safe_greedy --games 500 --seed 8000 --workers 12 --out results/selfplay1000.jsonl
$PY run_matches.py --a safe_greedy:milops=0 --b safe_greedy:milops=0 --games 200 --seed 8000 --workers 12 \
  --out results/selfplay_milops0.jsonl
$PY summarize.py --detail results/*.jsonl > results/summary.txt
echo DONE > results/DONE
