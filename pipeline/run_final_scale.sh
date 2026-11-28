#!/bin/bash
# Final scale (2026-11-27; pre-registered before any game ran, snapshot + sha256 in the results): the 40 standard-size
# value nets (8 data recipes x 5 seeds), the 10 capacity nets and SafeGreedy (Elo 0) in one cross-play table, with the
# final value player (settled reading + forced-play trap mask, DefconSafeAgent(trap='soft')) on BOTH sides; and the
# decision-level metrics recomputed with the final player's own pipeline on the metric study's 20,000 decision points.
#   bash run_final_scale.sh plans | check | resolution | launch [w] | replay [w] | verify_replay | metrics |
#        appendix1 | scale_only | validity | appendix2 | analyze | behavior | tables
# Order used: plans, check, resolution, launch + replay (in parallel), verify_replay, metrics, appendix1 (before any
# game is read), scale_only, validity, appendix2 (before the capacity games are read), analyze, behavior.
#
# Environment:
#   PY          python with torch + numpy (games, replays)                          default: python
#   PA          python with numpy + scipy + matplotlib (analysis)                    default: $PY
#   TS_ENV_DIR  the engine, rules-fixed ts-env (the submodule is pinned at 544e59a)  default: <repo>/third_party/ts-env
#   APPML_DATA  data root: positions, earlier game records, analysis_metric/, analysis_directions/, final_scale/ ...
#                                                                                    default: <repo>/runs/data
#   APPML_CKPT  directory with all 50 checkpoints (r1_*, r2_*, cs_*, cap_*)         default: <repo>/checkpoints
# The original run used one 128-core machine, 110 game workers: 67,500 games in about 8 hours.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
PA=${PA:-$PY}
export PA
D=${APPML_DATA:-$H/../runs/data}/final_scale
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env} CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p $D/logs $D/appendix $D/analysis
cd $H
case "${1:-}" in
plans)  $PY analysis/final_scale/mkplan_final.py --out $D/plans ;;
check)  $PY analysis/final_scale/check_final.py --out $D/check --workers 24 > $D/logs/check.log 2>&1
        $PY analysis/final_scale/replay_final.py --trap off --limit 60 --workers 20 --out $D/check/replay_off60
        $PY analysis/final_scale/replay_final.py --trap soft --limit 60 --workers 20 --out $D/check/replay_soft60
        $PA analysis/final_scale/verify_replay_final.py --off $D/check/replay_off60 --on $D/check/replay_soft60 \
            --out $D/check/verify_replay60.json ;;
resolution) $PA analysis/final_scale/est_resolution.py --boot 400 --out $D/check/est_resolution.json ;;
launch)
  nohup $PY agent/run_games_defcon_cap.py --plan $D/plans/final.json --out-dir $D/games --workers ${2:-110} --resume \
      > $D/logs/games_run.log 2>&1 &
  echo "launched pid $!" ;;
replay)
  nohup $PY analysis/final_scale/replay_final.py --trap soft --workers ${2:-16} --out $D/replay > $D/logs/replay.log 2>&1 &
  echo "launched pid $!" ;;
verify_replay)
  $PA analysis/final_scale/verify_replay_final.py --on $D/replay --out $D/replay/verify.json ;;
metrics)
  mkdir -p $D/metric_final
  $PA analysis/metric_validity/decision_metrics.py --replay $D/replay --out $D/metric_final --procs 12 ;;
appendix1)
  # appendix part 1: directions of the final-player decision-level metric for the capacity nets (no Elo, no games)
  $PA analysis/settled_rescale/appendix_pred.py --dm $D/metric_final/decision_metrics.npz --out $D/appendix/pred_part1.json ;;
scale_only)
  $PA analysis/final_scale/analyze_final.py --scale-only --out $D/analysis > $D/logs/analyze_scale_only.log 2>&1 ;;
validity)
  $PA analysis/final_scale/validity_final.py --dm-final $D/metric_final --elo-final $D/analysis/elo_boot_final.npz \
      --final-scale $D/analysis/final_scale_only.json --out $D/validity > $D/logs/validity.log 2>&1 ;;
appendix2)
  # appendix part 2: Elo calibration of the predictions (standard-size nets only), before the capacity games are read
  $PA analysis/settled_rescale/predict_rescale.py --root $D/validity/root_F --out $D/appendix/final_metrics
  $PA analysis/settled_rescale/predict_rescale.py --root $D/validity/root_G --out $D/appendix/settled_metrics
  $PA analysis/settled_rescale/predict_rescale.py --root $D/validity/root_H --out $D/appendix/original_metrics
  $PA analysis/settled_rescale/appendix_pred.py --dm $D/metric_final/decision_metrics.npz \
      --pred $D/appendix/final_metrics/predictions.json --out $D/appendix/pred_final.json ;;
analyze)
  $PA analysis/final_scale/analyze_final.py --out $D/analysis --pred-final $D/appendix/pred_final.json \
      > $D/logs/analyze.log 2>&1 ;;
behavior)
  $PA analysis/final_scale/trap_summary.py --out $D/analysis/trap_summary.json > $D/logs/trap_summary.log 2>&1 ;;
tables)
  # the English tables and figures of results/final/ (copies and rounds the outputs above; added for the repository)
  $PA analysis/final_scale/export_tables.py --src $D --out $H/../results/final
  $PA analysis/final_scale/make_figures.py ;;
*) echo "usage: $0 plans|check|resolution|launch [w]|replay [w]|verify_replay|metrics|appendix1|scale_only|validity|appendix2|analyze|behavior|tables"; exit 1 ;;
esac
