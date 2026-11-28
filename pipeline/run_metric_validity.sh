#!/bin/bash
# Inputs of the metric analysis (2026-11-26 / 27), collected from the original command lists into one script.
# run_final_scale.sh (validity, appendix2) reads these outputs:
#   $APPML_DATA/analysis_directions/replay/   the 20,000 decision points (sample.json + rebuilt positions)
#   $APPML_DATA/analysis_metric/              held-out predictions and metrics, decision metrics (original reading)
#   $APPML_DATA/settled_rescale/metric_settled/  decision metrics with the settled reading (one comparison column)
# Steps (in this order):
#   decisions      analysis/directions/replay_decisions.py: draw 20,000 own-side decision points uniformly from the
#                  per-decision logs of the head-to-head games of two recipes (Nm + equal SafeGreedy, Nm + full
#                  self-play; 2,000 per group), rebuild each from its stored history and score it; verify_replay.py
#   heldout_preds  analysis/directions/offline_preds.py + analysis/metric_validity/preds_extra.py: GPU forward passes
#                  of every net on the held-out positions of the four pools (caches from train/eval_offline_r1.py)
#   heldout        analysis/metric_validity/heldout_metrics.py: log-loss / AUC / Brier / ECE per pool and pooled
#   replay_extra   analysis/metric_validity/replay_extra.py: the same decision points, 24 samples per stochastic
#                  option, 67 nets; verify_replay_extra.py
#   metrics        analysis/metric_validity/decision_metrics.py: agreement, per-move regret, ranking correlations
#   elo_boot       analysis/metric_validity/elo_boot.py (strength of the earlier scale; used only as a comparison)
#   validity       analysis/metric_validity/validity.py, report.py, posthoc.py
#   settled        analysis/settled_rescale/replay_settled.py --settled 1 + verify + decision_metrics.py
#   cost           analysis/metric_validity/cost_timing.py: scoring cost per net (CPU 1 thread, GPU)
# Environment: PY (torch), PA (analysis; default $PY), TS_ENV_DIR (default <repo>/third_party/ts-env),
#              APPML_DATA (default <repo>/runs/data), APPML_CKPT (default <repo>/checkpoints; needs all nets)
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
PA=${PA:-$PY}
DD=${APPML_DATA:-$H/../runs/data}
DIR=$DD/analysis_directions
D=$DD/analysis_metric
S=$DD/settled_rescale
export TS_ENV_DIR=${TS_ENV_DIR:-$H/../third_party/ts-env} CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p $DIR $D $S/logs
cd $H
case "${1:-}" in
decisions)
  $PY analysis/directions/replay_decisions.py --n 20000 --workers ${2:-16} --out $DIR/replay
  $PA analysis/directions/verify_replay.py $DIR/replay $DIR/replay/verify.json ;;
heldout_preds)
  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY analysis/directions/offline_preds.py --out $DIR/preds
  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY analysis/metric_validity/preds_extra.py --out $D/preds ;;
heldout)
  $PA analysis/metric_validity/heldout_metrics.py --out $D ;;
replay_extra)
  $PY analysis/metric_validity/replay_extra.py --workers ${2:-14} --out $D/replay
  $PA analysis/metric_validity/verify_replay_extra.py $D/replay $D/replay/verify.json ;;
metrics)
  $PA analysis/metric_validity/decision_metrics.py --replay $D/replay --out $D ;;
elo_boot)
  $PA analysis/metric_validity/elo_boot.py --out $D/elo_boot.npz ;;
validity)
  $PA analysis/metric_validity/validity.py --root $D --boot 1000
  $PA analysis/metric_validity/report.py --root $D
  $PA analysis/metric_validity/posthoc.py --root $D ;;
settled)
  $PY analysis/settled_rescale/replay_settled.py --settled 1 --workers ${2:-20} --out $S/replay > $S/logs/replay.log 2>&1
  $PA analysis/settled_rescale/verify_replay_settled.py --on $S/replay --out $S/replay/verify.json
  mkdir -p $S/metric_settled
  $PA analysis/metric_validity/decision_metrics.py --replay $S/replay --out $S/metric_settled --procs 12 ;;
cost)
  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY analysis/metric_validity/cost_timing.py $D/cost_timing.json ;;
*) echo "usage: $0 decisions [w]|heldout_preds|heldout|replay_extra [w]|metrics|elo_boot|validity|settled [w]|cost"; exit 1 ;;
esac
