"""Metric-validity study: GPU forward pass of the checkpoints that are missing from analysis_directions/preds.

Same held-out caches, same loader, same batch size as analysis/directions/offline_preds.py (no training, no games).
Models: the 10 common-scale models trained on 2026-11-26 (cs_Smatch_s0-4, cs_V1fonly_s0-4) and every cap_* checkpoint
not already in analysis_directions/preds/models.json (only for the optional capacity predictions).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python analysis/metric_validity/preds_extra.py \
        --out <data>/analysis_metric/preds

Writes <out>/models.json and <out>/<pool>_pred.npy (float32 [n_models, n]); y / meta / feat stay in
analysis_directions/preds (identical row order: the same cache files are read in order).
"""
from __future__ import annotations

import os
import argparse, json, sys, time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_load  # noqa: E402

CK = Path(os.environ.get('APPML_CKPT', Path(__file__).resolve().parents[3] / 'checkpoints'))
CACHE = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'offline_r2' / 'cache'
OLD = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'analysis_directions' / 'preds'
POOLS = ['Nm', 'S', 'V1', 'V1f']


def model_list():
    have = set(json.load(open(OLD / 'models.json')))
    ms = [f'cs_Smatch_s{i}' for i in range(5)] + [f'cs_V1fonly_s{i}' for i in range(5)]
    ms += sorted(p.name for p in CK.glob('cap_*') if p.name not in have)
    return [m for m in ms if (CK / m).exists() and m not in have]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ms = model_list()
    json.dump(ms, open(out / 'models.json', 'w'))
    print(len(ms), 'models', flush=True)
    models = [mv_load.load(CK / m, device='cuda', batch=65536) for m in ms]
    for p in POOLS:
        t0 = time.time()
        X = np.load(CACHE / f'{p}_heldout_X.npy', mmap_mode='r')
        y = np.load(CACHE / f'{p}_heldout_y.npy')
        assert np.array_equal(y, np.load(OLD / f'{p}_y.npy')), p
        P = np.zeros((len(ms), len(y)), np.float32)
        step = 200000
        for i in range(0, len(y), step):
            xb = np.ascontiguousarray(X[i:i + step], dtype=np.float32)
            for j, m in enumerate(models):
                P[j, i:i + len(xb)] = m.predict(xb)
        np.save(out / f'{p}_pred.npy', P)
        print(p, len(y), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
