"""Metric-validity study, part A/B1: held-out metrics of every model from the stored predictions.

Inputs: analysis_directions/preds (78 models, y / meta) and analysis_metric/preds (models added by preds_extra.py).
Per pool (S, Nm, V1, V1f) and per turn band (1-3, 4-7, 8-10): log-loss, Brier, AUC (draws excluded), ECE (15 bins);
merged sets with equal pool weights (all four pools; Nm + V1 + V1f); seat complementarity |p(USSR view) + p(USA view) - 1|.
For the bootstrap the per-game sums (log-loss, Brier, complementarity) are kept: <out>/heldout_games.npz.

    python analysis/metric_validity/heldout_metrics.py --out <data>/analysis_metric
"""
from __future__ import annotations

import os
import argparse, json
from pathlib import Path

import numpy as np

D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
OLD = D / 'analysis_directions' / 'preds'
POOLS = ['S', 'Nm', 'V1', 'V1f']
BANDS = {'all': (1, 10), 'early': (1, 3), 'mid': (4, 7), 'late': (8, 10)}
MERGED = {'M4': ['S', 'Nm', 'V1', 'V1f'], 'M3': ['Nm', 'V1', 'V1f']}


def ll_vec(p, y):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def wauc(p, y, w):
    """Weighted AUC (Mann-Whitney with weights), draws excluded, ties count 1/2."""
    m = y != 0.5
    p, y, w = p[m], y[m], w[m]
    o = np.argsort(p, kind='mergesort'); p, y, w = p[o], y[o], w[o]
    pos = y == 1
    # group ties
    _, start, cnt = np.unique(p, return_index=True, return_counts=True)
    wn = np.where(~pos, w, 0.0); wp = np.where(pos, w, 0.0)
    gn = np.add.reduceat(wn, start); gp = np.add.reduceat(wp, start)
    below = np.cumsum(gn) - gn
    num = np.sum(gp * (below + 0.5 * gn))
    return float(num / (wp.sum() * wn.sum()))


def wece(p, y, w, nb=15):
    idx = np.clip((p * nb).astype(int), 0, nb - 1)
    W = np.bincount(idx, weights=w, minlength=nb)
    P = np.bincount(idx, weights=w * p, minlength=nb); Y = np.bincount(idx, weights=w * y, minlength=nb)
    ok = W > 0
    return float(np.sum(np.abs(P[ok] - Y[ok])) / W.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    m_old = json.load(open(OLD / 'models.json')); m_new = json.load(open(out / 'preds' / 'models.json'))
    models = m_old + m_new
    data = {}
    for p in POOLS:
        P = np.concatenate([np.load(OLD / f'{p}_pred.npy'), np.load(out / 'preds' / f'{p}_pred.npy')]).astype(np.float64)
        y = np.load(OLD / f'{p}_y.npy').astype(np.float64); meta = np.load(OLD / f'{p}_meta.npy')
        data[p] = (P, y, meta)
    res = {'models': models, 'pools': {}, 'merged': {}, 'n': {}}
    games = {}
    for p in POOLS:
        P, y, meta = data[p]
        turn = meta[:, 2]
        g_u, g_inv = np.unique(meta[:, 0], return_inverse=True)
        games[f'{p}_ngames'] = len(g_u)
        res['pools'][p] = {}
        for b, (lo, hi) in BANDS.items():
            sel = (turn >= lo) & (turn <= hi)
            res['n'][f'{p}|{b}'] = int(sel.sum())
            L = ll_vec(P[:, sel], y[sel]); B = (P[:, sel] - y[sel]) ** 2
            w = np.ones(sel.sum())
            res['pools'][p][b] = {
                'logloss': L.mean(1).tolist(), 'brier': B.mean(1).tolist(),
                'auc': [wauc(P[i, sel], y[sel], w) for i in range(len(models))],
                'ece': [wece(P[i, sel], y[sel], w) for i in range(len(models))]}
            gi = g_inv[sel]
            games[f'{p}|{b}|cnt'] = np.bincount(gi, minlength=len(g_u)).astype(np.float64)
            games[f'{p}|{b}|ll'] = np.stack([np.bincount(gi, weights=L[i], minlength=len(g_u)) for i in range(len(models))])
            games[f'{p}|{b}|brier'] = np.stack([np.bincount(gi, weights=B[i], minlength=len(g_u)) for i in range(len(models))])
        # seat complementarity: rows come in (seed, step) pairs, one per perspective
        key = meta[:, 0].astype(np.int64) * 100000 + meta[:, 1]
        o = np.lexsort((meta[:, 3], key))
        k2 = key[o].reshape(-1, 2)
        assert np.all(k2[:, 0] == k2[:, 1]) and np.all(meta[o, 3].reshape(-1, 2) == [0, 1])
        Ps = P[:, o].reshape(len(models), -1, 2)
        dev = np.abs(Ps.sum(2) - 1)
        gp = g_inv[o].reshape(-1, 2)[:, 0]
        res['pools'][p]['all']['seat_dev'] = dev.mean(1).tolist()
        games[f'{p}|pair_cnt'] = np.bincount(gp, minlength=len(g_u)).astype(np.float64)
        games[f'{p}|seat_dev'] = np.stack([np.bincount(gp, weights=dev[i], minlength=len(g_u)) for i in range(len(models))])
    # merged sets with equal pool weights (metrics are pool-weighted; AUC / ECE on the weighted union)
    for mname, pools in MERGED.items():
        res['merged'][mname] = {}
        for b, (lo, hi) in BANDS.items():
            o = {}
            o['logloss'] = np.mean([res['pools'][p][b]['logloss'] for p in pools], 0).tolist()
            o['brier'] = np.mean([res['pools'][p][b]['brier'] for p in pools], 0).tolist()
            Ps, ys, ws = [], [], []
            for p in pools:
                P, y, meta = data[p]
                sel = (meta[:, 2] >= lo) & (meta[:, 2] <= hi)
                Ps.append(P[:, sel]); ys.append(y[sel]); ws.append(np.full(sel.sum(), 1.0 / sel.sum()))
            Pc = np.concatenate(Ps, 1); yc = np.concatenate(ys); wc = np.concatenate(ws)
            o['auc'] = [wauc(Pc[i], yc, wc) for i in range(len(models))]
            o['ece'] = [wece(Pc[i], yc, wc) for i in range(len(models))]
            if b == 'all':
                o['seat_dev'] = np.mean([res['pools'][p]['all']['seat_dev'] for p in pools], 0).tolist()
            res['merged'][mname][b] = o
    json.dump(res, open(out / 'heldout_metrics.json', 'w'))
    np.savez_compressed(out / 'heldout_games.npz', models=np.array(models), **games)
    i = models.index('r1_N_s0')
    print('check r1_N_s0 Nm logloss', res['pools']['Nm']['all']['logloss'][i], 'auc', res['pools']['Nm']['all']['auc'][i])


if __name__ == '__main__':
    main()
