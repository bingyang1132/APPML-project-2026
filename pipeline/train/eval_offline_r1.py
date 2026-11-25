"""Round-1 offline metrics of V checkpoints on the held-out games of each position pool (cross evaluation).

Held-out = game seed % 10 == 0, non-terminal positions (train_value2.py's split, never trained on by any model:
--train-frac / subset only subsample the training games). Metrics per (model, pool): n, log-loss, Brier, AUC (draws
excluded), ECE (15 equal-width bins, draws as y = 0.5), and the same by turn band (1-3, 4-7, 8-10).
Held-out arrays are cached as <cache>/<pool>_heldout_{X,y,meta}.npy.

    CUDA_VISIBLE_DEVICES=0 python train/eval_offline_r1.py --pool S=<dir> --pool Nm=<dir> --models <ckpt dirs...> \
        --out <csv> --cache <dir>
"""
from __future__ import annotations

import argparse, csv, glob, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_value2 import auc  # noqa: E402

BANDS = {'all': (1, 10), 't1-3': (1, 3), 't4-7': (4, 7), 't8-10': (8, 10)}


def heldout(name, d, cache: Path):
    fx, fy, fm = (cache / f'{name}_heldout_{k}.npy' for k in ('X', 'y', 'meta'))
    if fx.exists():
        return np.load(fx, mmap_mode='r'), np.load(fy), np.load(fm)
    Xs, ys, ms = [], [], []
    for f in sorted(glob.glob(f'{d}/pos_*.npz')):
        with np.load(f) as z:
            m = z['meta']; sel = (m[:, 0] % 10 == 0) & (m[:, 7] == 0)
            if sel.any():
                Xs.append(z['X'][sel]); ys.append(z['y'][sel]); ms.append(m[sel])
    X = np.concatenate(Xs).astype(np.float32); y = np.concatenate(ys); m = np.concatenate(ms)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(fx, X); np.save(fy, y); np.save(fm, m)
    return X, y, m


def ece(y, p, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            e += s.mean() * abs(y[s].mean() - p[s].mean())
    return e


def metrics(y, p):
    q = np.clip(p, 1e-6, 1 - 1e-6)
    nd = y != 0.5
    return {'n': int(len(y)), 'logloss': float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
            'brier': float(np.mean((p - y) ** 2)), 'auc': auc(y[nd], p[nd]) if nd.sum() else float('nan'),
            'ece': ece(y, p)}


def predict(ck, X, dev):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train_value2 import ValueMLP
    c = torch.load(str(Path(ck) / 'value.pt'), map_location='cpu', weights_only=False)
    m = ValueMLP(c['dim'], c['hidden'], c['depth'], 0.0); m.load_state_dict(c['state_dict']); m.to(dev).eval()
    mean, std = c['mean'].to(dev), c['std'].to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 65536):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + 65536])).to(dev)
            out.append(torch.sigmoid(m((x - mean) / std)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', action='append', required=True, help='name=dir')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', required=True)
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    pools = {}
    for s in args.pool:
        name, d = s.split('=', 1)
        pools[name] = heldout(name, d, Path(args.cache))
        print(name, 'held-out', len(pools[name][1]), flush=True)
    rows = []
    for ck in args.models:
        rep = json.load(open(Path(ck) / 'report.json'))
        for pn, (X, y, m) in pools.items():
            p = predict(ck, X, dev)
            r = {'model': Path(ck).name, 'pool': pn, 'train_positions': rep['train'], 'train_games': rep['train_games'],
                 'best_epoch': rep['best_epoch'], **{f'seed_{k}': v for k, v in rep['seeds'].items()}}
            for b, (lo, hi) in BANDS.items():
                sel = (m[:, 2] >= lo) & (m[:, 2] <= hi)
                for k, v in metrics(y[sel], p[sel]).items():
                    r[f'{k}' if b == 'all' else f'{k}_{b}'] = round(v, 5) if isinstance(v, float) else v
            rows.append(r); print(json.dumps(r), flush=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
