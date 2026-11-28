"""Capacity study (2026-11-25): offline metrics + CPU forward cost of V checkpoints (any train_value_cap arch).

Metrics per (model, pool) as eval_offline_r1.py (held-out = seed % 10 == 0, non-terminal; log-loss, Brier, AUC without
draws, ECE 15 bins; also by turn band 1-3 / 4-7 / 8-10), read from its held-out cache. Cost: parameter count and
the median wall time of one forward of a 64-row batch on CPU with torch.set_num_threads(1) (standardisation +
network + sigmoid, numpy in / out as common.TorchMLP.predict does), median over --reps blocks of 200 calls.

    CUDA_VISIBLE_DEVICES=0 python train/eval_offline_cap.py --cache <offline_r1/cache> --models <ckpt dirs> --out <csv>
"""
from __future__ import annotations

import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_value_cap import build_from_ckpt, metrics  # noqa: E402

BANDS = {'all': (1, 10), 't1-3': (1, 3), 't4-7': (4, 7), 't8-10': (8, 10)}


def predict(net, mean, std, X, dev):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 65536):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + 65536])).to(dev)
            out.append(torch.sigmoid(net((x - mean) / std)).cpu().numpy())
    return np.concatenate(out)


def cpu_ms(ck, X64, reps):
    torch.set_num_threads(1)
    net = build_from_ckpt(ck); mean = torch.as_tensor(ck['mean']).float(); std = torch.as_tensor(ck['std']).float()
    f = lambda: torch.sigmoid(net((torch.from_numpy(X64) - mean) / std)).numpy()  # noqa: E731
    with torch.no_grad():
        for _ in range(50):
            f()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            for _ in range(200):
                f()
            ts.append((time.perf_counter() - t) / 200 * 1e3)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='dir with <pool>_heldout_{X,y,meta}.npy')
    ap.add_argument('--pools', nargs='+', default=['Nm', 'S'])
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=7)
    ap.add_argument('--no-timing', action='store_true')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    c = Path(args.cache)
    pools = {p: (np.load(c / f'{p}_heldout_X.npy', mmap_mode='r'), np.load(c / f'{p}_heldout_y.npy'),
                 np.load(c / f'{p}_heldout_meta.npy')) for p in args.pools}
    X64 = np.ascontiguousarray(pools[args.pools[0]][0][:64]).astype(np.float32)
    rows = []
    for d in args.models:
        ck = torch.load(str(Path(d) / 'value.pt'), map_location='cpu', weights_only=False)
        rep = json.load(open(Path(d) / 'report.json'))
        net = build_from_ckpt(ck).to(dev); mean, std = ck['mean'].float().to(dev), ck['std'].float().to(dev)
        rc = (ck.get('extra') or {}).get('recipe', {})
        base = {'model': Path(d).name, 'arch': ck.get('arch', 'mlp'), 'hidden': ck['hidden'], 'depth': ck['depth'],
                'dropout': rc.get('dropout'), 'epochs': rc.get('epochs'), 'train_frac': rc.get('train_frac'),
                'params': sum(v.numel() for k, v in ck['state_dict'].items() if 'running' not in k),
                'train_positions': rep['train'], 'train_games': rep['train_games'], 'best_epoch': rep['best_epoch'],
                **{f'seed_{k}': v for k, v in rep['seeds'].items()}}
        if not args.no_timing:
            base['cpu_ms_b64'] = round(cpu_ms(ck, X64, args.reps), 4)
        for pn, (X, y, m) in pools.items():
            p = predict(net, mean, std, X, dev)
            r = dict(base, pool=pn)
            for b, (lo, hi) in BANDS.items():
                sel = (m[:, 2] >= lo) & (m[:, 2] <= hi)
                for k, v in metrics(y[sel], p[sel]).items():
                    r[k if b == 'all' else f'{k}_{b}'] = v
            rows.append(r); print(json.dumps(r), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
