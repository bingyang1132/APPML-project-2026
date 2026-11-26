"""Train V(s) -> P(observer wins) on v2 position shards, with the three random sources seeded separately.

Copied from ts-eval oracle/train_value.py (release 6d8d17b): same model (ValueMLP = GELU MLP, module names net.0,
net.3, ...), loss (BCE on the game result, draw = 0.5), held-out split (game seed % --holdout-mod == 0, fixed, never
subsampled), terminal states dropped, input standardisation, OneCycle AdamW, best epoch by held-out log-loss, and
the checkpoint format (common.load_model / value_model.Value read it). v2 changes:

  * three seeds, each its own generator (so the variance of a recipe can be split by source):
      --subset-seed  which training games are used when --train-games / --train-frac subsample them
      --init-seed    torch.manual_seed before the network is built (weight initialisation)
      --order-seed   minibatch order (torch.Generator for randperm) and dropout masks (global torch RNG after init)
    --seed S sets all three to S unless given individually.
  * the seeds, the data files (with sizes), the training games used and the git/engine provenance are written into
    the checkpoint (`extra`, read by common.TorchMLP into .meta) and report.json;
  * shards are v2 position files (X float32; .npz, compressed or not) or old float16 ones; X is assembled into one
    preallocated float32 array (no float16 rounding anywhere);
  * default recipe = the V2 recipe: --hidden 512 --depth 2 --dropout 0.3 --wd 1e-3 --epochs 3 --lr 1e-3 --bs 2048.

    PY=python   # numpy + torch; run from <repo>/pipeline
    CUDA_VISIBLE_DEVICES=0 $PY train/train_value2.py --shards '../runs/data/positions/S/pos_*.npz' \
        --out ../runs/checkpoints/S_s0 --seed 0
"""
from __future__ import annotations

import argparse, glob, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class ValueMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 1024, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers, d = [], dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def auc(y_true, y_score):
    order = np.argsort(y_score, kind='stable')
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    pos = y_true > 0.5; n1 = pos.sum(); n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(y, p):
    eps = 1e-6; p = np.clip(p, eps, 1 - eps)
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {'n': int(len(y)), 'logloss': round(ll, 4), 'brier': round(float(np.mean((p - y) ** 2)), 4),
            'auc': round(auc(y[y != 0.5], p[y != 0.5]), 4) if (y != 0.5).sum() else float('nan'),
            'base_rate': round(float(y.mean()), 3)}


def _keep(m, keep_terminal, include=None, max_turn=None):
    keep = np.ones(len(m), bool) if keep_terminal else (m[:, 7] == 0)
    if include is not None:
        keep &= np.isin(m[:, 0], include)
    if max_turn is not None:
        keep &= m[:, 2] <= max_turn
    return keep


def load_shards(files, keep_terminal, include=None, max_turn=None):
    """One pass for sizes (meta / y only), one pass filling a preallocated float32 X."""
    sizes, metas, ys = [], [], []
    for f in files:
        with np.load(f) as z:
            m = z['meta']; y = z['y']
        keep = _keep(m, keep_terminal, include, max_turn)
        sizes.append(int(keep.sum())); metas.append(m[keep]); ys.append(y[keep])
    n = sum(sizes)
    with np.load(files[0]) as z:
        dim = int(z['X'].shape[1])
    X = np.empty((n, dim), np.float32)
    i = 0
    for f, s in zip(files, sizes):
        with np.load(f) as z:
            m = z['meta']
            keep = _keep(m, keep_terminal, include, max_turn)
            X[i:i + s] = z['X'][keep]
        i += s
        print(f'loaded {f} {s}', flush=True)
    return X, np.concatenate(ys).astype(np.float32), np.concatenate(metas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', nargs='+', default=[])
    ap.add_argument('--shard-list', action='append', default=[],
                    help='text file, one shard path per line (a frozen snapshot of a growing pool); repeatable')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--bs', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--wd', type=float, default=1e-3)
    ap.add_argument('--holdout-mod', type=int, default=10)
    ap.add_argument('--keep-terminal', action='store_true')
    ap.add_argument('--seed', type=int, default=0, help='default for the three seeds below')
    ap.add_argument('--subset-seed', type=int, default=None)
    ap.add_argument('--init-seed', type=int, default=None)
    ap.add_argument('--order-seed', type=int, default=None)
    ap.add_argument('--train-games', type=int, default=None, help='use this many training games (subset-seed draws them)')
    ap.add_argument('--train-frac', type=float, default=None, help='or this fraction of the training games')
    ap.add_argument('--train-positions', type=int, default=None,
                    help='or: training games in a --subset-seed random order until this many training positions')
    ap.add_argument('--include-seeds', default=None,
                    help='.npy of game seeds: keep only these games (training AND held-out; round 2 S_nosui)')
    ap.add_argument('--max-turn', type=int, default=None,
                    help='keep only positions of turn <= this (training AND held-out; label unchanged; round 2 N_early)')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    seeds = {k: (getattr(args, f'{k}_seed') if getattr(args, f'{k}_seed') is not None else args.seed)
             for k in ('subset', 'init', 'order')}
    files = sorted(sum([glob.glob(s) for s in args.shards], []) +
                   [l.strip() for f in args.shard_list for l in open(f) if l.strip()])
    files = [f for f in files if not f.endswith('.tmp.npz')]
    if not files:
        raise SystemExit('no shard matches')
    include = np.load(args.include_seeds) if args.include_seeds else None
    X, y, M = load_shards(files, args.keep_terminal, include, args.max_turn)
    seeds_g = M[:, 0]; held = (seeds_g % args.holdout_mod) == 0
    train_games = np.unique(seeds_g[~held])
    if args.train_games or args.train_frac:
        k = args.train_games or int(round(args.train_frac * len(train_games)))
        rs = np.random.default_rng(seeds['subset'])
        use = np.sort(rs.choice(train_games, size=min(k, len(train_games)), replace=False))
        tr = (~held) & np.isin(seeds_g, use)
    elif args.train_positions:
        rs = np.random.default_rng(seeds['subset'])
        perm = rs.permutation(train_games)
        cnt = dict(zip(*np.unique(seeds_g[~held], return_counts=True)))
        cum = np.cumsum([cnt[g] for g in perm])
        k = min(int(np.searchsorted(cum, args.train_positions)) + 1, len(perm))
        use = np.sort(perm[:k]); tr = (~held) & np.isin(seeds_g, use)
    else:
        use = train_games; tr = ~held
    print(f'{len(y)} positions, train {tr.sum()} ({len(use)} games), held out {held.sum()} '
          f'({len(np.unique(seeds_g[held]))} games), dim {X.shape[1]}, seeds {seeds}', flush=True)
    dev = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    Xtr = torch.from_numpy(X[tr]); ytr = torch.from_numpy(y[tr])
    Xte = torch.from_numpy(X[held]); yte = y[held]; Mte = M[held]
    del X
    mean = Xtr.mean(0); std = Xtr.std(0) + 1e-3
    Xte = ((Xte - mean) / std).to(dev)
    torch.manual_seed(seeds['init'])
    model = ValueMLP(Xtr.shape[1], args.hidden, args.depth, args.dropout).to(dev)
    torch.manual_seed(seeds['order'])                    # dropout masks
    if dev.startswith('cuda'):
        torch.cuda.manual_seed_all(seeds['order'])
    order_gen = torch.Generator().manual_seed(seeds['order'])  # minibatch order
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(ytr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss()
    mean_d, std_d = mean.to(dev), std.to(dev)
    report = {'files': files, 'positions': int(len(y)), 'train': int(tr.sum()), 'held_out': int(held.sum()),
              'seeds': seeds, 'train_games': int(len(use)), 'epochs': []}
    t0 = time.perf_counter()
    best = (float('inf'), None, None, 0)
    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(len(ytr), generator=order_gen); tot = 0.0
        for i in range(0, len(ytr), args.bs):
            idx = perm[i:i + args.bs]
            xb = ((Xtr[idx].to(dev, non_blocking=True)) - mean_d) / std_d; yb = ytr[idx].to(dev)
            loss = lossf(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(model(Xte[i:i + 8192])) for i in range(0, len(Xte), 8192)]).cpu().numpy()
        m = metrics(yte, p); m['train_logloss'] = round(tot / len(ytr), 4); m['epoch'] = ep + 1
        report['epochs'].append(m); print(m, flush=True)
        if m['logloss'] < best[0]:
            best = (m['logloss'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, p, ep + 1)
    model.load_state_dict(best[1]); p = best[2]
    report['best_logloss'] = best[0]; report['best_epoch'] = best[3]
    by = {}
    for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 10)):
        sel = (Mte[:, 2] >= lo) & (Mte[:, 2] <= hi)
        if sel.sum():
            by[f'turn{lo}-{hi}'] = metrics(yte[sel], p[sel])
    report['by'] = by; report['minutes'] = round((time.perf_counter() - t0) / 60, 1)
    here = Path(__file__).resolve()
    extra = {'seeds': seeds, 'recipe': {k: getattr(args, k) for k in ('epochs', 'bs', 'lr', 'hidden', 'depth', 'dropout',
                                                                     'wd', 'holdout_mod', 'keep_terminal',
                                                                     'train_games', 'train_frac', 'train_positions',
                                                                     'include_seeds', 'max_turn')},
             'files': [{'path': f, 'bytes': os.path.getsize(f)} for f in files], 'train_games': int(len(use)),
             'train_game_seeds_sha256': hashlib.sha256(np.asarray(use, np.int64).tobytes()).hexdigest(),
             'script_sha256': hashlib.sha256(here.read_bytes()).hexdigest(),
             'code_commit': subprocess.run(['git', '-C', str(here.parent), 'rev-parse', 'HEAD'], capture_output=True,
                                           text=True).stdout.strip(),
             'best_epoch': best[3], 'best_logloss': best[0], 'created': time.strftime('%F %T')}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'mean': mean, 'std': std, 'dim': int(Xtr.shape[1]), 'hidden': args.hidden,
                'depth': args.depth, 'feat_dim': int(Xtr.shape[1]), 'feat_idx': None, 'aux': False, 'extra': extra},
               out / 'value.pt')
    (out / 'model.json').write_text(json.dumps({'kind': 'torch_mlp', 'file': 'value.pt', 'name': out.name,
                                                'meta': {'seeds': seeds}}, indent=1))
    report['extra'] = extra
    json.dump(report, open(out / 'report.json', 'w'), indent=1)
    print(json.dumps(by, indent=1)); print('saved', out, 'seeds', seeds)


if __name__ == '__main__':
    main()
