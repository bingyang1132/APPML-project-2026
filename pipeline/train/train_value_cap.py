"""Capacity study (2026-11-25): train V on cached pool positions with a choice of architecture.

Same recipe and RNG discipline as train_value2.py (BCE on the result, held-out = seed % 10 == 0, input
standardisation over the training rows, OneCycle AdamW, best epoch by held-out log-loss, subset / init / order seeds,
--train-frac draws training games exactly as train_value2 does), so `--arch mlp` with the default recipe and
--seed 0 reproduces r1_N_s0. Differences: rows come from the uncompressed cache written by cap_cache.py (identical
rows and order to train_value2's Xtr) and live on the GPU (minibatch gather on device; same minibatches); every epoch
also scores the held-out set of a second pool and records ECE.

Architectures:
  mlp     ValueMLP of train_value2 (Linear-GELU-Dropout x depth, Linear) -- module names net.0, net.3, ...
  resmlp  stem Linear(dim, h)-GELU-Dropout, then depth-1 pre-LN residual blocks h += Dropout(GELU(Linear(LN(h)))),
          final LN, Linear(h, 1). depth counts hidden Linear layers, as for mlp. --no-ln drops the LayerNorms.
The checkpoint is train_value2's format plus 'arch' (and 'ln'); build_from_ckpt() rebuilds any of them.
common.load_model reads only arch 'mlp' checkpoints (identical to train_value2's); it does NOT know resmlp.
(Docstring corrected after the 2026-11-25 runs; their checkpoints record script sha256 12147849c9d7...)

    CUDA_VISIBLE_DEVICES=0 python train/train_value_cap.py --train-cache <dir>/Nm_train \
        --heldout Nm=<offline_r1/cache>/Nm --heldout S=<offline_r1/cache>/S --out <ckpt dir> --arch resmlp \
        --hidden 1024 --depth 4 --seed 0
"""
from __future__ import annotations

import argparse, hashlib, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_value2 import ValueMLP, auc  # noqa: E402


class ResBlock(nn.Module):
    def __init__(self, h, dropout, ln=True):
        super().__init__()
        self.norm = nn.LayerNorm(h) if ln else nn.Identity()
        self.fc = nn.Linear(h, h)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.act(self.fc(self.norm(x))))


class ResMLP(nn.Module):
    def __init__(self, dim, hidden=512, depth=6, dropout=0.3, ln=True):
        super().__init__()
        self.stem = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout, ln) for _ in range(depth - 1)])
        self.norm = nn.LayerNorm(hidden) if ln else nn.Identity()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.drop(self.act(self.stem(x)))
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h)).squeeze(-1)


def build(arch, dim, hidden, depth, dropout, ln=True):
    if arch == 'mlp':
        return ValueMLP(dim, hidden, depth, dropout)
    if arch == 'resmlp':
        return ResMLP(dim, hidden, depth, dropout, ln)
    raise ValueError(arch)


def build_from_ckpt(ck):
    """Eval-mode network (dropout 0) with the checkpoint's weights."""
    m = build(ck.get('arch', 'mlp'), ck['dim'], ck['hidden'], ck['depth'], 0.0, ck.get('ln', True))
    m.load_state_dict(ck['state_dict'])
    return m.eval()


def ece(y, p, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            e += s.mean() * abs(y[s].mean() - p[s].mean())
    return e


def metrics(y, p):
    q = np.clip(p, 1e-6, 1 - 1e-6); nd = y != 0.5
    return {'n': int(len(y)), 'logloss': round(float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), 5),
            'brier': round(float(np.mean((p - y) ** 2)), 5), 'auc': round(auc(y[nd], p[nd]), 5),
            'ece': round(float(ece(y, p)), 5)}


def to_gpu_chunked(a, dev, chunk=200_000):
    out = torch.empty(a.shape, dtype=torch.float32, device=dev)
    for i in range(0, len(a), chunk):
        out[i:i + chunk] = torch.from_numpy(np.ascontiguousarray(a[i:i + chunk])).to(dev)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-cache', required=True, help='prefix written by cap_cache.py')
    ap.add_argument('--heldout', action='append', required=True,
                    help='name=prefix of <prefix>_heldout_{X,y,meta}.npy; the first one picks the best epoch')
    ap.add_argument('--out', required=True)
    ap.add_argument('--arch', default='mlp', choices=['mlp', 'resmlp'])
    ap.add_argument('--no-ln', action='store_true')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--bs', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--wd', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--subset-seed', type=int, default=None)
    ap.add_argument('--init-seed', type=int, default=None)
    ap.add_argument('--order-seed', type=int, default=None)
    ap.add_argument('--train-frac', type=float, default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    seeds = {k: (getattr(args, f'{k}_seed') if getattr(args, f'{k}_seed') is not None else args.seed)
             for k in ('subset', 'init', 'order')}
    ln = not args.no_ln
    dev = args.device
    t_load = time.perf_counter()
    Xc = np.load(args.train_cache + '_X.npy', mmap_mode='r')
    y = np.load(args.train_cache + '_y.npy'); M = np.load(args.train_cache + '_meta.npy')
    seeds_g = M[:, 0]
    train_games = np.unique(seeds_g)
    if args.train_frac:
        k = int(round(args.train_frac * len(train_games)))
        rs = np.random.default_rng(seeds['subset'])
        use = np.sort(rs.choice(train_games, size=min(k, len(train_games)), replace=False))
        rows = np.nonzero(np.isin(seeds_g, use))[0]
    else:
        use = train_games; rows = np.arange(len(y))
    Xg = to_gpu_chunked(Xc, dev)
    rows_g = torch.from_numpy(rows).to(dev)
    ytr = torch.from_numpy(y[rows]).to(dev)
    # mean / std over the training rows (float64 accumulation, unbiased std as torch.std)
    s1 = torch.zeros(Xg.shape[1], dtype=torch.float64, device=dev); s2 = torch.zeros_like(s1)
    for i in range(0, len(rows), 200_000):
        xb = Xg[rows_g[i:i + 200_000]].double(); s1 += xb.sum(0); s2 += (xb * xb).sum(0)
    n = len(rows); mean64 = s1 / n
    std64 = torch.sqrt(torch.clamp((s2 - n * mean64 ** 2) / (n - 1), min=0))
    mean = mean64.float(); std = std64.float() + 1e-3
    hos = {}
    for s in args.heldout:
        name, pre = s.split('=', 1)
        Xh = np.load(pre + '_heldout_X.npy', mmap_mode='r')
        hos[name] = ((to_gpu_chunked(Xh, dev) - mean) / std, np.load(pre + '_heldout_y.npy'),
                     np.load(pre + '_heldout_meta.npy'))
    first = args.heldout[0].split('=', 1)[0]
    print(f'train {n} rows ({len(use)} games), held out {[(k, len(v[1])) for k, v in hos.items()]}, '
          f'dim {Xg.shape[1]}, seeds {seeds}, load {time.perf_counter() - t_load:.0f}s', flush=True)
    torch.manual_seed(seeds['init'])
    model = build(args.arch, Xg.shape[1], args.hidden, args.depth, args.dropout, ln).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(seeds['order'])
    torch.cuda.manual_seed_all(seeds['order'])
    order_gen = torch.Generator().manual_seed(seeds['order'])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(n / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss()
    report = {'train_cache': args.train_cache, 'train': int(n), 'train_games': int(len(use)), 'seeds': seeds,
              'arch': args.arch, 'ln': ln, 'params': int(n_params), 'epochs': []}
    t0 = time.perf_counter()
    best = (float('inf'), None, None, 0)

    def predict_all(X):
        with torch.no_grad():
            return torch.cat([torch.sigmoid(model(X[i:i + 8192])) for i in range(0, len(X), 8192)]).cpu().numpy()

    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(n, generator=order_gen).to(dev); tot = 0.0
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]
            xb = (Xg[rows_g[idx]] - mean) / std; yb = ytr[idx]
            loss = lossf(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
        model.eval()
        rec = {'epoch': ep + 1, 'train_logloss': round(tot / n, 5), 'minutes': round((time.perf_counter() - t0) / 60, 2)}
        preds = {}
        for name, (Xh, yh, _) in hos.items():
            preds[name] = predict_all(Xh); rec[name] = metrics(yh, preds[name])
        report['epochs'].append(rec); print(json.dumps(rec), flush=True)
        ll = rec[first]['logloss']
        if ll < best[0]:
            best = (ll, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, preds, ep + 1)
    model.load_state_dict(best[1])
    report['best_logloss'] = best[0]; report['best_epoch'] = best[3]
    report['minutes'] = round((time.perf_counter() - t0) / 60, 2)
    here = Path(__file__).resolve()
    recipe = {k: getattr(args, k) for k in ('arch', 'epochs', 'bs', 'lr', 'hidden', 'depth', 'dropout', 'wd',
                                            'train_frac')}
    recipe['ln'] = ln
    extra = {'seeds': seeds, 'recipe': recipe, 'train_cache': args.train_cache,
             'train_cache_json': json.load(open(args.train_cache + '.json'))['files'][:1] + ['...'],
             'train_games': int(len(use)),
             'train_game_seeds_sha256': hashlib.sha256(np.asarray(use, np.int64).tobytes()).hexdigest(),
             'script_sha256': hashlib.sha256(here.read_bytes()).hexdigest(),
             'ts_lab_commit': subprocess.run(['git', '-C', str(here.parents[3]), 'rev-parse', 'HEAD'],
                                             capture_output=True, text=True).stdout.strip(),
             'params': int(n_params), 'best_epoch': best[3], 'best_logloss': best[0], 'created': time.strftime('%F %T')}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(), 'dim': int(Xg.shape[1]),
                'hidden': args.hidden, 'depth': args.depth, 'arch': args.arch, 'ln': ln, 'feat_dim': int(Xg.shape[1]),
                'feat_idx': None, 'aux': False, 'extra': extra}, out / 'value.pt')
    (out / 'model.json').write_text(json.dumps({'kind': 'torch_mlp', 'file': 'value.pt', 'name': out.name,
                                                'meta': {'seeds': seeds}}, indent=1))
    report['extra'] = extra
    json.dump(report, open(out / 'report.json', 'w'), indent=1)
    print('saved', out, 'best epoch', best[3], best[0])


if __name__ == '__main__':
    main()
