"""Bitwise probe of the value-net forward and the featurizer on this machine (cross-machine consistency check).

    python remote/probe_value.py --out <dir> [--models r1_N_s0 r1_S_s0] [--games 3] [--x <X.npy from eda03>]

Replays the first --games recorded games of games_r1/b_N_s0 (seed + history are copied into the out dir as
probe_games.json on eda03, and read from there on a node: pass --games-json), featurizes every position for both
sides, and evaluates each model on the rows in batch shapes the value player uses (1 row, chunks of 2..40 rows,
all rows). Writes X.npy (this machine's features), pred_<model>.npz and probe.json (sha256 of every array). Compare
two machines' dirs with --compare A B.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse, hashlib, json, random, sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import node_run  # noqa: E402,F401  (sys.path and engine setup)
import numpy as np  # noqa: E402


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def chunks(n, seed=0):
    rng = random.Random(seed); i = 0; out = []
    while i < n:
        k = rng.randint(2, 40); out.append((i, min(n, i + k))); i += k
    return out


def run(args):
    import torch
    torch.set_num_threads(1)
    from twilight import Game, Side
    from features2 import featurize
    import common
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.games_json:
        games = json.load(open(args.games_json))
    else:
        ref = Path(os.environ.get('APPML_DATA', HERE.parents[1] / 'runs' / 'data')) / 'games_r1' / 'b_N_s0.log.jsonl'
        games = []
        for l in open(ref):
            d = json.loads(l); games.append({'seed': d['seed'], 'history': d['history']})
            if len(games) >= args.games:
                break
        (out / 'probe_games.json').write_text(json.dumps(games))
    rows = []
    for g in games:
        game = Game(seed=g['seed'])
        for a in g['history']:
            if game.decision is None:
                break
            if len(rows) < args.max_rows:
                for s in (Side.USSR, Side.USA):
                    rows.append(featurize(game, s).reshape(-1))
            game.step(next(o for o in game.decision.options if o.key == a))
    X = np.stack(rows).astype(np.float32)
    np.save(out / 'X.npy', X)
    Xin = np.load(args.x) if args.x else X
    info = {'n_rows': len(X), 'X_sha': sha(X), 'Xin_sha': sha(Xin), 'torch': torch.__version__,
            'cap': torch.backends.cpu.get_cpu_capability(), 'env': {k: os.environ.get(k) for k in node_run.DET_VARS},
            'models': {}}
    for name in args.models:
        m = common.load_model(name)
        full = m.predict(Xin)
        one = np.concatenate([m.predict(Xin[i:i + 1]) for i in range(min(len(Xin), 400))])
        ch = np.concatenate([m.predict(Xin[a:b]) for a, b in chunks(len(Xin))])
        np.savez(out / f'pred_{name}.npz', full=full, one=one, chunk=ch)
        info['models'][name] = {'full': sha(full), 'one': sha(one), 'chunk': sha(ch),
                                'one_vs_full_maxdiff': float(np.abs(one - full[:len(one)]).max()),
                                'chunk_vs_full_maxdiff': float(np.abs(ch - full).max())}
    (out / 'probe.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def compare(a, b):
    A, B = Path(a), Path(b)
    ia, ib = json.loads((A / 'probe.json').read_text()), json.loads((B / 'probe.json').read_text())
    xa, xb = np.load(A / 'X.npy'), np.load(B / 'X.npy')
    print(f'features: {ia["X_sha"]} vs {ib["X_sha"]}  equal={np.array_equal(xa, xb)}  rows {len(xa)}/{len(xb)}')
    for name in ia['models']:
        if name not in ib['models']:
            continue
        pa, pb = np.load(A / f'pred_{name}.npz'), np.load(B / f'pred_{name}.npz')
        for k in ('full', 'one', 'chunk'):
            d = pa[k] != pb[k]
            mx = float(np.abs(pa[k].astype(np.float64) - pb[k]).max())
            ulp = float((np.abs(pa[k] - pb[k]) / np.spacing(np.maximum(np.abs(pa[k]), 1e-30))).max())
            print(f'  {name:12s} {k:5s}: {int(d.sum()):5d}/{len(d)} rows differ, max |diff| {mx:.3g} ({ulp:.0f} ulp)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--models', nargs='+', default=['r1_N_s0', 'r1_S_s0'])
    ap.add_argument('--games', type=int, default=3)
    ap.add_argument('--games-json')
    ap.add_argument('--x', help='evaluate the models on this X.npy (e.g. eda03\'s) instead of this machine\'s')
    ap.add_argument('--max-rows', type=int, default=4000)
    ap.add_argument('--compare', nargs=2)
    a = ap.parse_args()
    compare(*a.compare) if a.compare else run(a)
