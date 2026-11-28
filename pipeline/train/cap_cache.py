"""Capacity study (2026-11-25): cache the training positions of one pool as uncompressed float32 .npy, so many
training runs do not each re-decompress 200 shards on a busy CPU.

Rows = exactly train_value2.py's Xtr: shards sorted by path, file order, non-terminal (meta[:, 7] == 0), training
games (game seed % 10 != 0). The held-out rows come from offline_r1/cache (eval_offline_r1.heldout, same filters).

    python train/cap_cache.py --shards '<pool dir>/pos_*.npz' --out <dir>/Nm_train --workers 8
writes <out>_X.npy (memmap), <out>_y.npy, <out>_meta.npy, <out>.json
"""
from __future__ import annotations

import argparse, glob, json, os, time
from multiprocessing import Pool

import numpy as np

HOLDOUT_MOD = 10


def _sel(m):
    return (m[:, 7] == 0) & (m[:, 0] % HOLDOUT_MOD != 0)


def _count(f):
    with np.load(f) as z:
        m = z['meta']
    return int(_sel(m).sum())


def _fill(job):
    f, off, n, path, shape = job
    X = np.load(path, mmap_mode='r+')
    with np.load(f) as z:
        m = z['meta']; s = _sel(m)
        X[off:off + n] = z['X'][s]
    X.flush(); del X
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(a.shards) if not f.endswith('.tmp.npz'))
    t0 = time.time()
    with Pool(a.workers) as pool:
        sizes = pool.map(_count, files)
    ys, ms = [], []
    for f in files:
        with np.load(f) as z:
            m = z['meta']; y = z['y']
        s = _sel(m); ys.append(y[s]); ms.append(m[s])
    n = sum(sizes)
    with np.load(files[0]) as z:
        dim = int(z['X'].shape[1])
    xp = a.out + '_X.npy'
    X = np.lib.format.open_memmap(xp, mode='w+', dtype=np.float32, shape=(n, dim)); del X
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    with Pool(a.workers) as pool:
        for i, f in enumerate(pool.imap_unordered(_fill, [(f, int(o), s, xp, (n, dim)) for f, o, s in zip(files, offs, sizes)])):
            if i % 20 == 0:
                print(f'{i}/{len(files)} {time.time() - t0:.0f}s', flush=True)
    np.save(a.out + '_y.npy', np.concatenate(ys).astype(np.float32))
    np.save(a.out + '_meta.npy', np.concatenate(ms))
    json.dump({'files': files, 'bytes': [os.path.getsize(f) for f in files], 'rows': n, 'dim': dim,
               'filter': 'non-terminal, seed % 10 != 0', 'created': time.strftime('%F %T')},
              open(a.out + '.json', 'w'), indent=1)
    print('done', n, dim, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
