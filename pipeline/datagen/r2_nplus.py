"""Round-2 control pool Nm' cut (2026-11-25): pool Nm' = the Nm generator (gen_positions2.py --pool Nm, identical
settings) on seeds 5,200,000+. N_plus = Nm (all) + the shortest seed prefix of Nm' whose
TRAINING positions (non-terminal, seed % 10 != 0) reach the V1 training-position count; held-out games inside the
prefix stay held out (same rule). Writes <out>/N_plus_seeds.npy (Nm seeds + the prefix) and N_plus_cut.json.

    python datagen/r2_nplus.py --nmp-dir <positions_r2/Nmp> --target <V1 train positions> --out-dir <positions_r2>
"""
import argparse, glob, json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmp-dir', required=True)
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--nm-first', type=int, default=5_000_000)
    ap.add_argument('--nm-games', type=int, default=100_000)
    a = ap.parse_args()
    ms = []
    for f in sorted(glob.glob(f'{a.nmp_dir}/pos_*.done')):
        with np.load(f[:-5] + '.npz') as z:
            ms.append(z['meta'])
    m = np.concatenate(ms)
    nt = m[m[:, 7] == 0]
    seeds = np.unique(m[:, 0])
    assert (np.diff(seeds) == 1).all(), 'Nm\' shards are not a contiguous seed range'
    tr = nt[nt[:, 0] % 10 != 0]
    cnt = np.bincount(tr[:, 0] - seeds[0], minlength=len(seeds))
    cum = np.cumsum(cnt)
    if cum[-1] < a.target:
        raise SystemExit(f"Nm' has only {cum[-1]} training positions < target {a.target}")
    k = int(np.searchsorted(cum, a.target)) + 1   # games seeds[0] .. seeds[0] + k - 1
    pre = seeds[:k]
    ho = nt[np.isin(nt[:, 0], pre) & (nt[:, 0] % 10 == 0)]
    keep = np.concatenate([np.arange(a.nm_first, a.nm_first + a.nm_games), pre]).astype(np.int64)
    out = Path(a.out_dir)
    np.save(out / 'N_plus_seeds.npy', keep)
    rep = {'target_train_positions': a.target, 'nmp_games_generated': int(len(seeds)), 'prefix_games': k,
           'prefix_seeds': [int(pre[0]), int(pre[-1])], 'prefix_train_positions': int(cum[k - 1]),
           'prefix_heldout_positions': int(len(ho)), 'prefix_train_games': int((pre % 10 != 0).sum())}
    json.dump(rep, open(out / 'N_plus_cut.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
