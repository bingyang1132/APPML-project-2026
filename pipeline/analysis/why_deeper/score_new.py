"""Score extra value nets on the exported recorded-sample feature rows (replay_features.py output) and check the export
against the stored replay readings (models that are in the replay's 55 are re-scored and compared).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python score_new.py --feat <dir> --out <dir>/new_raw.npz
Output npz: models [K], raw [K, total recorded rows] float32 (row order = feat_000.npy, feat_001.npy, ...), check.
"""
from __future__ import annotations

import os

import argparse, glob, json, pickle, sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity'))
import mv_load  # noqa: E402

CK0 = Path(os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints')))
CK1 = Path(os.environ.get('APPML_CKPT_WHY', os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints'))))
NEW = ['cap_mlp512x2_e1_s0', 'why:m512e1_s1', 'why:m512e1_s2', 'cap_mlp128x2_e6_s0', 'cap_mlp2048x2_e1d05_s0',
       'cap_mlp128x2_e1_s0', 'cap_mlp2048x2_e1_s0', 'cap_mlp512x2_s0', 'cap_mlp512x2_s1', 'cap_mlp512x2_s2',
       'cap_mlp2048x2_s0', 'cap_mlp2048x2_s1', 'cap_mlp2048x2_s2', 'cap_res1024x4_e1_s0', 'cap_res512x6_s0',
       'cap_res512x6_s1', 'cap_res512x6_s2', 'cap_res512x6_e1_s0']
CHECK = ['r1_N_s0', 'cap_best_s0', 'cap_res1024x4_s1', 'cap_mlp32x2_s0']
REPLAY = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'replay'


def path_of(m):
    return CK1 / m[4:] if m.startswith('why:') else CK0 / m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(f'{a.feat}/feat_*.npy'))
    names = NEW + CHECK
    nets = [mv_load.load(path_of(m), device='cuda') for m in names]
    raws = []
    for f in files:
        X = np.load(f)
        raws.append(np.stack([n(X) for n in nets]).astype(np.float32))
        print(f, X.shape, flush=True)
    raw = np.concatenate(raws, 1)
    # check against the stored replay readings (recorded rows come first in each stored record)
    models55 = json.load(open(REPLAY / 'run.json'))['models']
    metas = []
    for f in sorted(glob.glob(f'{a.feat}/meta_*.pkl')):
        metas += pickle.load(open(f, 'rb'))
    off = np.cumsum([0] + [len(np.load(f, mmap_mode='r')) for f in files])
    recs = []
    for f in sorted(glob.glob(str(REPLAY / 'chunk_*.pkl'))):
        recs += pickle.load(open(f, 'rb'))
    mx = {m: 0.0 for m in CHECK}; bad = 0
    for ci in range(len(files)):
        pass
    for k, b in enumerate(metas):
        ci = k // 1000
        r = recs[b['idx']]; n = len(b['owner'])
        if r['keys'] != b['keys'] or not (r['owner'][:n] == b['owner']).all() or not (r['samp'][:n] == b['samp']).all():
            bad += 1
        s = off[ci] + b['row0']
        for m in CHECK:
            mx[m] = max(mx[m], float(np.abs(raw[names.index(m), s:s + n] - r['raw'][models55.index(m), :n]).max()))
    check = {'structure_mismatch': bad, 'max_abs_diff': mx, 'n_decisions': len(metas), 'rows': int(raw.shape[1])}
    print(check)
    np.savez(a.out, models=np.array(names), raw=raw, row_off=off, check=json.dumps(check))


if __name__ == '__main__':
    main()
