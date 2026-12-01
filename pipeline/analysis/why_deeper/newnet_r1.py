"""Per-step loss and agreement @ strong ensemble (R1: the 15 nets of the three strongest configs, samples 8-23; the new
nets are not members, so nobody is left out for them) for the extra nets scored on the exported rows, relative to pool
Nm full (whose own R1 leaves itself out, as in decision_metrics.py). Game-cluster bootstrap.

    python newnet_r1.py --tm <truth_metrics.npz> --out <dir>
"""
from __future__ import annotations

import os

import argparse, json, pickle, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b3_truth as B  # noqa: E402  (ref_values, qdist)
import truth_validity as TV  # noqa: E402  (NEWG, CAPG)

FS = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    z = np.load(a.tm)
    models = [str(m) for m in z['models']]; ix = {}; [ix.setdefault(m, i) for i, m in enumerate(models)]
    VT = {r['idx']: r for r in pickle.load(open(Path(a.tm).with_suffix('.VT.pkl'), 'rb'))}
    R = B.ref_values()
    dm = np.load(FS / 'metric_final' / 'decision_metrics.npz')
    idxs = [int(i) for i in z['idx']]
    names = sorted({m for ms in TV.NEWG.values() for m in ms})
    loss = np.zeros((len(names), len(idxs))); agr = np.zeros_like(loss)
    for k, i in enumerate(idxs):
        V = VT[i]['V'].astype(np.float64); r = R[i]
        tr = (r >= r.max() - 1e-9).astype(float); tr /= tr.sum()
        q = B.qdist(V[[ix[m] for m in names]])
        loss[:, k] = r.max() - q @ r; agr[:, k] = q @ tr
    base_l = dm['loss_R1'][[ix[f'r1_N_s{i}'] for i in range(5)]].mean(0)
    base_a = dm['agree_R1'][[ix[f'r1_N_s{i}'] for i in range(5)]].mean(0)
    g = z['game']; G = g.max() + 1
    rng = np.random.default_rng(5)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(1000)]).astype(float)
    C = np.bincount(g, minlength=G).astype(float)
    out = {}
    for grp, ms in TV.NEWG.items():
        sel = [names.index(m) for m in ms]
        dl = -(loss[sel].mean(0) - base_l)          # + = predicted stronger
        da = agr[sel].mean(0) - base_a
        ent = {}
        for key, x in (('loss_R1_x1e3', dl * 1e3), ('agree_R1_x1e3', da * 1e3)):
            S = np.bincount(g, weights=x, minlength=G)
            bt = (W @ S) / (W @ C)
            ent[key] = {'pt': float(S.sum() / C.sum()), 'lo': float(np.percentile(bt, 2.5)), 'hi': float(np.percentile(bt, 97.5))}
        out[grp] = ent
    json.dump(out, open(Path(a.out) / 'newnet_r1.json', 'w'), indent=1, ensure_ascii=False)
    for k, v in out.items():
        print(k, {kk: f"{vv['pt']:+.2f} [{vv['lo']:+.2f}, {vv['hi']:+.2f}]" for kk, vv in v.items()})


if __name__ == '__main__':
    main()
