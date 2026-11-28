"""Metric-validity study: model-level Bradley-Terry Elo of the 40 common-scale value nets, with the bootstrap draws.

Same games, same loader and same BT fit as analysis/analyze_cs.py (imported, not copied); the model-level bootstrap
resamples game seeds 7000-7249 (one shared draw for all pairs and machines), exactly as analyze_cs.py does for its
model-level intervals. analyze_cs.py keeps only the percentiles; here every draw is stored, because the metric study
needs the joint Elo noise (attenuation ceilings, pairwise reliability).

    python analysis/metric_validity/elo_boot.py --out <data>/analysis_metric/elo_boot.npz [--boot 2000]
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis'))
import analyze_cs as A  # noqa: E402

CODE = {'Sm': 'cs_Smatch', 'Nmt': 'r2_Nmatch', 'Vf': 'cs_V1fonly', 'V1o': 'r2_V2only', 'S': 'r1_S', 'N': 'r1_N',
        'Np': 'r2_Nplus', 'Vx': 'r2_V2mixf'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(20261127)
    man, games, problems, incomplete, src = A.load(False)
    assert not problems and not incomplete
    CFG = A.CFG; ci = {c: n for n, c in enumerate(CFG)}
    MN = 1 + 5 * (len(CFG) - 1)

    def mid(c, s):
        return 0 if c == 'SG' else 1 + 5 * (ci[c] - 1) + s
    names = ['safe_greedy_static'] + [f'{CODE[c]}_s{s}' for c in CFG[1:] for s in range(5)]
    MA = np.array([mid(g['A'], g['i']) for g in games]); MB = np.array([mid(g['B'], g['j'] or 0) for g in games])
    SD = np.array([g['seed'] - 7000 for g in games]); SC = np.array([g['score'] for g in games], float)

    def mats(w):
        N = np.bincount(MA * MN + MB, weights=w, minlength=MN * MN).reshape(MN, MN)
        S = np.bincount(MA * MN + MB, weights=w * SC, minlength=MN * MN).reshape(MN, MN)
        return N + N.T, S + (N.T - S.T)
    N0, S0 = mats(np.ones(len(games)))
    elo = A.fit_bt(N0, S0) * A.E
    draws = []
    for b in range(a.boot):
        ws = np.bincount(rng.integers(0, len(A.SEEDS), len(A.SEEDS)), minlength=len(A.SEEDS)).astype(float)
        N_, S_ = mats(ws[SD])
        draws.append(A.fit_bt(N_, S_) * A.E)
    draws = np.array(draws)
    ref = json.load(open(A.D / 'analysis_cs' / 'cs.json'))['model_level']['elo']
    refv = np.array([0.0] + [ref[f'{c}{s}'] for c in CFG[1:] for s in range(5)])
    print('max |elo - cs.json model-level elo| =', float(np.abs(refv - elo).max()))
    np.savez(a.out, names=np.array(names), elo=elo, draws=draws, n_games=len(games))
    sd = draws.std(0, ddof=1)
    print('games', len(games), 'mean bootstrap sd of model Elo', float(sd[1:].mean()))


if __name__ == '__main__':
    main()
