"""Metric-validity study, part B2-B5 and C: per-decision, per-model decision-level quantities on the re-scored replay.

Definitions (pre-registered in the metric-validity pre-registration section 0.2):
  * option value of a model on a sample set = mean of its rows' values over those samples, exact outcomes substituted
    (dec_lib.row_values / option_values semantics; a non-stochastic option has one row, sample 0, used for every set);
  * the evaluated model's choice = argmax over the choice pool of its samples 0-3 values; ties -> uniform;
  * reference value = mean over the reference models of their samples 8-23 values (R1-R5, see REFS);
  * agree = P(model's choice == reference's argmax) (both tie-aware); loss = ref max - E[ref value of model's choice];
    Spearman / Kendall tau_b between the model's samples 0-3 values and the reference values over the pool (>= 3);
  * stab = mean of P(choice(0-3) == choice(4-7)) and P(choice(0-3) == choice(8-11));
  * undec = own top-2 gap (0-3) < 2 x paired SE of a 4-sample mean (estimated from samples 0-23) or an exact tie;
  * gpred = the model's samples 0-3 value of the recorded move (label = final score of that game for the decider).

    python analysis/metric_validity/decision_metrics.py --replay <data>/analysis_metric/replay --out <data>/analysis_metric
"""
from __future__ import annotations

import os
import argparse, glob, json, pickle
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
S03, S47, S811, SREF = tuple(range(4)), tuple(range(4, 8)), tuple(range(8, 12)), tuple(range(8, 24))
SALL = tuple(range(24))
STRONG = ['r1_N', 'r2_Nplus', 'r2_V2mixf']
SCALE = ['cs_Smatch', 'r2_Nmatch', 'cs_V1fonly', 'r2_V2only', 'r1_S', 'r1_N', 'r2_Nplus', 'r2_V2mixf']
REFN = ['R1', 'R2', 'R3', 'R4', 'R5']


def cfg_of(m):
    return m.rsplit('_s', 1)[0]


def setup(models):
    cfg = [cfg_of(m) for m in models]
    M = len(models)
    strong = [i for i, c in enumerate(cfg) if c in STRONG]
    cap = [i for i, c in enumerate(cfg) if c == 'cap_best']
    v2m = [i for i, c in enumerate(cfg) if c == 'r2_V2mix']
    crowd = [i for i, c in enumerate(cfg) if c in SCALE + ['cap_best', 'r2_V2mix']]
    # reference membership matrix per evaluated model: A[k][m] = list of reference model indices (None = undefined)
    A = {k: [] for k in REFN}
    for m in range(M):
        A['R1'].append([i for i in strong if i != m])
        A['R2'].append([i for i in strong if cfg[i] != cfg[m]])
        A['R3'].append(None if cfg[m] == 'cap_best' else cap)
        A['R4'].append(None if cfg[m] == 'r2_V2mix' else v2m)
        A['R5'].append([i for i in crowd if cfg[i] != cfg[m]])
    return A


def weights(d, samples):
    """[rows, n_opt] averaging matrix for option means over `samples` (fallback to sample 0)."""
    n = len(d['keys']); own = d['owner'].astype(int); smp = d['samp'].astype(int)
    W = np.zeros((len(own), n))
    ins = np.isin(smp, samples)
    for i in range(n):
        m = (own == i) & ins
        if not m.any():
            m = (own == i) & (smp == 0)
        W[m, i] = 1.0 / m.sum()
    return W


def choice_dist(V, pool):
    """V [M, n_opt] -> tie-aware choice distribution [M, n_pool] over the pool."""
    Vp = V[:, pool]
    best = Vp.max(1, keepdims=True)
    T = (Vp >= best - 1e-9).astype(np.float64)
    return T / T.sum(1, keepdims=True)


def kendall_b(X, r):
    """X [M, n], r [M, n] -> tau_b per row (NaN if a side is constant)."""
    sx = np.sign(X[:, :, None] - X[:, None, :]); sr = np.sign(r[:, :, None] - r[:, None, :])
    iu = np.triu_indices(X.shape[1], 1)
    a = sx[:, iu[0], iu[1]]; b = sr[:, iu[0], iu[1]]
    num = (a * b).sum(1); den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def spearman(X, r):
    rx = rankdata(X, axis=1); rr = rankdata(r, axis=1)
    rx = rx - rx.mean(1, keepdims=True); rr = rr - rr.mean(1, keepdims=True)
    den = np.sqrt((rx * rx).sum(1) * (rr * rr).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (rx * rr).sum(1) / den, np.nan)


def process(args):
    path, models, scores = args
    A = setup(models)
    M = len(models)
    out = []
    for d in pickle.load(open(path, 'rb')):
        pool = np.asarray(d['pool'])
        if len(pool) < 2:
            continue
        raw = d['raw'].astype(np.float64)
        ex = ~np.isnan(d['exact'])
        raw[:, ex] = d['exact'][ex]
        W03, W47, W811, WR = (weights(d, S03), weights(d, S47), weights(d, S811), weights(d, SREF))
        V03, V47, V811, VR = raw @ W03, raw @ W47, raw @ W811, raw @ WR
        q03 = choice_dist(V03, pool)
        r = {'key': (d['group'], d['seed'], d['side'], d['step']), 'dtype': d['dtype'], 'turn': int(d['turn']),
             'npool': len(pool), 'y': scores[(d['group'], d['seed'], d['side'])]}
        r['stab'] = 0.5 * ((q03 * choice_dist(V47, pool)).sum(1) + (q03 * choice_dist(V811, pool)).sum(1))
        X = V03[:, pool]
        for k in REFN:
            ag = np.full(M, np.nan); ls = np.full(M, np.nan); sp = np.full(M, np.nan); kt = np.full(M, np.nan)
            groups = {}
            for m in range(M):
                if A[k][m] is not None:
                    groups.setdefault(tuple(A[k][m]), []).append(m)
            for members, ms in groups.items():
                R = VR[list(members)].mean(0)[pool]
                tr = (R >= R.max() - 1e-9).astype(float); tr /= tr.sum()
                ms = np.array(ms)
                ag[ms] = q03[ms] @ tr
                ls[ms] = R.max() - q03[ms] @ R
                if len(pool) >= 3:
                    Rm = np.broadcast_to(R, (len(ms), len(R)))
                    sp[ms] = spearman(X[ms], Rm); kt[ms] = kendall_b(X[ms], Rm)
            r[f'agree_{k}'] = ag; r[f'loss_{k}'] = ls; r[f'sp_{k}'] = sp; r[f'kt_{k}'] = kt
        # undecided: own top-2 gap vs paired sampling SE (samples 0-23)
        own = d['owner'].astype(int); smp = d['samp'].astype(int)
        und = np.zeros(M)
        order = np.argsort(-X, axis=1)
        for m in range(M):
            a, b = pool[order[m, 0]], pool[order[m, 1]]
            gap = V03[m, a] - V03[m, b]
            ra = {int(s): raw[m, j] for j, s in zip(np.where(own == a)[0], smp[own == a]) if s in SALL}
            rb = {int(s): raw[m, j] for j, s in zip(np.where(own == b)[0], smp[own == b]) if s in SALL}
            cm = sorted(set(ra) & set(rb))
            if len(ra) > 1 and len(rb) > 1 and len(cm) >= 8:
                se = np.std([ra[s] - rb[s] for s in cm], ddof=1) / 2.0
            elif len(ra) > 1 or len(rb) > 1:
                s_ = ra if len(ra) > 1 else rb
                se = np.std(list(s_.values()), ddof=1) / 2.0
            else:
                se = 0.0
            und[m] = float(gap <= 1e-12 or gap < 2 * se)
        r['undec'] = und
        c = d['keys'].index(d['chosen'])
        r['gpred'] = V03[:, c]
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=14)
    a = ap.parse_args()
    run = json.load(open(Path(a.replay) / 'run.json'))
    models = run['models']
    scores = {}
    for grp in sorted({j[0] for j in json.load(open(DATA / 'analysis_directions/replay/sample.json'))['jobs']}):
        for l in open(DATA / 'games_r2' / f'{grp}.jsonl'):
            g = json.loads(l)
            scores[(grp, g['seed'], g['side'])] = float(g['score'])
    files = sorted(glob.glob(str(Path(a.replay) / 'chunk_*.pkl')))
    import multiprocessing as mp
    with mp.Pool(a.procs) as pool:
        parts = pool.map(process, [(f, models, scores) for f in files])
    rows = [r for p in parts for r in p]
    keys = [k for k in rows[0] if isinstance(rows[0][k], np.ndarray)]
    gid = {}
    game = np.array([gid.setdefault(r['key'][:3], len(gid)) for r in rows])
    arr = {k: np.stack([r[k] for r in rows], 1).astype(np.float32) for k in keys}  # [M, D]
    np.savez_compressed(Path(a.out) / 'decision_metrics.npz', models=np.array(models), game=game,
                        y=np.array([r['y'] for r in rows], np.float32), turn=np.array([r['turn'] for r in rows]),
                        dtype=np.array([r['dtype'] for r in rows]), npool=np.array([r['npool'] for r in rows]),
                        group=np.array([r['key'][0] for r in rows]), **arr)
    print('decisions', len(rows), 'games', len(gid), 'arrays', keys)


if __name__ == '__main__':
    main()
