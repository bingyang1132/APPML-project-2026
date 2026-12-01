"""Question A: per-decision truth-based move-level quantities for every value net (pre-registered T1-T5, section 0.3 of
the follow-up pre-registration), plus the truth-noise summary.

Inputs: final-player replay chunks (55 nets' readings, decision_metrics.py semantics), the playout truth parts
(run_truth.py), the extra nets' readings on the exported recorded rows (score_new.py), game results (games_r2).

    python truth_metrics.py --truth <dir>[,<dir2>] --out <dir>/truth_metrics.npz [--procs 8]
"""
from __future__ import annotations

import os

import argparse, glob, json, pickle, sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity'))
import decision_metrics as DM  # noqa: E402  (weights, choice_dist: the metric study's exact semantics)

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
REPLAY = DATA / 'final_scale' / 'replay'
FEAT = DATA / 'why_deeper' / 'features'
_G = {}


def load_truth(dirs):
    T = {}
    for d in dirs:
        for f in sorted(glob.glob(f'{d}/part_*.pkl')):
            for r in pickle.load(open(f, 'rb')):
                if r['idx'] in T:   # a later batch of playouts for the same decision: append columns
                    c0, y0 = T[r['idx']]
                    assert c0 == r['cand']
                    T[r['idx']] = (c0, np.concatenate([y0, r['y']], 1))
                else:
                    T[r['idx']] = (r['cand'], r['y'])
    return T


def spearman1(x, t):
    if np.ptp(x) < 1e-12 or np.ptp(t) < 1e-12:
        return np.nan
    rx = rankdata(x); rt = rankdata(t)
    rx -= rx.mean(); rt -= rt.mean()
    return float((rx * rt).sum() / np.sqrt((rx * rx).sum() * (rt * rt).sum()))


def process(args):
    ci, path = args
    truth, newraw, newmeta, off, scores = _G['truth'], _G['newraw'], _G['newmeta'], _G['off'], _G['scores']
    out = []
    for k, d in enumerate(pickle.load(open(path, 'rb'))):
        idx = ci * 500 + k
        pool = np.asarray(d['pool'])
        if len(pool) < 2:
            continue
        raw = d['raw'].astype(np.float64)
        ex = ~np.isnan(d['exact']); raw[:, ex] = d['exact'][ex]
        V = raw @ DM.weights(d, DM.S03)                      # [55, n_opt]
        b = newmeta[idx]; n = len(b['owner'])
        assert b['keys'] == d['keys']
        s = off[idx // 1000] + b['row0']
        rn = newraw[:, s:s + n].astype(np.float64)
        exn = ~np.isnan(b['exact']); rn[:, exn] = b['exact'][exn]
        dd = {'keys': d['keys'], 'owner': b['owner'], 'samp': b['samp']}
        Vn = rn @ DM.weights(dd, DM.S03)
        V = np.concatenate([V, Vn])[:, pool]                 # [M, n]
        rec = {'idx': idx, 'game': (d['group'], d['seed'], d['side']), 'dtype': d['dtype'], 'turn': int(d['turn']),
               'npool': len(pool), 'V': V.astype(np.float32)}
        if idx in truth:
            cand, y = truth[idx]
            assert list(cand) == [int(x) for x in pool], idx
            if _G.get('max_n'):
                y = y[:, :_G['max_n']]                          # post hoc: fewer playouts per candidate
            ok = ~np.isnan(y).any(0)                            # playouts complete for every candidate
            y = y[:, ok]; N = y.shape[1]
            T = y.mean(1)
            q = DM.choice_dist(V, np.arange(len(pool)))          # [M, n]
            Tc = T - T.mean(); Vc = V - V.mean(1, keepdims=True)
            rec['T'] = T.astype(np.float32); rec['N'] = N
            rec['se'] = (y.std(1, ddof=1) / np.sqrt(N)).astype(np.float32)
            rec['cse'] = ((y - y.mean(0, keepdims=True)).std(1, ddof=1) / np.sqrt(N)).astype(np.float32)  # centred, CRN-aware
            rec['T1'] = (T.max() - q @ T).astype(np.float32)
            rec['T2'] = ((Vc - Tc) ** 2).mean(1).astype(np.float32)
            rec['T3'] = np.array([spearman1(V[m], T) for m in range(len(V))], np.float32) if len(pool) >= 3 \
                else np.full(len(V), np.nan, np.float32)
            num = np.zeros(len(V)); den = 0
            o = np.argsort(-T)
            pse = []
            for i in range(len(pool)):
                for j in range(i + 1, len(pool)):
                    dif = y[i] - y[j]
                    se = dif.std(ddof=1) / np.sqrt(N)
                    if abs(T[i] - T[j]) > 2 * se and se > 0:
                        sg = np.sign(T[i] - T[j]); sv = np.sign(V[:, i] - V[:, j])
                        num += np.where(sv == 0, 0.5, (sv == sg).astype(float)); den += 1
            rec['T4n'] = num.astype(np.float32); rec['T4d'] = den
            a, b2 = o[0], o[1]
            rec['gap'] = float(T[a] - T[b2]); rec['gap_se'] = float((y[a] - y[b2]).std(ddof=1) / np.sqrt(N))
            rec['rho'] = float(np.corrcoef(y[a], y[b2])[0, 1]) if y[a].std() > 0 and y[b2].std() > 0 else np.nan
            ch = d['keys'].index(d['chosen'])
            if ch in list(pool):
                pc = list(pool).index(ch)
                rec['T5A'] = (V[:, pc] - V.mean(1)).astype(np.float32)
                rec['T5r'] = float(scores[(d['group'], d['seed'], d['side'])] - T.mean())
        out.append(rec)
    return out


def _init(g):
    _G.update(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--truth', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--max-n', type=int, default=0, help='post hoc: use only the first n playouts per candidate')
    a = ap.parse_args()
    truth = load_truth(a.truth.split(','))
    nz = np.load(FEAT / 'new_raw.npz')
    newmeta = []
    for f in sorted(glob.glob(str(FEAT / 'meta_*.pkl'))):
        newmeta += pickle.load(open(f, 'rb'))
    newmeta = {b['idx']: b for b in newmeta}
    scores = {}
    for grp in sorted({j[0] for j in json.load(open(DATA / 'analysis_directions/replay/sample.json'))['jobs']}):
        for l in open(DATA / 'games_r2' / f'{grp}.jsonl'):
            g = json.loads(l); scores[(grp, g['seed'], g['side'])] = float(g['score'])
    g = dict(truth=truth, newraw=nz['raw'], newmeta=newmeta, off=nz['row_off'], scores=scores, max_n=a.max_n)
    files = sorted(glob.glob(str(REPLAY / 'chunk_*.pkl')))
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.procs, initializer=_init, initargs=(g,)) as pool:
        parts = pool.map(process, list(enumerate(files)))
    rows = [r for p in parts for r in p]
    models = json.load(open(REPLAY / 'run.json'))['models'] + [str(m) for m in nz['models']]
    M = len(models); D = len(rows)
    has = np.array(['T' in r for r in rows])
    gid = {}
    game = np.array([gid.setdefault(r['game'], len(gid)) for r in rows])

    def stackm(k, fill=np.nan):
        return np.stack([r[k] if k in r else np.full(M, fill, np.float32) for r in rows], 1)
    t5 = np.array(['T5A' in r for r in rows])
    np.savez_compressed(a.out, models=np.array(models), game=game, has=has, t5=t5,
                        idx=np.array([r['idx'] for r in rows]), dtype=np.array([r['dtype'] for r in rows]),
                        turn=np.array([r['turn'] for r in rows]), npool=np.array([r['npool'] for r in rows]),
                        T1=stackm('T1'), T2=stackm('T2'), T3=stackm('T3'), T4n=stackm('T4n'),
                        T4d=np.array([r.get('T4d', 0) for r in rows]), T5A=stackm('T5A'),
                        T5r=np.array([r.get('T5r', np.nan) for r in rows]),
                        N=np.array([r.get('N', 0) for r in rows]), gap=np.array([r.get('gap', np.nan) for r in rows]),
                        gap_se=np.array([r.get('gap_se', np.nan) for r in rows]),
                        rho=np.array([r.get('rho', np.nan) for r in rows]),
                        se_mean=np.array([float(np.mean(r['se'])) if 'se' in r else np.nan for r in rows]))
    pickle.dump([{k: r[k] for k in ('idx', 'V', 'T', 'se', 'cse') if k in r} for r in rows],
                open(Path(a.out).with_suffix('.VT.pkl'), 'wb'))
    print('decisions', D, 'with truth', int(has.sum()), 'games', len(gid), 'models', M, 'T5', int(t5.sum()))


if __name__ == '__main__':
    main()
