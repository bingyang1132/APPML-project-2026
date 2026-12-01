"""Question B(3), truth part (pre-registered 0.5 B3): where two ensembles choose differently, whose choice is better by
the playout truth; and on those decisions, which side the strong-ensemble reference (R1 readings, samples 8-23)
takes. Game-cluster bootstrap. Also per decision type.

    python b3_truth.py --tm <truth_metrics.npz> --out <dir>
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
import argparse, glob, json, pickle, sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity'))
import decision_metrics as DM  # noqa: E402

REPLAY = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'replay'
GROUPS = {'池 Nm 全量（512×2，3 轮）': [f'r1_N_s{i}' for i in range(5)],
          '小网络 3 轮（128×2）': [f'cap_best_s{i}' for i in range(5)],
          '512×2 1 轮': ['cap_mlp512x2_e1_s0', 'why:m512e1_s1', 'why:m512e1_s2'],
          '残差 1024×4': [f'cap_res1024x4_s{i}' for i in range(3)],
          'MLP 64×2': ['cap_mlp64x2_s0'], 'MLP 32×2': ['cap_mlp32x2_s0'],
          'Nm + 等量 SG': [f'r2_Nplus_s{i}' for i in range(5)],
          '不自杀数据（等量）': [f'r2_Nmatch_s{i}' for i in range(5)]}
BASE = '池 Nm 全量（512×2，3 轮）'
STRONG = [f'{c}_s{i}' for c in ('r1_N', 'r2_Nplus', 'r2_V2mixf') for i in range(5)]


def ref_values():
    """Strong-ensemble reference readings (samples 8-23, 15 nets, nobody left out) per decision, in replay order."""
    models = json.load(open(REPLAY / 'run.json'))['models']
    si = [models.index(m) for m in STRONG]
    out = {}
    for ci, f in enumerate(sorted(glob.glob(str(REPLAY / 'chunk_*.pkl')))):
        for k, d in enumerate(pickle.load(open(f, 'rb'))):
            pool = np.asarray(d['pool'])
            if len(pool) < 2:
                continue
            raw = d['raw'].astype(np.float64); ex = ~np.isnan(d['exact']); raw[:, ex] = d['exact'][ex]
            VR = raw[si] @ DM.weights(d, DM.SREF)
            out[ci * 500 + k] = VR.mean(0)[pool]
    return out


def qdist(V):
    best = V.max(-1, keepdims=True)
    T = (V >= best - 1e-9).astype(float)
    return T / T.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    z = np.load(a.tm)
    models = [str(m) for m in z['models']]; ix = {}; [ix.setdefault(m, i) for i, m in enumerate(models)]
    VT = {r['idx']: r for r in pickle.load(open(Path(a.tm).with_suffix('.VT.pkl'), 'rb'))}
    R = ref_values()
    idxs = [int(i) for i, h in zip(z['idx'], z['has']) if h]
    game = {int(i): int(g) for i, g in zip(z['idx'], z['game'])}
    dtype = {int(i): str(t) for i, t in zip(z['idx'], z['dtype'])}
    res = {}
    gid = np.array([game[i] for i in idxs]); G = gid.max() + 1
    rng = np.random.default_rng(7)
    W = np.stack([np.bincount(rng.integers(0, len(np.unique(gid)), len(np.unique(gid))), minlength=len(np.unique(gid)))
                  for _ in range(a.boot)]).astype(float)
    ug, ginv = np.unique(gid, return_inverse=True)
    for name, ms in GROUPS.items():
        if name == BASE:
            continue
        dT, dis, refside, n_dis = [], [], [], []
        per = []
        for i in idxs:
            r = VT[i]; T = r['T'].astype(np.float64); V = r['V'].astype(np.float64)
            qb = qdist(V[[ix[m] for m in GROUPS[BASE]]].mean(0)); qx = qdist(V[[ix[m] for m in ms]].mean(0))
            d = float(qx @ T - qb @ T)
            p_dis = 1.0 - float(qx @ qb)       # probability the two ensemble choices differ
            qr = qdist(R[i])
            # reference: expected reference preference for x's choice over base's choice
            rs = float(qx @ R[i] - qb @ R[i])
            per.append((d, p_dis, rs, dtype[i]))
        d = np.array([p[0] for p in per]); pd = np.array([p[1] for p in per]); rs = np.array([p[2] for p in per])
        dis_mask = pd > 0.5

        def boot(x, mask=None):
            mm = np.ones(len(x), bool) if mask is None else mask
            S = np.bincount(ginv[mm], weights=x[mm], minlength=len(ug)); C = np.bincount(ginv[mm], minlength=len(ug)).astype(float)
            pt = S.sum() / C.sum(); bt = (W @ S) / (W @ C)
            return {'pt': float(pt), 'lo': float(np.percentile(bt, 2.5)), 'hi': float(np.percentile(bt, 97.5))}
        ent = {'frac_disagree': float(dis_mask.mean()), 'n_disagree': int(dis_mask.sum()),
               'dT_all_x1e3': {k: v * 1e3 for k, v in boot(d).items()},
               'dT_on_disagree': boot(d, dis_mask),
               'ref_pref_on_disagree': boot(rs, dis_mask),
               'frac_truth_prefers_x_on_disagree': boot((d > 0).astype(float), dis_mask & (d != 0)),
               'frac_ref_prefers_x_on_disagree': boot((rs > 0).astype(float), dis_mask & (rs != 0)),
               'corr_ref_truth_on_disagree': float(np.corrcoef(rs[dis_mask], d[dis_mask])[0, 1]) if dis_mask.sum() > 3 else None}
        byt = {}
        dts = np.array([p[3] for p in per])
        for t in sorted(set(dts)):
            mm = dis_mask & (dts == t)
            if mm.sum() >= 30:
                byt[t] = {'n': int(mm.sum()), 'dT': boot(d, mm), 'ref': boot(rs, mm)}
        ent['by_dtype'] = byt
        res[name] = ent
    json.dump(res, open(Path(a.out) / 'b3_truth.json', 'w'), indent=1, ensure_ascii=False)
    L = ['| 对比（X − 池 Nm 全量集成） | 分歧决策占比 | 全部决策上真实每步差 ×10⁻³ | 分歧决策上 T(X 的选择) − T(池 Nm 的选择) | 分歧决策上参照（强模型集成）读数之差 | 真实结果偏向 X 的比例 | 参照偏向 X 的比例 | 参照与真实之差的相关 |',
         '|---|---|---|---|---|---|---|---|']
    for n, e in res.items():
        f = lambda b, s=1: f"{b['pt'] * s:+.4f} [{b['lo'] * s:+.4f}, {b['hi'] * s:+.4f}]"
        L.append(f"| {n} | {e['frac_disagree']:.1%} | {e['dT_all_x1e3']['pt']:+.2f} [{e['dT_all_x1e3']['lo']:+.2f}, {e['dT_all_x1e3']['hi']:+.2f}] | "
                 f"{f(e['dT_on_disagree'])} | {f(e['ref_pref_on_disagree'])} | {e['frac_truth_prefers_x_on_disagree']['pt']:.3f} "
                 f"[{e['frac_truth_prefers_x_on_disagree']['lo']:.3f}, {e['frac_truth_prefers_x_on_disagree']['hi']:.3f}] | "
                 f"{e['frac_ref_prefers_x_on_disagree']['pt']:.3f} | {e['corr_ref_truth_on_disagree']:.3f} |")
    L.append('\n按决策类型（小网络 3 轮 − 池 Nm 全量，分歧决策上）：\n')
    L.append('| 类型 | n | 真实之差 | 参照之差 |'); L.append('|---|---|---|---|')
    for t, v in res['小网络 3 轮（128×2）']['by_dtype'].items():
        L.append(f"| {t} | {v['n']} | {v['dT']['pt']:+.4f} [{v['dT']['lo']:+.4f}, {v['dT']['hi']:+.4f}] | {v['ref']['pt']:+.4f} [{v['ref']['lo']:+.4f}, {v['ref']['hi']:+.4f}] |")
    open(Path(a.out) / 'b3_truth.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
