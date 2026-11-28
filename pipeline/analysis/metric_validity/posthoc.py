"""Metric-validity study, POST-HOC checks (not pre-registered; decided after the first look at the results):
  * Nm-family only: the 4 configurations trained on pool Nm data (Nm matched, Nm full, Nm + SG extra, Nm + V1f),
    20 models, Spearman with Elo, and between those 4 configuration means;
  * within-config excluding the S-pool configurations (30 models, centred per config).
Bootstrap: Elo draw x seeds resampled within config (Nm-family levels) or configurations resampled (within level);
no metric-noise resampling here; 1,000 draws.

    python analysis/metric_validity/posthoc.py --root <data>/analysis_metric
"""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path

import numpy as np

import validity as V

NMF = ['r2_Nmatch', 'r1_N', 'r2_Nplus', 'r2_V2mixf']
SHOW = ['A_Nm_logloss', 'A_Nm_auc', 'A_M4_logloss', 'A_M4_auc', 'A_M3_logloss', 'A_V1f_logloss', 'A_own_logloss',
        'B_seat', 'B_stab', 'C_R1_agree', 'C_R1_loss', 'C_R1_sp', 'C_R2_loss', 'C_R3_loss', 'C_R4_loss', 'C_R5_loss',
        'C_R5_agree', 'D_logn']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    a = ap.parse_args()
    root = Path(a.root)
    R = json.load(open(root / 'validity.json'))
    rows = list(csv.DictReader(open(root / 'metric_table.csv')))
    E = np.load(root / 'elo_boot.npz'); names = list(E['names'])
    ei = [names.index(m) for m in V.MODELS]; elo = E['elo'][ei]; draws = E['draws'][:, ei]
    X = np.array([[R['metrics'][i]['sign'] * float(r[i]) for r in rows] for i in SHOW])
    cfg = np.array([V.SCALE.index(r['model'].rsplit('_s', 1)[0]) for r in rows])
    nm = np.isin(cfg, [V.SCALE.index(c) for c in NMF])
    nos = V.NOS
    rng = np.random.default_rng(7)

    def levels(Xm, e, mult, picks=None):
        out = {}
        idx = np.repeat(np.arange(40), mult.astype(int))
        i_nm = idx[nm[idx]]
        out['nm_models'] = V.spearman_rows(Xm[:, i_nm], e[i_nm])
        cs = [V.SCALE.index(c) for c in NMF]
        Xc = np.stack([(Xm[:, cfg == c] * mult[cfg == c]).sum(1) / mult[cfg == c].sum() for c in cs], 1)
        ec = np.array([(e[cfg == c] * mult[cfg == c]).sum() / mult[cfg == c].sum() for c in cs])
        out['nm_cfg'] = V.spearman_rows(Xc, ec)
        Xs, es = [], []
        good = [c for c in range(8) if nos[cfg == c].all()]
        for c in (good if picks is None else [good[k] for k in picks]):
            m = cfg == c
            Xs.append(Xm[:, m] - Xm[:, m].mean(1, keepdims=True)); es.append(e[m] - e[m].mean())
        out['within_noS'] = V.spearman_rows(np.concatenate(Xs, 1), np.concatenate(es))
        return out
    pt = levels(X, elo, np.ones(40))
    bs = {k: [] for k in pt}
    for b in range(1000):
        mult = np.zeros(40)
        for c in range(8):
            mult[5 * c:5 * c + 5] = np.bincount(rng.integers(0, 5, 5), minlength=5)
        o = levels(X, draws[b], mult, picks=rng.integers(0, 6, 6))
        for k in o:
            bs[k].append(o[k])
    res = {}
    for j, i in enumerate(SHOW):
        res[i] = {k: [float(pt[k][j]), float(np.nanpercentile(np.array(bs[k])[:, j], 2.5)),
                      float(np.nanpercentile(np.array(bs[k])[:, j], 97.5))] for k in pt}
    json.dump(res, open(root / 'posthoc.json', 'w'), indent=1)
    L = ['| 指标 | Nm 系 20 个模型 | Nm 系 4 个配置均值 | 配置之内，去 S 系（30） |', '|---|---|---|---|']
    for i in SHOW:
        L.append(f"| {R['metrics'][i]['label']} | " + ' | '.join(
            f"{res[i][k][0]:+.2f} [{res[i][k][1]:+.2f}, {res[i][k][2]:+.2f}]" for k in ('nm_models', 'nm_cfg', 'within_noS')) + ' |')
    (root / 'posthoc.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
