"""Question B (posthoc-free part of B3, written before any truth result was read): structure of the move-level errors.
Per decision, centred error of net m on candidate a: e_m(a) = (V_m(a) - mean_a V_m) - (T(a) - mean_a T).
Cross-net error covariance K[m, m'] = mean over candidates of e_m e_m' (pooled over decisions). Playout noise in T
adds the same constant to every entry (it enters every net's error identically), estimated from the per-candidate
standard errors and reported. Summaries: error covariance / correlation between two seeds of the same config, between
pool Nm full and the small nets, etc.; and how much of each net's error is shared with the strong-ensemble mean.

    python error_structure.py --tm <truth_metrics.npz> --out <dir>
"""
from __future__ import annotations

import argparse, json, pickle
from itertools import combinations
from pathlib import Path

import numpy as np

GR = {'N': [f'r1_N_s{i}' for i in range(5)], 'Np': [f'r2_Nplus_s{i}' for i in range(5)],
      'Vx': [f'r2_V2mixf_s{i}' for i in range(5)], 'Cb': [f'cap_best_s{i}' for i in range(5)],
      'Rr': [f'cap_res1024x4_s{i}' for i in range(3)], 'E512': ['cap_mlp512x2_e1_s0', 'why:m512e1_s1', 'why:m512e1_s2'],
      'M64': ['cap_mlp64x2_s0'], 'M32': ['cap_mlp32x2_s0'], 'Nmt': [f'r2_Nmatch_s{i}' for i in range(5)],
      'S': [f'r1_S_s{i}' for i in range(5)]}
NAME = {'N': '池 Nm 全量 512×2', 'Np': 'Nm + 等量 SG', 'Vx': 'Nm + 完整自我对弈', 'Cb': '小网络 3 轮 128×2',
        'Rr': '残差 1024×4', 'E512': '512×2 1 轮', 'M64': '64×2', 'M32': '32×2', 'Nmt': '不自杀数据（等量）', 'S': '池 S 全量'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    z = np.load(a.tm)
    models = [str(m) for m in z['models']]; ix = {}; [ix.setdefault(m, i) for i, m in enumerate(models)]
    VT = [r for r in pickle.load(open(Path(a.tm).with_suffix('.VT.pkl'), 'rb')) if 'T' in r]
    M = len(models)
    K = np.zeros((M, M)); n = 0; nz = 0.0
    strong = [ix[m] for m in GR['N'] + GR['Np'] + GR['Vx']]
    for r in VT:
        V = r['V'].astype(np.float64); T = r['T'].astype(np.float64)
        E = (V - V.mean(1, keepdims=True)) - (T - T.mean())[None]
        K += E @ E.T; n += E.shape[1]
        nz += float((r['cse'].astype(np.float64) ** 2).sum())   # variance of the centred playout mean (CRN-aware)
    K /= n; noise = nz / n
    res = {'n_candidates': n, 'noise_const': noise, 'var': {}, 'pairs': {}}
    for g, ms in GR.items():
        res['var'][g] = float(np.mean([K[ix[m], ix[m]] for m in ms]))

    def mean_cov(A, B):
        v = [K[ix[x], ix[y]] for x in A for y in B if x != y]
        return float(np.mean(v)) if v else float('nan')
    for g in GR:
        if len(GR[g]) > 1:
            res['pairs'][f'{g}|{g}'] = mean_cov(GR[g], GR[g])
    for g1, g2 in [('N', 'Np'), ('N', 'Vx'), ('Np', 'Vx'), ('N', 'Cb'), ('N', 'E512'), ('N', 'Rr'), ('N', 'M64'), ('N', 'M32'),
                   ('Cb', 'E512'), ('Cb', 'Rr'), ('Cb', 'M64'), ('Cb', 'M32'), ('E512', 'Rr'), ('N', 'Nmt'), ('N', 'S')]:
        res['pairs'][f'{g1}|{g2}'] = mean_cov(GR[g1], GR[g2])
    json.dump(res, open(Path(a.out) / 'error_structure.json', 'w'), indent=1, ensure_ascii=False)
    L = [f"候选数 {n}；补完噪声带来的公共常数（每个元素都含）≈ {noise:.2e}\n",
         '| 配置 | 自身误差方差（每候选，含噪声常数） | 去掉噪声常数 |', '|---|---|---|']
    for g, v in res['var'].items():
        L.append(f"| {NAME[g]} | {v:.3e} | {v - noise:.3e} |")
    L.append('\n| 两组之间 | 误差协方差（含噪声常数） | 去掉噪声常数 | 与「池 Nm 全量自身方差 − 常数」之比 |')
    L.append('|---|---|---|---|')
    vN = res['var']['N'] - noise
    for k, v in res['pairs'].items():
        g1, g2 = k.split('|')
        L.append(f"| {NAME[g1]} × {NAME[g2]} | {v:.3e} | {v - noise:.3e} | {(v - noise) / vN:.2f} |")
    open(Path(a.out) / 'error_structure.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
