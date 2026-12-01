"""Question A validity (pre-registered section 0.4 of the follow-up pre-registration): truth-based metrics T1-T5 vs
final-scale Elo at three levels (joint bootstrap: games x Elo draws x models, as metric_validity/validity.py 0.4),
cross-size rule B for the capacity models and the training-length variants, comparison with loss @ strong ensemble.
Also B3's truth part (who chooses better where pool-Nm and small-net ensembles disagree) and the truth-noise summary.

    python truth_validity.py --tm <truth_metrics.npz> --out <dir> [--boot 1000]
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '8')

import argparse, json, pickle, sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity'))
import validity as VL  # noqa: E402  (level_points, spearman_rows, CFG, SCALE, NOS: unchanged)
import decision_metrics as DM  # noqa: E402

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
FS = DATA / 'final_scale'
CAPG = {'Cb': [f'cap_best_s{i}' for i in range(5)], 'M64': ['cap_mlp64x2_s0'], 'M32': ['cap_mlp32x2_s0'],
        'Rr': [f'cap_res1024x4_s{i}' for i in range(3)]}
NEWG = {'E512 (512×2 1 轮, 3 种子)': ['cap_mlp512x2_e1_s0', 'why:m512e1_s1', 'why:m512e1_s2'],
        'E128x6 (128×2 6 轮)': ['cap_mlp128x2_e6_s0'], 'E2048 (2048×2 1 轮 d0.5)': ['cap_mlp2048x2_e1d05_s0'],
        '128×2 1 轮': ['cap_mlp128x2_e1_s0'], '2048×2 1 轮': ['cap_mlp2048x2_e1_s0'],
        '512×2 3 轮（池 Nm 孪生）': [f'cap_mlp512x2_s{i}' for i in range(3)],
        '2048×2 3 轮': [f'cap_mlp2048x2_s{i}' for i in range(3)], '残差 1024×4 1 轮': ['cap_res1024x4_e1_s0'],
        '残差 512×6 3 轮': [f'cap_res512x6_s{i}' for i in range(3)], '残差 512×6 1 轮': ['cap_res512x6_e1_s0']}
NPOOL = [f'r1_N_s{i}' for i in range(5)]
METRICS = ['T1', 'T2', 'T3', 'T4', 'T5', 'R1loss', 'R1agree']
SIGN = {'T1': -1, 'T2': -1, 'T3': 1, 'T4': 1, 'T5': 1, 'R1loss': -1, 'R1agree': 1}
NAME = {'T1': '真实每步损失', 'T2': '走法差误差', 'T3': '候选排序相关（真实）', 'T4': '成对判对率（真实）',
        'T5': '实战结果下的走法优势', 'R1loss': '每步损失 @ 强模型集成（对照）', 'R1agree': '同选率 @ 强模型集成（对照）'}


class Sums:
    """Per-game sufficient statistics so a game-cluster bootstrap is a matrix product."""

    def __init__(self, z, dm):
        self.models = [str(m) for m in z['models']]
        M = len(self.models)
        g = z['game']; G = g.max() + 1
        has = z['has']
        self.G = G
        oh = np.zeros((len(g), G)); oh[np.arange(len(g)), g] = 1.0
        self.S, self.C = {}, {}
        for k in ('T1', 'T2', 'T3'):
            X = np.where(has[None], z[k], np.nan).astype(np.float64)
            v = ~np.isnan(X)
            self.S[k] = np.where(v, X, 0) @ oh; self.C[k] = v.astype(float) @ oh
        self.S['T4'] = np.where(has[None], z['T4n'], 0).astype(np.float64) @ oh
        self.C['T4'] = np.broadcast_to(z['T4d'].astype(float) @ oh, (M, G)).copy()
        m5 = z['t5']
        A = np.where(m5[None], z['T5A'], 0).astype(np.float64); r = np.where(m5, z['T5r'], 0).astype(np.float64)
        self.t5 = dict(A=A @ oh, A2=(A * A) @ oh, Ar=(A * r[None]) @ oh, r=r @ oh, r2=(r * r) @ oh,
                       n=m5.astype(float) @ oh)
        # the metric study's loss / agree @ strong ensemble (final-player reading), same decision order, 55 nets
        n55 = dm['loss_R1'].shape[0]
        for k, src in (('R1loss', 'loss_R1'), ('R1agree', 'agree_R1')):
            X = np.full((M, len(g)), np.nan); X[:n55] = dm[src]
            v = ~np.isnan(X)
            self.S[k] = np.where(v, X, 0) @ oh; self.C[k] = v.astype(float) @ oh

    def values(self, w):
        out = {}
        for k in ('T1', 'T2', 'T3', 'T4', 'R1loss', 'R1agree'):
            with np.errstate(invalid='ignore', divide='ignore'):
                out[k] = (self.S[k] @ w) / (self.C[k] @ w)
        t = {k: (v @ w) for k, v in self.t5.items()}
        n = t['n']
        cov = t['Ar'] / n - (t['A'] / n) * (t['r'] / n)
        va = t['A2'] / n - (t['A'] / n) ** 2; vr = t['r2'] / n - (t['r'] / n) ** 2
        with np.errstate(invalid='ignore', divide='ignore'):
            out['T5'] = cov / np.sqrt(va * vr)
        return out


def pct(bt, q):
    bt = np.asarray(bt, float); bt = bt[~np.isnan(bt)]
    return float(np.percentile(bt, q)) if len(bt) else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.tm)
    dm = np.load(FS / 'metric_final' / 'decision_metrics.npz')
    assert dm['loss_R1'].shape[1] == len(z['game'])
    assert (dm['npool'] == z['npool']).all() and (dm['turn'] == z['turn']).all()
    S = Sums(z, dm)
    models = S.models; ix = {}; [ix.setdefault(m, i) for i, m in enumerate(models)]
    eb = np.load(FS / 'analysis' / 'elo_boot_final.npz')
    names = [str(x) for x in eb['names']]
    assert names[1:] == VL.MODELS
    elo = eb['elo'][1:]; draws = eb['draws'][:, 1:]
    fin = json.load(open(FS / 'analysis' / 'final.json'))
    capelo = {c: fin['capacity'][c]['F'] for c in CAPG}
    sc = [ix[m] for m in VL.MODELS]
    rng = np.random.default_rng(20261128)
    point = S.values(np.ones(S.G))
    res = {'n_decisions': int(len(z['game'])), 'n_truth': int(z['has'].sum()), 'n_games': int(S.G),
           'playouts_per_cand_median': float(np.median(z['N'][z['has']])), 'point': {}, 'levels': {}, 'cross': {},
           'new': {}, 'calib': {}}
    for k in METRICS:
        res['point'][k] = {m: float(point[k][ix[m]]) for m in models}
    # ---------------- levels (joint bootstrap) ----------------
    levels = ['all', 'noS', 'cfg', 'within']
    B = a.boot
    sp = {k: {L: [] for L in levels} for k in METRICS}
    cross = {k: {c: [] for c in list(CAPG) + list(NEWG)} for k in METRICS}
    for b in range(B + 1):
        if b == 0:
            w = np.ones(S.G); e = elo; mult = None; pick = None
        else:
            w = rng.multinomial(S.G, np.full(S.G, 1.0 / S.G)).astype(float)
            e = draws[(b - 1) % len(draws)]
            mult = np.zeros(40)
            for c in range(8):
                for s in rng.integers(0, 5, 5):
                    mult[c * 5 + s] += 1
            pick = rng.integers(0, 8, 8)
        vals = S.values(w)
        for k in METRICS:
            X = SIGN[k] * vals[k]
            x40 = X[sc][None]
            for L in levels:
                Xl, el = VL.level_points(x40, e, L, mult=mult, cfg_pick=pick)
                sp[k][L].append(float(VL.spearman_rows(Xl, el)[0]))
            base = X[[ix[m] for m in NPOOL]].mean()
            for c, ms in list(CAPG.items()) + list(NEWG.items()):
                cross[k][c].append(float(X[[ix[m] for m in ms]].mean() - base))
    for k in METRICS:
        res['levels'][k] = {}
        for L in levels:
            v = np.array(sp[k][L]); bt = v[1:]
            res['levels'][k][L] = {'pt': v[0], 'lo': pct(bt, 2.5), 'hi': pct(bt, 97.5)}
        for L in levels:   # paired difference vs the strong-ensemble per-step loss
            if k != 'R1loss':
                dv = np.array(sp[k][L]) - np.array(sp['R1loss'][L]); bt = dv[1:]
                res['levels'][k][L]['minus_R1loss'] = {'pt': float(dv[0]), 'lo': pct(bt, 2.5), 'hi': pct(bt, 97.5)}
        res['cross'][k] = {}
        for c in list(CAPG) + list(NEWG):
            v = np.array(cross[k][c]); bt = v[1:]
            lo, hi = pct(bt, 2.5), pct(bt, 97.5)
            ent = {'pt': v[0], 'lo': lo, 'hi': hi, 'pred': '更强' if v[0] > 0 else '更弱'}
            if c in CAPG:
                ce = capelo[c]
                ent['elo'] = {'pt': ce['pt'], 'lo': ce['lo'], 'hi': ce['hi']}
                if ce['lo'] <= 0 <= ce['hi']:
                    ent['ruleB'] = '实测分不出（只报）'
                elif lo <= 0 <= hi:
                    ent['ruleB'] = '分不出'
                else:
                    ent['ruleB'] = '判对' if np.sign(v[0]) == np.sign(ce['pt']) else '判反'
            res['cross'][k][c] = ent
    # ---------------- calibration on the 30 non-S models (point; Elo per metric unit) ----------------
    nos = VL.NOS
    for k in METRICS:
        x = SIGN[k] * point[k][sc]
        ok = nos & np.isfinite(x)
        if ok.sum() < 5:
            res['calib'][k] = {'slope': float('nan'), 'pred_delta': {c: float('nan') for c in list(CAPG) + list(NEWG)}}
            continue
        bfit, afit = np.polyfit(x[ok], elo[ok], 1)
        res['calib'][k] = {'slope': float(bfit), 'pred_delta': {c: float(bfit * res['cross'][k][c]['pt'])
                                                                 for c in list(CAPG) + list(NEWG)}}
    # ---------------- truth noise ----------------
    has = z['has']
    gap = z['gap'][has]; gse = z['gap_se'][has]; rho = z['rho'][has]
    res['noise'] = {'cand_se_median': float(np.nanmedian(z['se_mean'][has])),
                    'gap_median': float(np.median(gap)), 'gap_q': [float(np.percentile(gap, q)) for q in (25, 75)],
                    'gap_se_median': float(np.median(gse)),
                    'frac_gap_gt_2se': float(np.mean(gap > 2 * gse)),
                    'frac_gap_zero': float(np.mean(gap == 0)),
                    'rho_top2_median': float(np.nanmedian(rho)),
                    'pairs_resolved_per_decision': float(z['T4d'][has].mean())}
    by = {}
    for t in sorted(set(z['dtype'][has])):
        mm = z['dtype'][has] == t
        by[str(t)] = {'n': int(mm.sum()), 'gap_median': float(np.median(gap[mm])),
                      'gap_se_median': float(np.median(gse[mm])), 'frac_gap_gt_2se': float(np.mean(gap[mm] > 2 * gse[mm]))}
    res['noise']['by_dtype'] = by
    json.dump(res, open(out / 'truth_validity.json', 'w'), indent=1, ensure_ascii=False, default=float)
    write_md(res, out / 'truth_validity.md')
    print(open(out / 'truth_validity.md').read())


def f3(x):
    return f'{x:+.2f}'


def write_md(res, path):
    L = []
    L.append(f"决策点 {res['n_decisions']}，有真实结果 {res['n_truth']}，对局 {res['n_games']}，每候选补完次数中位数 {res['playouts_per_cand_median']:.0f}\n")
    L.append('## 与最终 Elo 的 Spearman（已按「+ = 指向正确」取号；95% 联合 bootstrap）\n')
    L.append('| 指标 | 全部（40） | 去 S 系（30） | 配置之间（8） | 配置之内（40） | 配置之内 − 每步损失@强模型集成 |')
    L.append('|---|---|---|---|---|---|')
    for k in METRICS:
        r = res['levels'][k]
        cells = [f"{f3(r[l]['pt'])} [{f3(r[l]['lo'])}, {f3(r[l]['hi'])}]" for l in ('all', 'noS', 'cfg', 'within')]
        dif = r['within'].get('minus_R1loss')
        cells.append(f"{f3(dif['pt'])} [{f3(dif['lo'])}, {f3(dif['hi'])}]" if dif else '—')
        L.append(f"| {NAME[k]} | " + ' | '.join(cells) + ' |')
    L.append('\n## 跨大小：指标差（容量模型 − 池 Nm 全量，已取号，+ = 预测更强），区间按对局整群 bootstrap；规则 B\n')
    L.append('| 指标 | ' + ' | '.join(CAPG) + ' |')
    L.append('|---|' + '---|' * len(CAPG))
    for k in METRICS:
        cells = []
        for c in CAPG:
            e = res['cross'][k][c]
            cells.append(f"{e['pt']:+.2e} [{e['lo']:+.2e}, {e['hi']:+.2e}] {e['ruleB']}；校准 {res['calib'][k]['pred_delta'][c]:+.0f} Elo")
        L.append(f"| {NAME[k]} | " + ' | '.join(cells) + ' |')
    L.append('\n实测（最终刻度，Elo 差，两层 95%）：' + '；'.join(
        f"{c} {res['cross']['T1'][c]['elo']['pt']:+.0f} [{res['cross']['T1'][c]['elo']['lo']:+.0f}, {res['cross']['T1'][c]['elo']['hi']:+.0f}]" for c in CAPG))
    L.append('\n## 训练轮数变体等（相对池 Nm 全量的指标差，+ = 预测更强）\n')
    L.append('| 模型 | ' + ' | '.join(NAME[k] for k in METRICS) + ' |')
    L.append('|---|' + '---|' * len(METRICS))
    for c in NEWG:
        cells = []
        for k in METRICS:
            e = res['cross'][k][c]
            cells.append(f"{e['pt']:+.2e} [{e['lo']:+.2e}, {e['hi']:+.2e}]（{res['calib'][k]['pred_delta'][c]:+.0f}）")
        L.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    n = res['noise']
    L.append('\n## 真实结果的噪声\n')
    L.append(f"候选胜率标准误中位数 {n['cand_se_median']:.3f}；真实前两名之差中位数 {n['gap_median']:.4f}（四分位 {n['gap_q'][0]:.4f} / {n['gap_q'][1]:.4f}）；"
             f"其配对标准误中位数 {n['gap_se_median']:.4f}；差 > 2 倍配对标准误 {n['frac_gap_gt_2se']:.1%}；差恰为 0 {n['frac_gap_zero']:.1%}；"
             f"前两名补完结果相关中位数 {n['rho_top2_median']:.2f}；每决策「真实可分辨」的候选对平均 {n['pairs_resolved_per_decision']:.2f}\n")
    L.append('| 决策类型 | n | 前两名之差中位数 | 配对标准误中位数 | 差 > 2 SE |')
    L.append('|---|---|---|---|---|')
    for t, v in n['by_dtype'].items():
        L.append(f"| {t} | {v['n']} | {v['gap_median']:.4f} | {v['gap_se_median']:.4f} | {v['frac_gap_gt_2se']:.1%} |")
    open(path, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
