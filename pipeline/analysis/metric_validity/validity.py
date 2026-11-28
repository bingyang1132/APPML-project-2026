"""Metric-validity study: correlation of every pre-registered metric with the common-scale Elo (section 0 of
the metric-validity pre-registration), at four levels, with the joint bootstrap; Elo-noise ceilings; pairwise
discrimination; counterexamples; pool dependence; capacity-model predictions.

    python analysis/metric_validity/validity.py --root <data>/analysis_metric [--boot 1000]

Writes <root>/validity.json, <root>/metric_table.csv (every model x metric), <root>/validity.md (all tables).
"""
from __future__ import annotations

import os
import argparse, csv, itertools, json, math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

CK = Path(os.environ.get('APPML_CKPT', Path(__file__).resolve().parents[3] / 'checkpoints'))
SCALE = ['cs_Smatch', 'r2_Nmatch', 'cs_V1fonly', 'r2_V2only', 'r1_S', 'r1_N', 'r2_Nplus', 'r2_V2mixf']
CNAME = {'cs_Smatch': '会自杀数据（等量）', 'r2_Nmatch': '不自杀数据（等量）', 'cs_V1fonly': '自我对弈（等量，完整）',
         'r2_V2only': '自我对弈（等量，轻量）', 'r1_S': '池 S 全量', 'r1_N': '池 Nm 全量', 'r2_Nplus': 'Nm + 等量 SafeGreedy',
         'r2_V2mixf': 'Nm + 完整自我对弈'}
SFAM = {'cs_Smatch', 'r1_S'}
MODELS = [f'{c}_s{i}' for c in SCALE for i in range(5)]
CFG = np.repeat(np.arange(8), 5)
NOS = np.array([SCALE[c] not in SFAM for c in CFG])
POOLN = {'S': '池 S', 'Nm': '池 Nm', 'V1': '池 V1', 'V1f': '池 V1f', 'M4': '四池等权', 'M3': '三池等权（不含 S）'}
MN = {'logloss': 'log-loss', 'auc': 'AUC', 'brier': 'Brier', 'ece': 'ECE'}
REFN = {'R1': '强模型集成（留一模型）', 'R2': '强模型集成（留一配置）', 'R3': '独立参照 A（小网络 3 轮）',
        'R4': '独立参照 B（Nm + 轻量自我对弈）', 'R5': '群体参照（留一配置）'}
OWN = {'cs_Smatch': {'S': 1}, 'r1_S': {'S': 1}, 'r2_Nmatch': {'Nm': 1}, 'r1_N': {'Nm': 1}, 'r2_Nplus': {'Nm': 1},
       'cs_V1fonly': {'V1f': 1}, 'r2_V2only': {'V1': 1}, 'r2_V2mixf': {'Nm': .5, 'V1f': .5}}
PRIMARY = ['C_R1_loss', 'C_R3_loss', 'C_R1_agree', 'B_stab']
BASE = ['A_M4_logloss', 'A_M4_auc']
BASE_POSTHOC = ['A_Nm_logloss', 'A_Nm_auc', 'A_own_logloss']  # added after seeing results (marked post hoc)
LEVELS = ['all', 'noS', 'cfg', 'cfg_noS', 'within']
LEVN = {'all': '全部（40）', 'noS': '去 S 系（30）', 'cfg': '配置之间（8）', 'cfg_noS': '配置之间去 S 系（6）',
        'within': '配置之内（40）'}


def srank(X):
    return rankdata(X, axis=-1)


def spearman_rows(X, e):
    """X [K, n], e [n] -> Spearman per row (NaN for constant rows)."""
    rx = srank(X); re = rankdata(e)
    rx = rx - rx.mean(-1, keepdims=True); re = re - re.mean()
    den = np.sqrt((rx * rx).sum(-1) * (re * re).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 1e-12, (rx * re).sum(-1) / den, np.nan)


def kendall_rows(X, e):
    iu = np.triu_indices(X.shape[-1], 1)
    sx = np.sign(X[:, iu[0]] - X[:, iu[1]]); se = np.sign(e[iu[0]] - e[iu[1]])
    num = (sx * se).sum(-1); den = np.sqrt((sx * sx).sum(-1) * (se * se).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


class Metrics:
    """Point values and bootstrap re-evaluation of every metric for the 40 models (oriented: + = predicted stronger)."""

    def __init__(self, root, extra_models=()):
        self.root = Path(root)
        self.models = list(MODELS) + list(extra_models)
        H = json.load(open(self.root / 'heldout_metrics.json'))
        hi = [H['models'].index(m) for m in self.models]
        G = np.load(self.root / 'heldout_games.npz')
        Dz = np.load(self.root / 'decision_metrics.npz')
        di = [list(Dz['models']).index(m) for m in self.models]
        self.ids, self.lab, self.sign, self.kind = [], {}, {}, {}
        self.point = {}
        # ---- held-out, per pool / merged
        self.hg = {}  # (pool, band, stat) -> (sums [M, G], cnt [G])
        for p in ['S', 'Nm', 'V1', 'V1f']:
            for b in ['all', 'early', 'mid', 'late']:
                cnt = G[f'{p}|{b}|cnt']
                self.hg[(p, b, 'logloss')] = (G[f'{p}|{b}|ll'][hi], cnt)
                self.hg[(p, b, 'brier')] = (G[f'{p}|{b}|brier'][hi], cnt)
            self.hg[(p, 'all', 'seat_dev')] = (G[f'{p}|seat_dev'][hi], G[f'{p}|pair_cnt'])
        self.ngames = {p: int(G[f'{p}_ngames']) for p in ['S', 'Nm', 'V1', 'V1f']}
        self.fixed = {}

        def add(i, lab, sign, kind, val):
            self.ids.append(i); self.lab[i] = lab; self.sign[i] = sign; self.kind[i] = kind
            self.point[i] = np.asarray(val, float)
        for p in ['S', 'Nm', 'V1', 'V1f', 'M4', 'M3']:
            src = H['pools'][p]['all'] if p in H['pools'] else H['merged'][p]['all']
            for m in ['logloss', 'auc', 'brier', 'ece']:
                v = np.array(src[m])[hi]
                add(f'A_{p}_{m}', f'{MN[m]} @ {POOLN[p]}', +1 if m == 'auc' else -1, ('held', p, 'all', m), v)
        for b, bn in [('early', '前期 1–3'), ('mid', '中期 4–7'), ('late', '后期 8–10')]:
            for m in ['logloss', 'auc']:
                v = np.array(H['merged']['M4'][b][m])[hi]
                add(f'A_M4{b}_{m}', f'{MN[m]} @ 四池等权，{bn}', +1 if m == 'auc' else -1, ('held', 'M4', b, m), v)
        own = []
        for k, m in enumerate(self.models[:40]):
            w = OWN[m.rsplit('_s', 1)[0]]
            own.append(sum(wt * np.array(H['pools'][p]['all']['logloss'])[hi[k]] for p, wt in w.items()))
        add('A_own_logloss', 'log-loss @ 自己的训练池', -1, ('own',), own + [np.nan] * (len(self.models) - 40))
        add('B_seat', '两座位互补性偏差 @ 四池等权', -1, ('held', 'M4', 'all', 'seat_dev'),
            np.array(H['merged']['M4']['all']['seat_dev'])[hi])
        # ---- decision level
        self.game = Dz['game']; self.ndg = int(self.game.max() + 1)
        y = Dz['y'].astype(float)
        self.dg = {}

        def dsum(arr):
            ok = ~np.isnan(arr)
            S = np.stack([np.bincount(self.game, weights=np.where(ok[i], arr[i], 0), minlength=self.ndg) for i in range(len(arr))])
            C = np.stack([np.bincount(self.game, weights=ok[i].astype(float), minlength=self.ndg) for i in range(len(arr))])
            return S, C
        gp = np.clip(Dz['gpred'][di].astype(float), 1e-7, 1 - 1e-7)
        gll = -(y * np.log(gp) + (1 - y) * np.log(1 - gp))
        self.dg['B_gll'] = dsum(gll)
        add('B_gll', '对局局面 log-loss', -1, ('dec', 'B_gll'), np.nanmean(gll, 1))
        m_ = y != 0.5
        from heldout_metrics import wauc
        add('B_gauc', '对局局面 AUC', +1, ('fixed',), [wauc(gp[i, m_], y[m_], np.ones(m_.sum())) for i in range(len(di))])
        for k, lab, s in [('stab', '选择稳定率（换一组样本）', +1), ('undec', '「在噪声里挑」的比例', -1)]:
            a = Dz[k][di].astype(float); self.dg[f'B_{k}'] = dsum(a)
            add(f'B_{k}', lab, s, ('dec', f'B_{k}'), np.nanmean(a, 1))
        for R in REFN:
            for k, lab, s in [('agree', '同选率', +1), ('loss', '每步损失', -1), ('sp', '候选排序 Spearman', +1),
                              ('kt', '候选排序 Kendall', +1)]:
                a = Dz[f'{k}_{R}'][di].astype(float)
                i = f'C_{R}_{k}'; self.dg[i] = dsum(a)
                with np.errstate(invalid='ignore'):
                    add(i, f'{lab} @ {REFN[R]}', s, ('dec', i), np.nanmean(a, 1))
        # ---- baselines
        tp = [json.load(open(CK / m / 'report.json'))['train'] for m in self.models]
        add('D_logn', '对照：训练局面数（对数）', +1, ('fixed',), np.log10(tp))
        add('D_nonS', '对照：是否非 S 系', +1, ('fixed',), [0.0 if m.rsplit('_s', 1)[0] in SFAM else 1.0 for m in self.models])
        self.n_dec = len(y)

    def oriented(self, i):
        return self.sign[i] * self.point[i]

    def boot_values(self, rng):
        """One bootstrap re-evaluation (games of every held-out pool and of the decision points resampled) ->
        dict id -> oriented values for the 40 models."""
        wpool = {p: np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for p, n in self.ngames.items()}
        wd = np.bincount(rng.integers(0, self.ndg, self.ndg), minlength=self.ndg).astype(float)
        cache = {}

        def held(p, b, st):
            if p in ('M4', 'M3'):
                ps = ['S', 'Nm', 'V1', 'V1f'] if p == 'M4' else ['Nm', 'V1', 'V1f']
                return np.mean([held(q, b, st) for q in ps], 0)
            key = (p, b, st)
            if key not in cache:
                S, c = self.hg[key]
                cache[key] = (S[:40] @ wpool[p]) / (c @ wpool[p])
            return cache[key]
        out = {}
        for i in self.ids:
            k = self.kind[i]
            if k[0] == 'held' and k[3] in ('logloss', 'brier', 'seat_dev'):
                v = held(k[1], k[2], k[3])
            elif k[0] == 'own':
                v = []
                for j, m in enumerate(MODELS):
                    w = OWN[m.rsplit('_s', 1)[0]]
                    v.append(sum(wt * held(p, 'all', 'logloss')[j] for p, wt in w.items()))
                v = np.array(v)
            elif k[0] == 'dec':
                S, C = self.dg[k[1]]
                v = (S[:40] @ wd) / (C[:40] @ wd)
            else:  # AUC / ECE / fixed: not resampled
                v = self.point[i][:40]
            out[i] = self.sign[i] * v
        return out


def level_points(X, e, level, mult=None, cfg_pick=None):
    """X [K, 40], e [40] -> (Xl, el) for a level. mult = seed multiplicities [40]; cfg_pick = resampled configs."""
    if level in ('all', 'noS'):
        idx = np.repeat(np.arange(40), mult.astype(int)) if mult is not None else np.arange(40)
        if level == 'noS':
            idx = idx[NOS[idx]]
        return X[:, idx], e[idx]
    if level in ('cfg', 'cfg_noS'):
        w = mult if mult is not None else np.ones(40)
        cs = [c for c in range(8) if level == 'cfg' or SCALE[c] not in SFAM]
        Xc = np.stack([(X[:, CFG == c] * w[CFG == c]).sum(1) / w[CFG == c].sum() for c in cs], 1)
        ec = np.array([(e[CFG == c] * w[CFG == c]).sum() / w[CFG == c].sum() for c in cs])
        return Xc, ec
    if level == 'within':
        picks = cfg_pick if cfg_pick is not None else np.arange(8)
        Xs, es = [], []
        for c in picks:
            m = CFG == c
            Xs.append(X[:, m] - X[:, m].mean(1, keepdims=True)); es.append(e[m] - e[m].mean())
        return np.concatenate(Xs, 1), np.concatenate(es)
    raise ValueError(level)


def ceiling(point, draws, level, B=2000):
    """Spearman ceiling under Elo measurement noise (pre-registered 0.4)."""
    noise = draws - draws.mean(0)
    one = np.zeros((1, 40))

    def tr(v):
        return level_points(one + v[None], v, level)[1]
    p = tr(point)
    nz = np.array([tr(point + noise[b]) - p for b in range(len(draws))])
    vp = p.var(); vn = nz.var(1).mean()
    R = max(0.0, 1 - vn / vp)
    T = p.mean() + math.sqrt(R) * (p - p.mean())
    rs = [spearman_rows((T + nz[b])[None], T)[0] for b in range(min(B, len(nz)))]
    return {'reliability': R, 'pearson_ceiling': math.sqrt(R), 'spearman_ceiling': float(np.median(rs)),
            'spearman_ceiling_lo': float(np.percentile(rs, 2.5)), 'noise_sd': math.sqrt(vn), 'sd': math.sqrt(vp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(20261127)
    E = np.load(root / 'elo_boot.npz')
    names = list(E['names']); ei = [names.index(m) for m in MODELS]
    elo = E['elo'][ei]; draws = E['draws'][:, ei]
    Mt = Metrics(root)
    ids = Mt.ids; K = len(ids)
    X0 = np.stack([Mt.oriented(i)[:40] for i in ids])
    # ---------- point correlations
    res = {'metrics': {i: {'label': Mt.lab[i], 'sign': Mt.sign[i]} for i in ids}, 'elo': elo.tolist(), 'models': MODELS,
           'n_decisions': Mt.n_dec, 'boot': a.boot}
    pt = {}
    for lv in LEVELS:
        Xl, el = level_points(X0, elo, lv)
        pt[lv] = {'sp': spearman_rows(Xl, el), 'kt': kendall_rows(Xl, el)}
    # ---------- bootstrap
    BS = {lv: {'sp': [], 'kt': []} for lv in LEVELS}
    CM = []  # config means per draw [K, 8]
    for b in range(a.boot):
        vals = Mt.boot_values(rng)
        Xb = np.stack([vals[i] for i in ids])
        eb = draws[b % len(draws)]
        mult = np.zeros(40)
        for c in range(8):
            mult[5 * c:5 * c + 5] = np.bincount(rng.integers(0, 5, 5), minlength=5)
        picks = rng.integers(0, 8, 8)
        for lv in LEVELS:
            Xl, el = level_points(Xb, eb, lv, mult=mult, cfg_pick=picks)
            BS[lv]['sp'].append(spearman_rows(Xl, el)); BS[lv]['kt'].append(kendall_rows(Xl, el))
        CM.append(level_points(Xb, eb, 'cfg', mult=mult)[0])
    for lv in LEVELS:
        for s in ('sp', 'kt'):
            BS[lv][s] = np.array(BS[lv][s])
    CM = np.array(CM)
    corr = {}
    for k, i in enumerate(ids):
        corr[i] = {}
        for lv in LEVELS:
            o = {}
            for s in ('sp', 'kt'):
                bb = BS[lv][s][:, k]
                o[s] = None if np.isnan(pt[lv][s][k]) else float(pt[lv][s][k])
                o[s + '_lo'] = None if np.all(np.isnan(bb)) else float(np.nanpercentile(bb, 2.5))
                o[s + '_hi'] = None if np.all(np.isnan(bb)) else float(np.nanpercentile(bb, 97.5))
            corr[i][lv] = o
    res['corr'] = corr
    # ---------- paired differences (primary vs traditional)
    diffs = {}
    for p_ in PRIMARY + [i for i in ids if i.startswith('C_') or i.startswith('B_')]:
        for b_ in BASE + BASE_POSTHOC:
            kp, kb = ids.index(p_), ids.index(b_)
            for lv in LEVELS:
                d = BS[lv]['sp'][:, kp] - BS[lv]['sp'][:, kb]
                if np.all(np.isnan(d)):
                    continue
                diffs[f'{p_}|{b_}|{lv}'] = {'point': float(pt[lv]['sp'][kp] - pt[lv]['sp'][kb]),
                                             'lo': float(np.nanpercentile(d, 2.5)), 'hi': float(np.nanpercentile(d, 97.5))}
    res['diffs'] = diffs
    # ---------- ceilings
    res['ceiling'] = {lv: ceiling(elo, draws, lv) for lv in LEVELS}
    # ---------- pairwise discrimination
    pairs = list(itertools.combinations(range(40), 2))
    de = np.array([elo[i] - elo[j] for i, j in pairs])
    same = np.array([CFG[i] == CFG[j] for i, j in pairs])
    noisep = np.array([np.mean(np.sign(draws[:, i] - draws[:, j]) == np.sign(elo[i] - elo[j])) for i, j in pairs])
    bins = {'<25': np.abs(de) < 25, '25-75': (np.abs(de) >= 25) & (np.abs(de) <= 75), '>75': np.abs(de) > 75,
            'same_cfg': same, 'all': np.ones(len(pairs), bool)}
    pw = {'n': {b: int(m.sum()) for b, m in bins.items()}, 'ceiling': {b: float(noisep[m].mean()) for b, m in bins.items()},
          'metric': {}}
    for k, i in enumerate(ids):
        x = X0[k]
        dx = np.array([x[p] - x[q] for p, q in pairs])
        ok = np.sign(dx) == np.sign(de)
        tie = dx == 0
        pw['metric'][i] = {b: float((ok[m].sum() + 0.5 * tie[m].sum()) / m.sum()) for b, m in bins.items()}
    res['pairwise'] = pw
    # ---------- counterexamples (config means)
    ci = {c: n for n, c in enumerate(SCALE)}
    X0c = level_points(X0, elo, 'cfg')[0]
    checks = {'i': [('r2_Nplus', 'r2_V2mixf')], 'ii': [('r1_N', 'r1_S')],
              'iii': [('r2_Nmatch', 'cs_V1fonly'), ('cs_V1fonly', 'cs_Smatch'), ('r2_Nmatch', 'cs_Smatch')]}
    ce = {}
    for k, i in enumerate(ids):
        ce[i] = {}
        for name, prs in checks.items():
            okp = [bool(X0c[k, ci[s]] > X0c[k, ci[w]]) for s, w in prs]
            okb = np.mean([np.mean(CM[:, k, ci[s]] > CM[:, k, ci[w]]) for s, w in prs])
            ce[i][name] = {'point_correct': int(sum(okp)), 'of': len(prs), 'boot_frac': float(okb),
                           'diff': [float(X0c[k, ci[s]] - X0c[k, ci[w]]) for s, w in prs]}
    res['counterexamples'] = ce
    res['config_means'] = {i: X0c[k].tolist() for k, i in enumerate(ids)}
    # ---------- pool dependence: rank agreement of the same metric across pools (40 models)
    pdep = {}
    for m in ['logloss', 'auc', 'brier', 'ece']:
        ps = ['S', 'Nm', 'V1', 'V1f', 'M4', 'M3']
        mat = [[float(kendall_rows(X0[[ids.index(f'A_{p}_{m}')]], X0[ids.index(f'A_{q}_{m}')])[0]) for q in ps] for p in ps]
        matw = []
        for p in ps:
            row = []
            for q in ps:
                xp = level_points(X0[[ids.index(f'A_{p}_{m}')]], elo, 'within')[0]
                xq = level_points(X0[[ids.index(f'A_{q}_{m}')]], elo, 'within')[0][0]
                row.append(float(kendall_rows(xp, xq)[0]))
            matw.append(row)
        pdep[m] = {'pools': ps, 'kendall_all': mat, 'kendall_within': matw}
    res['pool_dependence'] = pdep
    # ---------- write
    json.dump(res, open(root / 'validity.json', 'w'), indent=1, default=float)
    with open(root / 'metric_table.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'config', 'elo', 'elo_lo', 'elo_hi'] + ids)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        for j, m in enumerate(MODELS):
            w.writerow([m, CNAME[m.rsplit('_s', 1)[0]], f'{elo[j]:.1f}', f'{lo[j]:.1f}', f'{hi[j]:.1f}']
                       + [f'{Mt.point[i][j]:.6g}' for i in ids])
    print('done', K, 'metrics')


if __name__ == '__main__':
    main()
