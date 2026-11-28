"""Common-scale cross-play analysis (2026-11-26; methods and decision rules pre-registered in
the common-scale pre-registration section 0.7-0.9).

Reads games_cs/plans/manifest.json (one entry per model pair x host x seed range, reused or new), loads every row
(no error, not aborted, seed in range, both sides of a seed present), and fits:
  * configuration-level Bradley-Terry (9 players, SafeGreedy = 0), the primary scale;
  * model-level Bradley-Terry (41 players);
Intervals: two-level bootstrap (training seeds inside each configuration, then game seeds 7000-7249, one shared draw
for all pairs and machines; game weight = w(seed) * c(A, i) * c(B, j)), refit each time.
Goodness of fit, intransitive triples, resolution, direct scores, single-opponent ("old method") Elos, endings.

    python analysis/analyze_cs.py --out-dir data/appml_v2/analysis_cs [--boot 2000] [--allow-missing]
"""
from __future__ import annotations

import os
import argparse, itertools, json, math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[2] / 'runs' / 'data'))
SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')
E = 400 / math.log(10)
CFG = ['SG', 'Sm', 'Nmt', 'Vf', 'V1o', 'S', 'N', 'Np', 'Vx']
NAME = {'SG': 'SafeGreedy', 'Sm': '会自杀数据（等量）', 'Nmt': '不自杀数据（等量）', 'Vf': '自我对弈数据（等量，完整）',
        'V1o': '自我对弈数据（等量，轻量）', 'S': '池 S 全量', 'N': '池 Nm 全量', 'Np': 'Nm + 等量 SafeGreedy',
        'Vx': 'Nm + 完整自我对弈'}
PRIMARY = [('D1', 'Nmt', 'Sm', '不自杀数据 − 会自杀数据（等数据量）'),
           ('D2', 'Vf', 'Nmt', '自我对弈（完整）− 不自杀数据（等数据量）'),
           ('D3', 'N', 'S', '池 Nm 全量 − 池 S 全量（实际做法）'),
           ('D4', 'Vx', 'Np', 'Nm + 完整自我对弈 − Nm + 等量 SafeGreedy（实际做法）')]
SECONDARY = [('V1o-Nmt', 'V1o', 'Nmt', '自我对弈（轻量）− 不自杀数据（等数据量）'),
             ('Vf-V1o', 'Vf', 'V1o', '自我对弈（完整）− 自我对弈（轻量）（等数据量）'),
             ('D1+D2', 'Vf', 'Sm', '自我对弈（完整）− 会自杀数据（等数据量）'),
             ('Np-N', 'Np', 'N', 'Nm + 等量 SafeGreedy − 池 Nm 全量'),
             ('Vx-N', 'Vx', 'N', 'Nm + 完整自我对弈 − 池 Nm 全量')]
# earlier separate measurements (score %, same opponent) for the pre-registered comparison (section 0.9)
OLD = {'D3': ('对 SafeGreedy，第一轮条件 b', 94.9, 85.2, +9.7, 'pos'),
       'D4': ('对第一代 Nm 价值玩家 s0 的头对头，第二轮第 2 节', 49.6, 56.3, -6.6, 'neg'),
       'V1o-Nmt': ('同上头对头，第二轮第 4 条', 36.9, 44.3, -7.5, 'neg')}
SEEDS = np.arange(7000, 7250)


def logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def fit_bt(N, S, iters=100):
    """N[i, j] games, S[i, j] score of i vs j (S + S.T = N). Newton on r[1:], r[0] = 0."""
    k = N.shape[0]; r = np.zeros(k)
    for _ in range(iters):
        P = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
        g = (S - N * P).sum(1)
        W = N * P * (1 - P)
        Hm = -np.diag(W.sum(1)) + W
        step = np.linalg.solve(Hm[1:, 1:] - 1e-9 * np.eye(k - 1), -g[1:])
        r[1:] += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return r


def deviance(N, S, r):
    P = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
    iu = np.triu_indices(N.shape[0], 1)
    n, s, p = N[iu], S[iu], P[iu]; m = n > 0
    n, s, p = n[m], s[m], p[m]
    G = 0.0
    for a, e in ((s, n * p), (n - s, n * (1 - p))):
        ok = a > 0
        G += 2 * np.sum(a[ok] * np.log(a[ok] / e[ok]))
    return float(G), int(m.sum())


def load(allow_missing):
    man = json.load(open(D / 'games_cs/plans/manifest.json'))
    games, problems, incomplete, src = [], [], Counter(), Counter()
    cache = {}
    for e in man['entries']:
        f = Path(e['file'])
        if not f.exists():
            if allow_missing:
                problems.append(('missing file', str(f))); continue
            raise SystemExit(f'missing {f}')
        if f not in cache:
            cache[f] = [json.loads(l) for l in open(f) if l.strip()]
        by = defaultdict(dict)
        for r in cache[f]:
            if not e['lo'] <= r['seed'] <= e['hi']:
                continue
            if 'error' in r or r.get('aborted'):
                problems.append(('error' if 'error' in r else 'aborted', f.name, r['seed'], r['side'], r.get('error')))
                continue
            by[r['seed']][r['side']] = r
        want = e['hi'] - e['lo'] + 1
        for sd in range(e['lo'], e['hi'] + 1):
            v = by.get(sd, {})
            if len(v) != 2:
                incomplete[e['pair']] += 1
                continue
            for r in v.values():
                games.append(dict(A=e['A'], i=e['i'], B=e['B'], j=e['j'], host=e['host'], reused=e['reused'],
                                  seed=sd, side=r['side'], score=r['score'], reason=r['win_reason'], loser=r['loser'],
                                  draw=r['draw'], turn=r['final_turn'], eng=r.get('engine_commit'), pair=e['pair']))
        src[(e['pair'], e['host'], e['reused'])] += 2 * want
    return man, games, problems, incomplete, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--allow-missing', action='store_true')
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261126)
    man, games, problems, incomplete, src = load(a.allow_missing)
    K = len(CFG); ci = {c: n for n, c in enumerate(CFG)}
    # model index: SG = 0, config c seed s -> 1 + 5 * (ci[c] - 1) + s
    def mid(c, s):
        return 0 if c == 'SG' else 1 + 5 * (ci[c] - 1) + s
    MN = 1 + 5 * (K - 1)
    MNAME = ['SG'] + [f'{c}{s}' for c in CFG[1:] for s in range(5)]
    A = np.array([ci[g['A']] for g in games]); B = np.array([ci[g['B']] for g in games])
    MA = np.array([mid(g['A'], g['i']) for g in games]); MB = np.array([mid(g['B'], g['j'] or 0) for g in games])
    SD = np.array([g['seed'] - 7000 for g in games]); SC = np.array([g['score'] for g in games], float)
    ng = len(games)
    print(f'{ng} games loaded; problems {len(problems)}; incomplete seeds {dict(incomplete)}')

    def mats(w, idxA, idxB, k):
        N = np.bincount(idxA * k + idxB, weights=w, minlength=k * k).reshape(k, k)
        Sab = np.bincount(idxA * k + idxB, weights=w * SC, minlength=k * k).reshape(k, k)
        Nt = N + N.T
        St = Sab + (N.T - Sab.T)   # i vs j: i's score as A, plus (games as B) - (A's score there)
        return Nt, St

    w1 = np.ones(ng)
    Nf, Sf = mats(w1, A, B, K); rf = fit_bt(Nf, Sf)
    Nm_, Sm_ = mats(w1, MA, MB, MN); rm = fit_bt(Nm_, Sm_)
    # ---- two-level bootstrap
    cfg_of_model = np.array([0] + [1 + (m - 1) // 5 for m in range(1, MN)])
    RB, RBm, PB = [], [], []
    for b in range(a.boot):
        c = np.ones(MN)
        for k_ in range(1, K):
            c[1 + 5 * (k_ - 1): 1 + 5 * k_] = np.bincount(rng.integers(0, 5, 5), minlength=5)
        ws = np.bincount(rng.integers(0, len(SEEDS), len(SEEDS)), minlength=len(SEEDS)).astype(float)
        w = ws[SD] * c[MA] * c[MB]
        N_, S_ = mats(w, A, B, K)
        RB.append(fit_bt(N_, S_))
        with np.errstate(invalid='ignore', divide='ignore'):
            PB.append(S_ / N_)
        # model-level: game seeds only
        wm = ws[SD]
        N2, S2 = mats(wm, MA, MB, MN)
        RBm.append(fit_bt(N2, S2))
    RB = np.array(RB) * E; RBm = np.array(RBm) * E; PB = np.array(PB)
    elo = rf * E; elom = rm * E
    lo, hi = np.percentile(RB, [2.5, 97.5], axis=0)
    mlo, mhi = np.percentile(RBm, [2.5, 97.5], axis=0)
    Pobs = Sf / np.where(Nf > 0, Nf, np.nan)
    PL, PH = np.nanpercentile(PB, [2.5, 97.5], axis=0); PSE = np.nanstd(PB, axis=0, ddof=1)

    def diff(x, y, R=RB, base=elo):
        d = R[:, ci[x]] - R[:, ci[y]]
        return float(base[ci[x]] - base[ci[y]]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    def verdict(l_, h_):
        return '显著为正' if l_ > 0 else ('显著为负' if h_ < 0 else '区间含 0')
    prim = {}
    for key, x, y, lab in PRIMARY + SECONDARY:
        d, l_, h_ = diff(x, y)
        # model-level: mean of the 5 model Elos per config (two-level: model resampling on the model-level fit is
        # approximated by resampling model Elos from the seed-bootstrap draws)
        mx = elom[1 + 5 * (ci[x] - 1): 1 + 5 * ci[x]].mean(); my = elom[1 + 5 * (ci[y] - 1): 1 + 5 * ci[y]].mean()
        dd = []
        for b in range(a.boot):
            px = rng.integers(0, 5, 5); py = rng.integers(0, 5, 5)
            dd.append(RBm[b, 1 + 5 * (ci[x] - 1) + px].mean() - RBm[b, 1 + 5 * (ci[y] - 1) + py].mean())
        prim[key] = dict(label=lab, x=x, y=y, elo=d, lo=l_, hi=h_, half=(h_ - l_) / 2, verdict=verdict(l_, h_),
                         model_level=float(mx - my), model_lo=float(np.percentile(dd, 2.5)),
                         model_hi=float(np.percentile(dd, 97.5)))
    # direct scores (no model) for the comparisons, with two-level bootstrap intervals
    direct = {}
    for key, x, y, lab in PRIMARY + SECONDARY:
        i_, j_ = ci[x], ci[y]
        direct[key] = dict(score=float(Pobs[i_, j_]), lo=float(PL[i_, j_]), hi=float(PH[i_, j_]), n=int(Nf[i_, j_]),
                           bt_pred=float(1 / (1 + math.exp(-(rf[i_] - rf[j_])))))
    # common opponents: score of x and of y against every other participant
    common = {}
    for key, x, y, lab in PRIMARY:
        common[key] = [dict(opp=o, x=float(Pobs[ci[x], ci[o]]), y=float(Pobs[ci[y], ci[o]]),
                            nx=int(Nf[ci[x], ci[o]]), ny=int(Nf[ci[y], ci[o]]))
                       for o in CFG if o not in (x, y) and Nf[ci[x], ci[o]] > 0 and Nf[ci[y], ci[o]] > 0]
    # single-opponent ("old method") Elo differences on these data: logit of each config's pooled score vs SG / vs N
    single = {}
    for key, x, y, lab in PRIMARY + SECONDARY:
        row = {}
        for o in ('SG', 'N'):
            if o in (x, y) or Nf[ci[x], ci[o]] == 0 or Nf[ci[y], ci[o]] == 0:
                continue
            v = E * (logit(Pobs[ci[x], ci[o]]) - logit(Pobs[ci[y], ci[o]]))
            bb = [E * (logit(PB[b, ci[x], ci[o]]) - logit(PB[b, ci[y], ci[o]])) for b in range(a.boot)]
            row[o] = dict(elo=v, lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)),
                          px=float(Pobs[ci[x], ci[o]]), py=float(Pobs[ci[y], ci[o]]))
        single[key] = row
    olds = {k: dict(source=s, x=px, y=py, diff_points=dp, verdict_old=v,
                    elo_old=E * (logit(px / 100) - logit(py / 100))) for k, (s, px, py, dp, v) in OLD.items()}
    # ---- goodness of fit (configuration level)
    G, npairs = deviance(Nf, Sf, rf); df = npairs - (K - 1)
    pG = float(1 - stats.chi2.cdf(G, df))
    Pf = 1 / (1 + np.exp(-(rf[:, None] - rf[None, :])))
    iu = [(i, j) for i in range(K) for j in range(i + 1, K) if Nf[i, j] > 0]
    X2b = sum((Pobs[i, j] - Pf[i, j]) ** 2 / (Pf[i, j] * (1 - Pf[i, j]) / Nf[i, j]) for i, j in iu)
    X2r = sum((Pobs[i, j] - Pf[i, j]) ** 2 / PSE[i, j] ** 2 for i, j in iu)
    Gb = []
    for _ in range(a.boot):
        Sb = np.zeros((K, K))
        for i, j in iu:
            s = rng.binomial(int(round(Nf[i, j])), Pf[i, j]); Sb[i, j] = s; Sb[j, i] = Nf[i, j] - s
        Gb.append(deviance(Nf, Sb, fit_bt(Nf, Sb))[0])
    pGb = float(np.mean(np.array(Gb) >= G))
    cells = sorted([dict(row=CFG[i], col=CFG[j], obs=float(Pobs[i, j]), pred=float(Pf[i, j]), n=int(Nf[i, j]),
                         resid=float(100 * (Pobs[i, j] - Pf[i, j])),
                         z_binom=float((Pobs[i, j] - Pf[i, j]) / math.sqrt(Pf[i, j] * (1 - Pf[i, j]) / Nf[i, j])),
                         z_boot=float((Pobs[i, j] - Pf[i, j]) / PSE[i, j]), half=float((PH[i, j] - PL[i, j]) / 2))
                    for i, j in iu], key=lambda c: -abs(c['z_boot']))
    # intransitive triples on configurations
    cyc_pt, cyc_sig = [], []
    for x, y, z in itertools.permutations(range(K), 3):
        if x != min(x, y, z):
            continue
        if Pobs[x, y] > .5 and Pobs[y, z] > .5 and Pobs[z, x] > .5:
            cyc_pt.append([CFG[x], CFG[y], CFG[z], float(Pobs[x, y]), float(Pobs[y, z]), float(Pobs[z, x])])
            if PL[x, y] > .5 and PL[y, z] > .5 and PL[z, x] > .5:
                cyc_sig.append([CFG[x], CFG[y], CFG[z]])
    viol = []
    for i, j in iu:
        h_, l_ = (i, j) if rf[i] > rf[j] else (j, i)
        if Pobs[l_, h_] > .5:
            viol.append(dict(lower=CFG[l_], higher=CFG[h_], score=float(Pobs[l_, h_]), lo=float(PL[l_, h_]),
                             hi=float(PH[l_, h_]), sig=bool(PL[l_, h_] > .5)))
    # model level fit
    Gm, npm = deviance(Nm_, Sm_, rm); dfm = npm - (MN - 1)
    Gmb = []
    Pm = 1 / (1 + np.exp(-(rm[:, None] - rm[None, :])))
    ium = [(i, j) for i in range(MN) for j in range(i + 1, MN) if Nm_[i, j] > 0]
    for _ in range(min(a.boot, 500)):
        Sb = np.zeros((MN, MN))
        for i, j in ium:
            s = rng.binomial(int(round(Nm_[i, j])), Pm[i, j]); Sb[i, j] = s; Sb[j, i] = Nm_[i, j] - s
        Gmb.append(deviance(Nm_, Sb, fit_bt(Nm_, Sb))[0])
    pGmb = float(np.mean(np.array(Gmb) >= Gm))
    # family-level predictions on the model-pair cells vs the model-level fit (likelihood ratio, descriptive)
    rfm = np.array([rf[cfg_of_model[m]] for m in range(MN)])
    Gfm, _ = deviance(Nm_, Sm_, rfm)
    LR = Gfm - Gm; dfLR = (MN - 1) - (K - 1)
    # per config: seed spread of model Elos
    spread = {c: dict(elos=[float(x) for x in elom[1 + 5 * (ci[c] - 1): 1 + 5 * ci[c]]],
                      lo=[float(x) for x in mlo[1 + 5 * (ci[c] - 1): 1 + 5 * ci[c]]],
                      hi=[float(x) for x in mhi[1 + 5 * (ci[c] - 1): 1 + 5 * ci[c]]]) for c in CFG[1:]}
    for c in spread:
        e_ = np.array(spread[c]['elos']); se = (np.array(spread[c]['hi']) - np.array(spread[c]['lo'])) / (2 * 1.96)
        Q = float(np.sum((e_ - np.average(e_, weights=1 / se ** 2)) ** 2 / se ** 2))
        spread[c].update(mean=float(e_.mean()), sd=float(e_.std(ddof=1)), noise_sd=float(np.mean(se)), Q=Q,
                         p=float(1 - stats.chi2.cdf(Q, 4)))
    # ---- endings per configuration (both participants of every game), split vs value players / vs SG
    end = defaultdict(Counter)
    for g in games:
        for who, c, my_side_is_row in (('A', g['A'], True), ('B', g['B'], False)):
            if c == 'SG':
                continue
            other = g['B'] if who == 'A' else g['A']
            col = 'vsSG' if other == 'SG' else 'vsV'
            myside = g['side'] if my_side_is_row else ('USA' if g['side'] == 'USSR' else 'USSR')
            e_ = end[(c, col)]; e_['n'] += 1; e_['turn'] += g['turn']
            if g['draw']:
                e_['draw'] += 1
            elif g['loser'] == myside:
                e_['loss'] += 1
                if g['reason'] in SELF:
                    e_['self'] += 1
                    if g['reason'] == 'defcon':
                        e_['defcon'] += 1
                else:
                    e_['other_loss'] += 1
            else:
                e_['win'] += 1
                if g['reason'] in SELF:
                    e_['opp_self'] += 1
    endings = {f'{c}|{col}': dict(v) for (c, col), v in end.items()}
    # per-host check on remote pairs: pooled score of the plan's player by host
    hostcmp = defaultdict(lambda: defaultdict(list))
    for g in games:
        hostcmp[g['pair']][g['host']].append(g['score'])
    hostcmp = {p: {h: (float(np.mean(v)), len(v)) for h, v in d.items()} for p, d in hostcmp.items()}
    engines = Counter((g['host'], g['eng'] or ('dd93090 (round 1)' if g['reused'] and g['B'] == 'SG' else 'remote/none'))
                      for g in games)
    res = dict(configs=CFG, names=NAME, games=ng, problems=problems, incomplete=dict(incomplete),
               sources=[dict(pair=k[0], host=k[1], reused=k[2], games=v) for k, v in src.items()],
               engines={f'{k[0]}|{k[1]}': v for k, v in engines.items()},
               elo=dict(zip(CFG, map(float, elo))), elo_lo=dict(zip(CFG, map(float, lo))),
               elo_hi=dict(zip(CFG, map(float, hi))), primary=prim, direct=direct, common=common, single=single,
               old=olds, gof=dict(G2=G, df=df, p_chi2=pG, p_param_boot=pGb, X2_binom=float(X2b),
                                  p_X2_binom=float(1 - stats.chi2.cdf(X2b, df)), X2_boot=float(X2r),
                                  p_X2_boot=float(1 - stats.chi2.cdf(X2r, df))),
               cells=cells, cycles_point=cyc_pt, cycles_sig=cyc_sig, order_violations=viol,
               model_level=dict(G2=Gm, df=dfm, p_chi2=float(1 - stats.chi2.cdf(Gm, dfm)), p_param_boot=pGmb,
                                LR_family_vs_model=float(LR), df_LR=dfLR, p_LR=float(1 - stats.chi2.cdf(LR, dfLR)),
                                elo=dict(zip(MNAME, map(float, elom))), spread=spread),
               matrix=dict(score=np.nan_to_num(Pobs, nan=-1).tolist(), lo=np.nan_to_num(PL, nan=-1).tolist(),
                           hi=np.nan_to_num(PH, nan=-1).tolist(), n=Nf.tolist()),
               endings=endings, by_host=hostcmp, boot=a.boot)
    json.dump(res, open(out / 'cs.json', 'w'), indent=1, default=float)
    # ---- markdown
    f1 = lambda x: '—' if x != x else f'{100 * x:.1f}'   # noqa: E731
    order = list(np.argsort(-rf))
    md = ['# 共同尺子交叉对打（analysis/analyze_cs.py 自动生成）', '',
          f'{ng} 局；报错 / 中止 {len(problems)}；缺一边的种子 {dict(incomplete) or 0}；bootstrap {a.boot} 次。', '',
          '## 配置级 BT / Elo（SafeGreedy = 0，两层 bootstrap 95%）', '', '| 配置 | Elo | 95% | 半宽 |', '|---|---|---|---|']
    for i in order:
        md.append(f'| {NAME[CFG[i]]} | {elo[i]:.0f} | {lo[i]:.0f} .. {hi[i]:.0f} | {(hi[i] - lo[i]) / 2:.0f} |')
    md += ['', '## 主要与次要差（Elo）', '', '| 记号 | 比较 | 配置级 Elo 差 | 两层 95% | 判读 | 模型级（5 个模型均值之差） | 模型级 95% |',
           '|---|---|---|---|---|---|---|']
    for key, *_ in PRIMARY + SECONDARY:
        p = prim[key]
        md.append(f"| {key} | {p['label']} | {p['elo']:+.0f} | {p['lo']:+.0f} .. {p['hi']:+.0f} | {p['verdict']} | "
                  f"{p['model_level']:+.0f} | {p['model_lo']:+.0f} .. {p['model_hi']:+.0f} |")
    md += ['', '## 直接对打（不经模型）', '', '| 记号 | x 对 y 的得分% | 两层 95% | 局数 | BT 预测% |', '|---|---|---|---|---|']
    for key, *_ in PRIMARY + SECONDARY:
        d = direct[key]
        md.append(f"| {key} | {f1(d['score'])} | {f1(d['lo'])} .. {f1(d['hi'])} | {d['n']} | {f1(d['bt_pred'])} |")
    md += ['', '## 单一对手的 Elo 差（旧量法在本次数据上）', '', '| 记号 | 对手 | x 得分% | y 得分% | Elo 差 | 95% |', '|---|---|---|---|---|---|']
    for key, *_ in PRIMARY + SECONDARY:
        for o, v in single[key].items():
            md.append(f"| {key} | {NAME[o]} | {f1(v['px'])} | {f1(v['py'])} | {v['elo']:+.0f} | {v['lo']:+.0f} .. {v['hi']:+.0f} |")
    md += ['', '原先的结果换算成 Elo：' + '；'.join(f"{k} {v['source']}：{v['x']} 对 {v['y']}，{v['diff_points']:+.1f} 分 → "
                                              f"{v['elo_old']:+.0f} Elo" for k, v in olds.items()), '',
           '## 得分矩阵（行对列的得分%，[两层 95%]，局数）', '',
           '| 行 \\ 列 | ' + ' | '.join(NAME[CFG[c]] for c in order) + ' |', '|---' * (K + 1) + '|']
    for i in order:
        md.append(f'| {NAME[CFG[i]]} | ' + ' | '.join('—' if i == j else (
            f'{f1(Pobs[i, j])} [{f1(PL[i, j])}, {f1(PH[i, j])}] ({int(Nf[i, j])})' if Nf[i, j] else 'n/a') for j in order) + ' |')
    gf = res['gof']
    md += ['', '## 拟合优度', '',
           f"配置级：G² = {gf['G2']:.1f}，自由度 {gf['df']}，卡方 p = {gf['p_chi2']:.3g}，参数 bootstrap p = {gf['p_param_boot']:.3g}；"
           f"Pearson X²（二项方差）= {gf['X2_binom']:.1f}，p = {gf['p_X2_binom']:.3g}；Pearson X²（两层 bootstrap 方差）= "
           f"{gf['X2_boot']:.1f}，p = {gf['p_X2_boot']:.3g}。", '',
           f"模型级：G² = {Gm:.1f}，自由度 {dfm}，卡方 p = {res['model_level']['p_chi2']:.3g}，参数 bootstrap p = {pGmb:.3g}"
           f"（{min(a.boot, 500)} 次）。配置级对模型级的似然比 {LR:.1f}，自由度 {dfLR}，p = {res['model_level']['p_LR']:.3g}。", '',
           '| 对子 | 观测% | BT 预测% | 残差（分） | z（二项） | z（两层 bootstrap） | 观测区间半宽（分） | 局数 |', '|---|---|---|---|---|---|---|---|']
    for c in cells:
        md.append(f"| {NAME[c['row']]} 对 {NAME[c['col']]} | {f1(c['obs'])} | {f1(c['pred'])} | {c['resid']:+.1f} | "
                  f"{c['z_binom']:+.2f} | {c['z_boot']:+.2f} | {100 * c['half']:.1f} | {c['n']} |")
    md += ['', f'点估计上的非传递三元组：{cyc_pt or "无"}；三条边区间都在 50% 以上的：{cyc_sig or "无"}。', '',
           '排名较低者赢了排名较高者的对子：' + ('；'.join(f"{NAME[v['lower']]} 对 {NAME[v['higher']]} {f1(v['score'])}% "
                                               f"[{f1(v['lo'])}, {f1(v['hi'])}]{'（显著）' if v['sig'] else ''}" for v in viol) or '无'),
           '', '## 模型级 Elo（只对对局种子 bootstrap）', '', '| 配置 | s0 | s1 | s2 | s3 | s4 | 均值 | 种子 sd | 噪声 sd | Cochran p |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for c in CFG[1:]:
        s = spread[c]
        md.append(f"| {NAME[c]} | " + ' | '.join(f'{x:.0f}' for x in s['elos']) +
                  f" | {s['mean']:.0f} | {s['sd']:.0f} | {s['noise_sd']:.0f} | {s['p']:.3g} |")
    md += ['', '## 终局方式（每个配置在它参加的全部对局里，%）', '',
           '| 配置 | 对手 | 局数 | 胜 | 己方即时判负 | 其中 DEFCON | 其他负 | 平 | 对方即时判负 | 平均结束回合 |', '|---|---|---|---|---|---|---|---|---|---|']
    for c in CFG[1:]:
        for col, lab in (('vsV', '价值玩家'), ('vsSG', 'SafeGreedy')):
            e_ = end.get((c, col))
            if not e_:
                continue
            n = e_['n']
            md.append(f"| {NAME[c]} | {lab} | {n} | {100 * e_['win'] / n:.1f} | {100 * e_['self'] / n:.1f} | "
                      f"{100 * e_['defcon'] / n:.1f} | {100 * e_['other_loss'] / n:.1f} | {100 * e_['draw'] / n:.1f} | "
                      f"{100 * e_['opp_self'] / n:.1f} | {e_['turn'] / n:.2f} |")
    md += ['', '## 来源', '', '| 对子 | 机器 | 复用 | 计划局数 |', '|---|---|---|---|']
    for k, v in sorted(src.items()):
        md.append(f'| {k[0]} | {k[1]} | {"是" if k[2] else "否"} | {v} |')
    md += ['', '远程对子分机器的得分（计划里「玩家」一方）：' + '；'.join(
        f"{p}: " + ', '.join(f'{h} {100 * m:.1f}% ({n})' for h, (m, n) in d.items()) for p, d in hostcmp.items() if len(d) > 1)]
    md += ['', f'报错 / 中止行：{problems or "无"}', f'引擎：{dict(engines)}']
    (out / 'cs.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md[:40]))


if __name__ == '__main__':
    main()
