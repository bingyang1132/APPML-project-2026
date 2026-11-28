"""Final-player rescale: the pre-registered statistics (the final-scale pre-registration section 0.4).

Three scales, all read with the same rules as the original scale (no error, not aborted, seed in range, both sides
of a seed present) and fitted with analyze_cs.fit_bt:
  O  original reading : analyze_cs.load (48,500 common-scale games) + games_cs_cap manifest (9,700)
  S  settled reading  : settled_rescale/plans/manifest.json (32,700)
  F  final player     : final_scale/plans/manifest.json (67,500)

Joint bootstrap (2,000 draws): per draw ONE c(model) (training-seed multiplicities inside every configuration) and
ONE w(seed) (seeds 7000-7249), used for all three scales:
  two-layer   : configuration level, game weight w * c(A_i) * c(B_j); model level, game weight w, configuration
                means = c-weighted means of model Elos                                  -> intervals of each scale
  fixed nets  : the same w with c = 1 (configuration level: game weight w; model level: plain means)
                                                                                         -> change (a), primary
Changes F - O, F - S, S - O get (a) fixed-net and (b) two-layer intervals from the same draws.

    python analysis/final_scale/analyze_final.py --out <data>/final_scale/analysis [--scale-only]
        [--pred-final <json>]      (final-player decision-level predictions for the capacity models, appendix 0.9)

--scale-only: never reads the capacity games of the final scale (nor, for symmetry, of the other two), fits the
model-level Elo of the 41 scale participants on F and writes <out>/elo_boot_final.npz (elo_boot.py layout) and
<out>/final_scale_only.json for the metric-validity re-run; used before the appendix is written.
"""
from __future__ import annotations

import argparse, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis')); sys.path.insert(0, str(EXP / 'analysis' / 'settled_rescale'))
sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity'))
import analyze_cs as A  # noqa: E402
import analyze_rescale as R  # noqa: E402

D = A.D
FINM = D / 'final_scale/plans/manifest.json'
SETM = D / 'settled_rescale/plans/manifest.json'
CAPM = D / 'games_cs_cap/plans/manifest.json'
CFG, CI, MODELS, MI, NSEED, CAPC, NAME = R.CFG, R.CI, R.MODELS, R.MI, R.NSEED, R.CAPC, R.NAME
SCALES = ['O', 'S', 'F']
SNAME = {'O': '旧玩家', 'S': '结算后读数', 'F': '最终版'}
CHANGES = [('F', 'O'), ('F', 'S'), ('S', 'O')]
PRED_LL = R.PRED_LL
PRED_DL_OLD = R.PRED_DL_OLD
SCALE_SECTIONS = ('key', 'other', 'sg')


def pct(x, q):
    return float(np.nanpercentile(x, q))


def ci(x):
    return pct(x, 2.5), pct(x, 97.5)


def verdict(lo, hi):
    return R.verdict(lo, hi)


def answer(v1, v2):
    if v1 == '显著为正' and v2 == '显著为正':
        return '是：两步都单调'
    if v1 == '显著为正' and v2 == '显著为负':
        return '否：不是单调的'
    if v1 == '显著为正':
        return '部分：第一步成立，第二步分辨不出'
    return '第一步在等数据量下不成立或分辨不出'


def classify(vs):
    """three verdicts -> pre-registered class (0.4)."""
    sig = [v for v in vs if v in ('显著为正', '显著为负', '对', '错')]
    if len(set(vs)) == 1:
        return '三套都分不出' if vs[0] in ('区间含 0', '未判定') else '三套都成立'
    if ('显著为正' in vs and '显著为负' in vs) or ('对' in vs and '错' in vs):
        return '显著反向'
    if sig:
        return '只在 ' + ' / '.join(SNAME[s] for s, v in zip(SCALES, vs) if v in sig) + ' 上成立'
    return '三套都分不出'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--scale-only', action='store_true')
    ap.add_argument('--pred-final', default=None)
    ap.add_argument('--pred-settled', default=str(D / 'settled_rescale/appendix/pred_settled.json'))
    ap.add_argument('--manifest', default=str(FINM))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261128)
    so = a.scale_only
    t0 = time.time()
    # ---------------- load
    _, old_s, p0, i0, _ = A.load(False)
    assert not p0 and not i0
    old_c, pc, ic = ([], [], Counter()) if so else R.read_manifest(json.load(open(CAPM))['entries'])
    sel = lambda man: [e for e in man if (not so) or e['section'] in SCALE_SECTIONS]  # noqa: E731
    set_g, ps, iss = R.read_manifest(sel(json.load(open(SETM))['entries']))
    fin_g, pf, iff = R.read_manifest(sel(json.load(open(a.manifest))['entries']))
    games = {'O': old_s + old_c, 'S': set_g, 'F': fin_g}
    print(f"loaded O {len(games['O'])}, S {len(games['S'])}, F {len(games['F'])}; F problems {len(pf)}, incomplete "
          f"{sum(iff.values())}; {time.time() - t0:.0f}s", flush=True)
    AR = {s: R.Arr(games[s]) for s in SCALES}
    one = {s: np.ones(len(AR[s].SC)) for s in SCALES}
    # ---------------- point fits
    ecfg = {s: R.cfg_fit(AR[s], one[s])[0] for s in SCALES}
    emod_s = {s: R.model_fit(AR[s], one[s], AR[s].scale)[0] for s in SCALES}
    emod_a = {s: R.model_fit(AR[s], one[s])[0] for s in SCALES} if not so else None
    _, NnF, SnF = R.cfg_fit(AR['F'], one['F'])
    _, NmF, SmF = R.model_fit(AR['F'], one['F'], AR['F'].scale)
    ref = json.load(open(D / 'analysis_cs/cs.json'))
    chk = {'O_cfg_vs_cs_json': max(abs(ecfg['O'][CI[c]] - ref['elo'][c]) for c in CFG)}
    rs = json.load(open(D / 'settled_rescale/analysis/rescale.json'))
    chk['S_cfg_vs_rescale_json'] = max(abs(ecfg['S'][CI[c]] - rs['config_elo'][c]['new']) for c in CFG)
    if not so:
        cap = json.load(open(D / 'analysis_cs_cap/cs_cap.json'))
        chk['O_model_vs_cs_cap_json'] = max(abs(emod_a['O'][MI[n]] - cap['elo'][n]) for n in MODELS)
        chk['S_model_vs_rescale_json'] = max(abs(emod_a['S'][MI[n]] - rs['model_elo_all'][n]['new']) for n in MODELS)
    print('checks', chk, flush=True)
    # ---------------- joint bootstrap
    B = a.boot
    RC2 = {s: [] for s in SCALES}; RC1 = {s: [] for s in SCALES}
    RMs = {s: [] for s in SCALES}; RMa = {s: [] for s in SCALES}; CM = []
    for b in range(B):
        cm = np.ones(len(MODELS))
        for c, k in NSEED.items():
            ids = [MI[f'{c}{s_}'] for s_ in range(k)]
            cm[ids] = np.bincount(rng.integers(0, k, k), minlength=k)
        ws = np.bincount(rng.integers(0, 250, 250), minlength=250).astype(float)
        for s in SCALES:
            x = AR[s]
            w = ws[x.SD]
            RC2[s].append(R.cfg_fit(x, w * cm[x.MA] * cm[x.MB])[0])
            RC1[s].append(R.cfg_fit(x, w)[0])
            RMs[s].append(R.model_fit(x, w, x.scale)[0])
            if not so:
                RMa[s].append(R.model_fit(x, w)[0])
        CM.append(cm)
        if b % 200 == 0:
            print(f'  boot {b}/{B} {time.time() - t0:.0f}s', flush=True)
    CM = np.array(CM)
    for dct in (RC2, RC1, RMs, RMa):
        for s in list(dct):
            dct[s] = np.array(dct[s])
    ONE = np.ones(len(MODELS))
    names = ['safe_greedy_static'] + [f'{R.CODE[c]}_s{s_}' for c in CFG[1:] for s_ in range(5)]
    np.savez(out / 'elo_boot_final.npz', names=np.array(names), elo=emod_s['F'][:41], draws=RMs['F'][:, :41],
             n_games=int(AR['F'].scale.sum()))
    res = {'n': {s: len(games[s]) for s in SCALES}, 'final_problems': pf, 'final_incomplete': dict(iff),
           'settled_problems': ps, 'boot': B, 'scale_only': so, 'checks': chk,
           'engines_final': dict(Counter(g['eng'] for g in fin_g))}
    res['cpu_per_game_final'] = {sec: float(np.mean([g['cpu'] for g in fin_g if g['section'] == sec and g['cpu'] is not None] or [np.nan]))
                                 for sec in sorted({g['section'] for g in fin_g})}
    res['cpu_total_hours_final'] = float(np.nansum([g['cpu'] or 0 for g in fin_g]) / 3600)
    # ---------------- Q1: configuration Elo, three scales
    res['config_elo'] = {c: {s: dict(pt=float(ecfg[s][CI[c]]), lo=ci(RC2[s][:, CI[c]])[0], hi=ci(RC2[s][:, CI[c]])[1])
                             for s in SCALES} for c in CFG}
    diffs = {}
    for key, x, y, lab in A.PRIMARY + A.SECONDARY:
        ix, iy = CI[x], CI[y]
        e = {'label': lab, 'x': x, 'y': y}
        d2 = {s: RC2[s][:, ix] - RC2[s][:, iy] for s in SCALES}
        d1 = {s: RC1[s][:, ix] - RC1[s][:, iy] for s in SCALES}
        for s in SCALES:
            lo, hi = ci(d2[s])
            e[s] = dict(pt=float(ecfg[s][ix] - ecfg[s][iy]), lo=lo, hi=hi, verdict=verdict(lo, hi), half=(hi - lo) / 2,
                        fixed_lo=ci(d1[s])[0], fixed_hi=ci(d1[s])[1])
            # model level (5-model means), two-layer
            mm = np.array([R.cfg_mean(RMs[s][b], x, CM[b]) - R.cfg_mean(RMs[s][b], y, CM[b]) for b in range(B)])
            e[s]['model_pt'] = R.cfg_mean(emod_s[s], x, ONE) - R.cfg_mean(emod_s[s], y, ONE)
            e[s]['model_lo'], e[s]['model_hi'] = ci(mm)
        for p, q in CHANGES:
            fa = d1[p] - d1[q]; fb = d2[p] - d2[q]
            e[f'{p}-{q}'] = dict(pt=e[p]['pt'] - e[q]['pt'], fixed_lo=ci(fa)[0], fixed_hi=ci(fa)[1],
                                 two_lo=ci(fb)[0], two_hi=ci(fb)[1],
                                 fixed_verdict='变了' if (ci(fa)[0] > 0 or ci(fa)[1] < 0) else '未检出变化',
                                 two_verdict='变了' if (ci(fb)[0] > 0 or ci(fb)[1] < 0) else '未检出变化')
        e['class'] = classify([e[s]['verdict'] for s in SCALES])
        diffs[key] = e
    res['diffs'] = diffs
    res['course_answer'] = {s: {'equal_data': answer(diffs['D1'][s]['verdict'], diffs['D2'][s]['verdict']),
                                'practice': answer(diffs['D3'][s]['verdict'], diffs['D4'][s]['verdict'])} for s in SCALES}
    # ranks
    v8 = [CI[c] for c in CFG[1:]]
    rk = {'order': {s: [CFG[i] for i in np.argsort(-ecfg[s]) if CFG[i] != 'SG'] for s in SCALES}}
    for p, q in CHANGES:
        rk[f'spearman_{p}{q}'] = float(stats.spearmanr(ecfg[p][v8], ecfg[q][v8]).correlation)
        rk[f'kendall_{p}{q}'] = float(stats.kendalltau(ecfg[p][v8], ecfg[q][v8]).correlation)
        flips = []
        for u in range(len(v8)):
            for v in range(u + 1, len(v8)):
                cx, cy = CFG[v8[u]], CFG[v8[v]]
                dq = ecfg[q][CI[cx]] - ecfg[q][CI[cy]]; dp = ecfg[p][CI[cx]] - ecfg[p][CI[cy]]
                if np.sign(dq) != np.sign(dp):
                    dist = RC2[p][:, CI[cx]] - RC2[p][:, CI[cy]]
                    flips.append(dict(x=cx, y=cy, before=float(dq), after=float(dp), lo=ci(dist)[0], hi=ci(dist)[1],
                                      significant=bool((ci(dist)[0] > 0 and dq < 0) or (ci(dist)[1] < 0 and dq > 0))))
        rk[f'flips_{p}{q}'] = flips
    m40 = np.arange(1, 41); cfg40 = np.repeat(np.arange(8), 5)

    def within(v):
        return np.concatenate([v[m40][cfg40 == c] - v[m40][cfg40 == c].mean() for c in range(8)])
    for p, q in CHANGES:
        rk[f'spearman40_{p}{q}'] = float(stats.spearmanr(emod_s[p][m40], emod_s[q][m40]).correlation)
        rk[f'spearman40_within_{p}{q}'] = float(stats.spearmanr(within(emod_s[p]), within(emod_s[q])).correlation)
    res['rank'] = rk
    res['seeds'] = {c: {s: dict(elo=[float(emod_s[s][MI[f'{c}{k}']]) for k in range(5)],
                                sd=float(np.std([emod_s[s][MI[f'{c}{k}']] for k in range(5)], ddof=1)),
                                noise_sd=float(np.mean(RMs[s][:, [MI[f'{c}{k}'] for k in range(5)]].std(0, ddof=1))))
                            for s in SCALES} for c in CFG[1:]}
    # goodness of fit of F
    G, npairs = A.deviance(NnF, SnF, ecfg['F'] / A.E)
    Gm, npm = A.deviance(NmF, SmF, emod_s['F'][~np.isnan(emod_s['F'])] / A.E)
    df = npairs - (len(CFG) - 1)
    Pobs = SnF / np.where(NnF > 0, NnF, np.nan)
    Pf = 1 / (1 + np.exp(-(ecfg['F'][:, None] - ecfg['F'][None, :]) / A.E))
    # bootstrap SE of pair scores (two-layer) for the Pearson X2
    rng2 = np.random.default_rng(7); PB = []
    x = AR['F']
    for b in range(500):
        cm = np.ones(len(MODELS))
        for c, k in NSEED.items():
            ids = [MI[f'{c}{s_}'] for s_ in range(k)]
            cm[ids] = np.bincount(rng2.integers(0, k, k), minlength=k)
        ws = np.bincount(rng2.integers(0, 250, 250), minlength=250).astype(float)
        w = ws[x.SD] * cm[x.MA] * cm[x.MB]; m = x.scale
        N_, S_ = R.mats(x.CA[m], x.CB[m], x.SC[m], w[m], len(CFG))
        with np.errstate(invalid='ignore', divide='ignore'):
            PB.append(S_ / N_)
    PSE = np.nanstd(np.array(PB), axis=0, ddof=1)
    iu = [(i, j) for i in range(len(CFG)) for j in range(i + 1, len(CFG)) if NnF[i, j] > 0]
    X2 = float(sum((Pobs[i, j] - Pf[i, j]) ** 2 / PSE[i, j] ** 2 for i, j in iu))
    res['gof_final'] = dict(G2=G, df=df, p=float(1 - stats.chi2.cdf(G, df)), X2_boot=X2,
                            p_X2_boot=float(1 - stats.chi2.cdf(X2, df)), model_G2=Gm, model_df=npm - 40,
                            model_p=float(1 - stats.chi2.cdf(Gm, npm - 40)))
    res['matrix_final'] = {f'{CFG[i]}|{CFG[j]}': [float(Pobs[i, j]), float(Pf[i, j]), int(NnF[i, j])] for i, j in iu}
    # ---------------- endings / DEFCON self-losses, three scales
    ce = list(CFG[1:]) + ([] if so else list(CAPC))
    capsec = ('cap', 'cap_sg')
    EN = {}
    EN['O'] = R.endings(old_s, set(CFG[1:])); EN['O'].update(R.endings(old_c, set(CAPC)) if not so else {})
    for s, gl in (('S', set_g), ('F', fin_g)):
        EN[s] = R.endings([g for g in gl if g['section'] in SCALE_SECTIONS], set(CFG[1:]))
        if not so:
            EN[s].update(R.endings([g for g in gl if g['section'] in capsec], set(CAPC)))
    W = np.stack([np.bincount(rng.integers(0, 250, 250), minlength=250).astype(float) for _ in range(B)])
    cols = ['win', 'draw', 'self', 'defcon', 'defcon_t2', 'other_loss', 'opp_self']
    endtab, chg = {}, {f'{p}-{q}': {} for p, q in CHANGES}
    bootrate = {}
    for c in ce:
        for col in ('V', 'SG'):
            rows = {s: EN[s].get((c, col)) for s in SCALES}
            if any(v is None for v in rows.values()):
                continue
            ent = {}
            for s in SCALES:
                r_ = rows[s]
                ent[s] = {'n': len(r_), **{nm: float(100 * r_[:, 2 + q].mean()) for q, nm in enumerate(cols)},
                          'turn': float(r_[:, 9].mean())}
                sd_ = r_[:, 0].astype(int)
                for nm, q in (('self', 4), ('defcon', 5), ('defcon_t2', 6)):
                    bootrate[(c, col, s, nm)] = 100 * (W[:, sd_] @ r_[:, q]) / W[:, sd_].sum(1)
                lo_, hi_ = ci(bootrate[(c, col, s, 'self')]); ent[s]['self_lo'] = lo_; ent[s]['self_hi'] = hi_
            for p, q in CHANGES:
                for nm in ('self', 'defcon', 'defcon_t2'):
                    d = bootrate[(c, col, p, nm)] - bootrate[(c, col, q, nm)]
                    ent[f'{p}-{q}_{nm}'] = dict(pt=ent[p][nm] - ent[q][nm], lo=ci(d)[0], hi=ci(d)[1], sd=float(d.std(ddof=1)))
                    if col == 'V' and nm == 'self':
                        chg[f'{p}-{q}'][c] = d
            endtab[f'{c}|{col}'] = ent
    res['endings'] = endtab
    het = {}
    for k_, dd in chg.items():
        cs_ = [c for c in ce if c in dd]
        dv = np.array([endtab[f'{c}|V'][f'{k_}_self']['pt'] for c in cs_]); sdv = np.array([dd[c].std(ddof=1) for c in cs_])
        wv = 1 / sdv ** 2; mu = float((wv * dv).sum() / wv.sum()); Q = float((wv * (dv - mu) ** 2).sum())
        het[k_] = dict(configs=cs_, pooled=mu, Q=Q, df=len(cs_) - 1, p=float(1 - stats.chi2.cdf(Q, len(cs_) - 1)),
                       min=float(dv.min()), max=float(dv.max()))
    # heterogeneity of the LEVEL of the final player's self-loss rate across the 8 scale configurations (descriptive)
    lv = [c for c in CFG[1:]]
    dv = np.array([endtab[f'{c}|V']['F']['self'] for c in lv]); sdv = np.array([bootrate[(c, 'V', 'F', 'self')].std(ddof=1) for c in lv])
    wv = 1 / sdv ** 2; mu = float((wv * dv).sum() / wv.sum()); Q = float((wv * (dv - mu) ** 2).sum())
    het['F_level_scale8'] = dict(configs=lv, pooled=mu, Q=Q, df=len(lv) - 1, p=float(1 - stats.chi2.cdf(Q, len(lv) - 1)),
                                 min=float(dv.min()), max=float(dv.max()))
    res['defcon_heterogeneity'] = het
    dist = {}
    for key, e in diffs.items():
        x_, y_ = e['x'], e['y']
        for k_ in ('F-O', 'F-S'):
            if x_ in chg[k_] and y_ in chg[k_]:
                d = chg[k_][x_] - chg[k_][y_]
                pt = endtab[f'{x_}|V'][f'{k_}_self']['pt'] - endtab[f'{y_}|V'][f'{k_}_self']['pt']
                half = e['F']['half']
                dist[f'{key}|{k_}'] = dict(points=pt, lo=ci(d)[0], hi=ci(d)[1], elo_bound=abs(pt) * 6.95, half=half,
                                           flag=bool(abs(pt) * 6.95 >= half / 2 and (ci(d)[0] > 0 or ci(d)[1] < 0)))
        # level difference in F itself (two sides' self-loss rates), descriptive
        d = bootrate[(x_, 'V', 'F', 'self')] - bootrate[(y_, 'V', 'F', 'self')]
        dist[f'{key}|F_level'] = dict(points=endtab[f'{x_}|V']['F']['self'] - endtab[f'{y_}|V']['F']['self'],
                                      lo=ci(d)[0], hi=ci(d)[1])

    def by_turn(gl, cfgset, sections=None):
        cnt = Counter(); n = 0
        for g in gl:
            if sections and g.get('section') not in sections:
                continue
            for role in ('A', 'B'):
                c = g[role]
                if c not in cfgset or g['A'] == 'SG' or g['B'] == 'SG':
                    continue
                n += 1
                myside = g['side'] if role == 'A' else ('USA' if g['side'] == 'USSR' else 'USSR')
                if (not g['draw']) and g['loser'] == myside and g['reason'] == 'defcon':
                    cnt[g['turn']] += 1
        return {'n': n, 'by_turn': {int(k): v for k, v in sorted(cnt.items())}}
    res['defcon_by_turn'] = {'O': by_turn(old_s, set(CFG[1:])), 'S': by_turn(set_g, set(CFG[1:]), ('key', 'other')),
                             'F': by_turn(fin_g, set(CFG[1:]), ('key', 'other'))}
    # ---------------- Q2: capacity
    if not so:
        PS = json.load(open(a.pred_settled)) if a.pred_settled and Path(a.pred_settled).exists() else None
        PF = json.load(open(a.pred_final)) if a.pred_final else None
        capres = {}
        trio = {s: ([], []) for s in SCALES}
        for c in CAPC:
            e = {}
            dd2, dd1 = {}, {}
            for s in SCALES:
                dd2[s] = np.array([R.cfg_mean(RMa[s][b], c, CM[b]) - R.cfg_mean(RMa[s][b], 'N', CM[b]) for b in range(B)])
                dd1[s] = np.array([R.cfg_mean(RMa[s][b], c, ONE) - R.cfg_mean(RMa[s][b], 'N', ONE) for b in range(B)])
                lo, hi = ci(dd2[s]); md = 1 if lo > 0 else (-1 if hi < 0 else 0)
                rb = lambda pred: '未判定' if md == 0 else ('对' if np.sign(pred) == md else '错')  # noqa: E731
                e[s] = dict(pt=R.cfg_mean(emod_a[s], c, ONE) - R.cfg_mean(emod_a[s], 'N', ONE), lo=lo, hi=hi,
                            verdict=verdict(lo, hi), fixed_lo=ci(dd1[s])[0], fixed_hi=ci(dd1[s])[1],
                            elo=R.cfg_mean(emod_a[s], c, ONE), N_elo=R.cfg_mean(emod_a[s], 'N', ONE),
                            ruleB_logloss=rb(PRED_LL[c]), ruleB_dl_original=rb(PRED_DL_OLD[c]))
                if PS is not None and c in PS.get('delta_sign', {}):
                    e[s]['ruleB_dl_settled'] = rb(PS['delta_sign'][c])
                if PF is not None and c in PF.get('delta_sign', {}):
                    e[s]['ruleB_dl_final'] = rb(PF['delta_sign'][c])
                if c != 'Rr':
                    trio[s][0].append(dd2[s]); trio[s][1].append(dd1[s])
            for p, q in CHANGES:
                fa = dd1[p] - dd1[q]; fb = dd2[p] - dd2[q]
                e[f'{p}-{q}'] = dict(pt=e[p]['pt'] - e[q]['pt'], fixed_lo=ci(fa)[0], fixed_hi=ci(fa)[1],
                                     two_lo=ci(fb)[0], two_hi=ci(fb)[1])
            e['class'] = classify([e[s]['verdict'] for s in SCALES])
            for rule in ('ruleB_logloss', 'ruleB_dl_original', 'ruleB_dl_settled', 'ruleB_dl_final'):
                if all(rule in e[s] for s in SCALES):
                    e[f'class_{rule}'] = classify([e[s][rule] for s in SCALES])
            if PF is not None and 'delta' in PF and c in PF['delta']:
                e['pred_dl_final_delta'] = PF['delta'][c]
            capres[c] = e
        et = {}
        for s in SCALES:
            t2 = np.mean(trio[s][0], 0); t1 = np.mean(trio[s][1], 0)
            lo, hi = ci(t2)
            et[s] = dict(pt=float(np.mean([capres[c][s]['pt'] for c in ('Cb', 'M64', 'M32')])), lo=lo, hi=hi,
                         verdict=verdict(lo, hi), fixed_lo=ci(t1)[0], fixed_hi=ci(t1)[1], _d2=t2, _d1=t1)
        for p, q in CHANGES:
            et[f'{p}-{q}'] = dict(pt=et[p]['pt'] - et[q]['pt'], fixed_lo=ci(et[p]['_d1'] - et[q]['_d1'])[0],
                                  fixed_hi=ci(et[p]['_d1'] - et[q]['_d1'])[1], two_lo=ci(et[p]['_d2'] - et[q]['_d2'])[0],
                                  two_hi=ci(et[p]['_d2'] - et[q]['_d2'])[1])
        for s in SCALES:
            et[s].pop('_d2'); et[s].pop('_d1')
        et['class'] = classify([et[s]['verdict'] for s in SCALES])
        capres['trio'] = et
        capres['models'] = {n: {s: float(emod_a[s][MI[n]]) for s in SCALES} | {'F_lo': ci(RMa['F'][:, MI[n]])[0],
                                                                                  'F_hi': ci(RMa['F'][:, MI[n]])[1]}
                            for n in MODELS[41:]}
        dsc = defaultdict(lambda: {s: [] for s in SCALES})
        for s, gl in (('O', old_c), ('S', [g for g in set_g if g['section'] in capsec]), ('F', [g for g in fin_g if g['section'] in capsec])):
            for g in gl:
                dsc[f"{g['A']}|{g['B']}"][s].append(g['score'])
        capres['direct'] = {k: {s: [float(np.mean(v[s])) if v[s] else None, len(v[s])] for s in SCALES} for k, v in dsc.items()}
        res['capacity'] = capres
        for c in CAPC:
            for k_ in ('F-O', 'F-S'):
                if c in chg[k_] and 'N' in chg[k_]:
                    d = chg[k_][c] - chg[k_]['N']
                    pt = endtab[f'{c}|V'][f'{k_}_self']['pt'] - endtab['N|V'][f'{k_}_self']['pt']
                    half = (capres[c]['F']['hi'] - capres[c]['F']['lo']) / 2
                    dist[f'{c}-N|{k_}'] = dict(points=pt, lo=ci(d)[0], hi=ci(d)[1], elo_bound=abs(pt) * 6.95, half=half,
                                               flag=bool(abs(pt) * 6.95 >= half / 2 and (ci(d)[0] > 0 or ci(d)[1] < 0)))
        res['model_elo_all'] = {n: {s: float(emod_a[s][MI[n]]) for s in SCALES} for n in MODELS}
    res['defcon_distortion'] = dist
    res['model_elo_scale'] = {n: {s: float(emod_s[s][MI[n]]) for s in SCALES} | {'F_lo': ci(RMs['F'][:, MI[n]])[0],
                                                                                   'F_hi': ci(RMs['F'][:, MI[n]])[1]}
                              for n in R.SCALE_MODELS}
    # validity-compatible view of the final scale (validity_rescale.py reads diffs[k]['new'/'new_lo'/'new_hi'/'x'/'y'])
    res['diffs_compat'] = {k: dict(x=e['x'], y=e['y'], new=e['F']['pt'], new_lo=e['F']['lo'], new_hi=e['F']['hi'])
                           for k, e in diffs.items()}
    tag = 'final_scale_only' if so else 'final'
    json.dump(res, open(out / f'{tag}.json', 'w'), indent=1, default=float)
    write_md(res, out / f'{tag}.md')
    print(f'done {time.time() - t0:.0f}s')
    print(open(out / f'{tag}.md').read()[:8000])


def write_md(r, path):
    f0 = lambda x: f'{x:+.0f}'   # noqa: E731
    iv = lambda lo, hi: f'[{lo:+.0f}, {hi:+.0f}]'   # noqa: E731
    L = ['# 最终版玩家重做强弱刻度（analyze_final.py 自动生成）', '',
         f"局数：旧 {r['n']['O']:,}、结算后 {r['n']['S']:,}、最终 {r['n']['F']:,}；最终局报错 / 中止 {len(r['final_problems'])}；缺一边的种子 "
         f"{sum(r['final_incomplete'].values())}；引擎 {r['engines_final']}；bootstrap {r['boot']} 次；核对 {r['checks']}。", '',
         f"最终局每局 CPU 秒（按部分）：{ {k: round(v, 1) for k, v in r['cpu_per_game_final'].items()} }；总 CPU {r['cpu_total_hours_final']:.0f} 核时。", '',
         '## 配置级 Elo（SafeGreedy = 0，两层 95%）', '', '| 配置 | 旧 | 结算后 | 最终 |', '|---|---|---|---|']
    for c in r['rank']['order']['F']:
        e = r['config_elo'][c]
        L.append(f"| {R.NAME[c]} | " + ' | '.join(f"{e[s]['pt']:.0f} [{e[s]['lo']:.0f}, {e[s]['hi']:.0f}]" for s in SCALES) + ' |')
    L += ['', '## 差（配置级；两层 95%）与变化量（(a) 同一批网络 / (b) 两层）', '',
          '| 记号 | 比较 | 旧 | 结算后 | 最终 | 最终 − 旧 (a) | (b) | 最终 − 结算后 (a) | (b) | 结算后 − 旧 (a) | 归类 |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for k, d in r['diffs'].items():
        cells = [f"{f0(d[s]['pt'])} {iv(d[s]['lo'], d[s]['hi'])} {d[s]['verdict']}" for s in SCALES]
        ch = []
        for pq in ('F-O', 'F-S'):
            c_ = d[pq]
            ch += [f"{f0(c_['pt'])} {iv(c_['fixed_lo'], c_['fixed_hi'])}", iv(c_['two_lo'], c_['two_hi'])]
        so_ = d['S-O']
        L.append(f"| {k} | {d['label']} | " + ' | '.join(cells) + ' | ' + ' | '.join(ch) +
                 f" | {f0(so_['pt'])} {iv(so_['fixed_lo'], so_['fixed_hi'])} | {d['class']} |")
    L += ['', '模型级（5 个模型均值之差，两层）：' + '；'.join(
        f"{k} " + ' / '.join(f"{f0(d[s]['model_pt'])} {iv(d[s]['model_lo'], d[s]['model_hi'])}" for s in SCALES)
        for k, d in r['diffs'].items())]
    L += ['', '课程问题：' + '；'.join(f"{SNAME[s]} 等数据量 {v['equal_data']}，实际做法 {v['practice']}" for s, v in r['course_answer'].items()), '',
          '## 排序', '']
    rk = r['rank']
    for s in SCALES:
        L.append(f"- {SNAME[s]}：{' > '.join(R.NAME[c] for c in rk['order'][s])}")
    for p, q in CHANGES:
        L.append(f"- {p} 对 {q}：8 配置 Spearman {rk[f'spearman_{p}{q}']:.2f}，Kendall {rk[f'kendall_{p}{q}']:.2f}；40 模型 {rk[f'spearman40_{p}{q}']:.2f}，"
                 f"配置之内 {rk[f'spearman40_within_{p}{q}']:.2f}；翻转：" + ('；'.join(
                     f"{R.NAME[x['x']]} 对 {R.NAME[x['y']]} {f0(x['before'])} → {f0(x['after'])} {iv(x['lo'], x['hi'])}{'（显著反转）' if x['significant'] else ''}"
                     for x in rk[f'flips_{p}{q}']) or '无'))
    L += ['', '| 配置 | 旧 s0–s4 | 结算后 s0–s4 | 最终 s0–s4 | 种子 sd 旧 / 结算后 / 最终 | 最终单模型对局噪声 sd |', '|---|---|---|---|---|---|']
    for c, v in r['seeds'].items():
        L.append(f"| {R.NAME[c]} | " + ' | '.join(' / '.join(f'{x:.0f}' for x in v[s]['elo']) for s in SCALES) +
                 f" | {v['O']['sd']:.0f} / {v['S']['sd']:.0f} / {v['F']['sd']:.0f} | {v['F']['noise_sd']:.0f} |")
    g = r['gof_final']
    L += ['', f"最终刻度拟合优度：配置级 G² = {g['G2']:.1f}（自由度 {g['df']}，p = {g['p']:.3g}）；两层 bootstrap 方差的 Pearson X² = {g['X2_boot']:.1f}"
          f"（p = {g['p_X2_boot']:.3g}）；模型级 G² = {g['model_G2']:.1f}（自由度 {g['model_df']}，p = {g['model_p']:.3g}）。"]
    if 'capacity' in r:
        cp = r['capacity']
        L += ['', '## 容量模型 − 池 Nm 全量（模型级 BT，两层 95%）', '',
              '| 模型 | 旧 | 结算后 | 最终 | 最终 − 旧 (a) / (b) | 最终 − 结算后 (a) / (b) | 归类 | 规则 B log-loss 旧/结/终 | 规则 B 决策层（各自读法）旧/结/终 |',
              '|---|---|---|---|---|---|---|---|---|']
        for c in list(CAPC) + ['trio']:
            e = cp[c]
            nm = '三个小网络等权' if c == 'trio' else R.NAME[c]
            cells = [f"{f0(e[s]['pt'])} {iv(e[s]['lo'], e[s]['hi'])}" for s in SCALES]
            ch = [f"{f0(e[pq]['pt'])} {iv(e[pq]['fixed_lo'], e[pq]['fixed_hi'])} / {iv(e[pq]['two_lo'], e[pq]['two_hi'])}" for pq in ('F-O', 'F-S')]
            rbl = '' if c == 'trio' else ' / '.join(e[s]['ruleB_logloss'] for s in SCALES)
            rbd = '' if c == 'trio' else ' / '.join([e['O']['ruleB_dl_original'], e['S'].get('ruleB_dl_settled', '—'), e['F'].get('ruleB_dl_final', '—')])
            L.append(f"| {nm} | " + ' | '.join(cells) + ' | ' + ' | '.join(ch) + f" | {e['class']} | {rbl} | {rbd} |")
        L += ['', '| 对局 | 旧得分%（局数） | 结算后 | 最终 |', '|---|---|---|---|']
        for k, v in sorted(cp['direct'].items()):
            L.append(f"| {k} | " + ' | '.join('—' if v[s][0] is None else f"{100 * v[s][0]:.1f} ({v[s][1]})" for s in SCALES) + ' |')
    L += ['', '## 己方即时判负（对价值玩家；%；变化量按对局种子聚类 95%）', '',
          '| 配置 | 局数 旧/结/终 | 己方即时判负 旧 / 结算后 / 最终 | 最终 − 旧 | 最终 − 结算后 | DEFCON 最终 | 第 2 回合 DEFCON 旧 / 结 / 终 | 胜 旧 / 结 / 终 | 平均结束回合 旧/结/终 |',
          '|---|---|---|---|---|---|---|---|---|']
    for k, e in r['endings'].items():
        c, col = k.split('|')
        if col != 'V':
            continue
        a_ = e['F-O_self']; b_ = e['F-S_self']
        L.append(f"| {R.NAME[c]} | {e['O']['n']} / {e['S']['n']} / {e['F']['n']} | {e['O']['self']:.1f} / {e['S']['self']:.1f} / {e['F']['self']:.1f} | "
                 f"{a_['pt']:+.1f} [{a_['lo']:+.1f}, {a_['hi']:+.1f}] | {b_['pt']:+.1f} [{b_['lo']:+.1f}, {b_['hi']:+.1f}] | {e['F']['defcon']:.1f} | "
                 f"{e['O']['defcon_t2']:.1f} / {e['S']['defcon_t2']:.1f} / {e['F']['defcon_t2']:.1f} | {e['O']['win']:.1f} / {e['S']['win']:.1f} / {e['F']['win']:.1f} | "
                 f"{e['O']['turn']:.2f} / {e['S']['turn']:.2f} / {e['F']['turn']:.2f} |")
    L += ['', '对 SafeGreedy（己方即时判负 旧 / 结 / 终）：' + '；'.join(
        f"{R.NAME[k.split('|')[0]]} {e['O']['self']:.1f} / {e['S']['self']:.1f} / {e['F']['self']:.1f}" for k, e in r['endings'].items() if k.endswith('|SG'))]
    for k_, h in r['defcon_heterogeneity'].items():
        L.append(f"- 齐性（{k_}）：{len(h['configs'])} 个配置，合并 {h['pooled']:+.2f}，范围 {h['min']:+.1f} .. {h['max']:+.1f}，Q = {h['Q']:.1f}（自由度 {h['df']}，p = {h['p']:.3g}）")
    L += ['', '| 比较 | 两方差（点）[95%] | 折合 Elo 上界 | 最终区间半宽 | 扭曲标记 |', '|---|---|---|---|---|']
    for k, d in r['defcon_distortion'].items():
        if 'elo_bound' in d:
            L.append(f"| {k} | {d['points']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] | {d['elo_bound']:.0f} | {d['half']:.0f} | {'是' if d['flag'] else '否'} |")
        else:
            L.append(f"| {k}（最终刻度两方的水平差，描述） | {d['points']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] | | | |")
    bt = r['defcon_by_turn']
    L += ['', 'DEFCON 己方判负按回合（尺子价值对价值，每局两方都计）：' + '；'.join(f"{SNAME[s]} {bt[s]['n']} 人局 {bt[s]['by_turn']}" for s in SCALES)]
    L += ['', '## 最终刻度得分矩阵（观测% / BT 预测% / 局数）', '']
    for k, v in r['matrix_final'].items():
        x, y = k.split('|')
        L.append(f"- {R.NAME[x]} 对 {R.NAME[y]}：{100 * v[0]:.1f}（{100 * v[1]:.1f}，{v[2]}）")
    Path(path).write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
