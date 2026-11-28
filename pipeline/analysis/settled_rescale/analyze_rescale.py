"""Settled-reading rescale: the pre-registered statistics (the settled-reading rescale section 0.4).

Old scale = the original-reading games: analyze_cs.load (48,500 common-scale games) + the prospective capacity games
(games_cs_cap/plans/manifest.json, 9,700). New scale = settled_rescale/plans/manifest.json (settled reading, both
sides). Same reading rules (no error, not aborted, seed in range, both sides of a seed present), same BT fit
(analyze_cs.fit_bt).

Joint bootstrap (2,000 draws): per draw ONE set of training-seed multiplicities c(model) (inside every configuration)
and ONE set of game-seed weights w(seed), seeds 7000-7249, used for BOTH scales:
  * configuration level (9 players, scale games only): game weight w * c(A_i) * c(B_j), refit (analyze_cs);
  * model level: game weight w only, refit; configuration means = c-weighted means of the model Elos.
So every "change" (new - old) has its interval from the same draws.

    python analysis/settled_rescale/analyze_rescale.py --out <data>/settled_rescale/analysis [--scale-only]
        [--pred-settled <json>]        (decision-level predictions for the capacity models, appendix 0.10)

--scale-only: reads only the scale part of the new games (sections key / other / sg), never the capacity games,
fits the new model-level Elo of the 41 scale participants and writes <out>/elo_boot_new.npz (the elo_boot.py layout)
for the metric-validity re-run; used before the appendix is written.
"""
from __future__ import annotations

import argparse, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis')); sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity'))
import analyze_cs as A  # noqa: E402

D = A.D
NEWM = D / 'settled_rescale/plans/manifest.json'
CAPM = D / 'games_cs_cap/plans/manifest.json'
SELF = A.SELF
E = A.E
CFG = A.CFG                                   # ['SG', 'Sm', 'Nmt', 'Vf', 'V1o', 'S', 'N', 'Np', 'Vx']
CAPC = {'Cb': 5, 'Rr': 3, 'M64': 1, 'M32': 1}
CODE = {'Sm': 'cs_Smatch', 'Nmt': 'r2_Nmatch', 'Vf': 'cs_V1fonly', 'V1o': 'r2_V2only', 'S': 'r1_S', 'N': 'r1_N',
        'Np': 'r2_Nplus', 'Vx': 'r2_V2mixf', 'Cb': 'cap_best', 'Rr': 'cap_res1024x4', 'M64': 'cap_mlp64x2',
        'M32': 'cap_mlp32x2'}
NAME = dict(A.NAME, Cb='小网络 3 轮（MLP 128×2）', Rr='残差 1024×4', M64='MLP 64×2', M32='MLP 32×2')
NSEED = {c: 5 for c in CFG[1:]} | CAPC
MODELS = ['SG'] + [f'{c}{s}' for c in CFG[1:] for s in range(5)] + [f'{c}{s}' for c, k in CAPC.items() for s in range(k)]
MI = {n: k for k, n in enumerate(MODELS)}
SCALE_MODELS = MODELS[:41]
CI = {c: k for k, c in enumerate(CFG)}
# log-loss @ pool Nm predicted Delta vs pool Nm full (prospective test, reading-independent); original-reading
# decision-level prediction (per-step loss @ strong ensemble) of the same test
PRED_LL = {'Cb': 12, 'M64': 12, 'M32': 7, 'Rr': -19}
PRED_DL_OLD = {'Cb': -2, 'M64': -5, 'M32': -18, 'Rr': -15}


def read_manifest(entries, extra=False):
    games, problems, incomplete = [], [], Counter()
    cache = {}
    for e in entries:
        f = Path(e['file'])
        if not f.exists():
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
        for sd in range(e['lo'], e['hi'] + 1):
            v = by.get(sd, {})
            if len(v) != 2:
                incomplete[e['pair']] += 1
                continue
            for r in v.values():
                games.append(dict(A=e['A'], i=e['i'], B=e['B'], j=e['j'], seed=sd, side=r['side'], score=r['score'],
                                  reason=r['win_reason'], loser=r['loser'], draw=r['draw'], turn=r['final_turn'],
                                  eng=r.get('engine_commit'), pair=e['pair'], cpu=r.get('cpu_seconds'),
                                  sreads=r.get('settled_reads'), reads=r.get('reads'), section=e.get('section')))
    return games, problems, incomplete


class Arr:
    def __init__(self, games):
        self.g = games
        self.MA = np.array([0 if g['A'] == 'SG' else MI[f"{g['A']}{g['i']}"] for g in games], int)
        self.MB = np.array([0 if g['B'] == 'SG' else MI[f"{g['B']}{g['j'] or 0}"] for g in games], int)
        self.CA = np.array([CI.get(g['A'], -1) for g in games]); self.CB = np.array([CI.get(g['B'], -1) for g in games])
        self.SD = np.array([g['seed'] - 7000 for g in games]); self.SC = np.array([g['score'] for g in games], float)
        self.scale = (self.CA >= 0) & (self.CB >= 0)
        assert self.SD.min() >= 0 and self.SD.max() < 250


def mats(idxA, idxB, sc, w, k):
    N = np.bincount(idxA * k + idxB, weights=w, minlength=k * k).reshape(k, k)
    S = np.bincount(idxA * k + idxB, weights=w * sc, minlength=k * k).reshape(k, k)
    return N + N.T, S + (N.T - S.T)


def cfg_fit(a, w):
    m = a.scale
    N, S = mats(a.CA[m], a.CB[m], a.SC[m], w[m], len(CFG))
    return A.fit_bt(N, S) * E, N, S


def model_fit(a, w, mask=None):
    """Model-level BT over the participants present (others NaN)."""
    m = np.ones(len(a.SC), bool) if mask is None else mask
    present = np.unique(np.concatenate([a.MA[m], a.MB[m]]))
    loc = -np.ones(len(MODELS), int); loc[present] = np.arange(len(present))
    assert loc[0] == 0
    N, S = mats(loc[a.MA[m]], loc[a.MB[m]], a.SC[m], w[m], len(present))
    r = A.fit_bt(N, S) * E
    out = np.full(len(MODELS), np.nan); out[present] = r
    return out, N, S


def cfg_mean(elo, c, cm):
    ids = [MI[f'{c}{s}'] for s in range(NSEED[c])]
    w = cm[ids]
    return float(np.sum(elo[ids] * w) / w.sum())


def pct(x, q):
    return float(np.nanpercentile(x, q))


def verdict(lo, hi):
    return '显著为正' if lo > 0 else ('显著为负' if hi < 0 else '区间含 0')


def endings(games, who_cfgs):
    """per config: counters over value-player games and SG games, both participants of every game."""
    out = defaultdict(lambda: defaultdict(list))   # (cfg, col) -> list of per-game tuples (seed, model, flags)
    for g in games:
        for role in ('A', 'B'):
            c = g[role]
            if c == 'SG' or c not in who_cfgs:
                continue
            other = g['B'] if role == 'A' else g['A']
            myside = g['side'] if role == 'A' else ('USA' if g['side'] == 'USSR' else 'USSR')
            model = MI[f"{c}{g['i'] if role == 'A' else (g['j'] or 0)}"]
            lost = (not g['draw']) and g['loser'] == myside
            won = (not g['draw']) and g['loser'] is not None and g['loser'] != myside
            selfl = lost and g['reason'] in SELF
            dc = lost and g['reason'] == 'defcon'
            out[(c, 'SG' if other == 'SG' else 'V')]['rows'].append(
                (g['seed'] - 7000, model, won, g['draw'], selfl, dc, dc and g['turn'] == 2, lost and not selfl,
                 (not lost) and (not g['draw']) and g['reason'] in SELF, g['turn']))
    res = {}
    for k, v in out.items():
        res[k] = np.array(v['rows'], float)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--scale-only', action='store_true')
    ap.add_argument('--pred-settled', default=None)
    ap.add_argument('--manifest', default=str(NEWM), help='new-scale manifest (default: the rescale plan)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    # ---------------- load
    _, old_s, p0, i0, _ = A.load(False)
    assert not p0 and not i0
    capman = json.load(open(CAPM))['entries']
    old_c, p1, i1 = ([], [], Counter()) if a.scale_only else read_manifest(capman)
    newman = json.load(open(a.manifest))['entries']
    want = [e for e in newman if (not a.scale_only) or e['section'] in ('key', 'other', 'sg')]
    new, pn, inn = read_manifest(want)
    print(f'old scale {len(old_s)}, old cap {len(old_c)}, new {len(new)}; new problems {len(pn)}, incomplete {sum(inn.values())}')
    oldA = Arr(old_s + old_c); newA = Arr(new)
    # ---------------- point fits
    one_o, one_n = np.ones(len(oldA.SC)), np.ones(len(newA.SC))
    ecfg_o, No, So = cfg_fit(oldA, one_o); ecfg_n, Nn, Sn = cfg_fit(newA, one_n)
    sc_o = oldA.scale; sc_n = newA.scale
    emod_os = model_fit(oldA, one_o, sc_o)[0]; emod_ns, Nms, Sms = model_fit(newA, one_n, sc_n)
    emod_o = model_fit(oldA, one_o)[0] if not a.scale_only else None
    emod_n = model_fit(newA, one_n)[0] if not a.scale_only else None
    ref = json.load(open(D / 'analysis_cs/cs.json'))
    chk = max(abs(ecfg_o[CI[c]] - ref['elo'][c]) for c in CFG)
    chkm = max(abs(emod_os[MI[n]] - (0 if n == 'SG' else ref['model_level']['elo'][n])) for n in SCALE_MODELS)
    print(f'old config-level vs cs.json max diff {chk:.2e}; model-level {chkm:.2e}')
    if not a.scale_only:
        cap = json.load(open(D / 'analysis_cs_cap/cs_cap.json'))
        chkc = max(abs(emod_o[MI[n]] - cap['elo'][n]) for n in MODELS)
        print(f'old model-level with capacity games vs cs_cap.json max diff {chkc:.2e}')
    # ---------------- joint bootstrap
    B = a.boot
    RC_o, RC_n, RM_os, RM_ns, RM_o, RM_n, CM = [], [], [], [], [], [], []
    for b in range(B):
        cm = np.ones(len(MODELS))
        for c, k in NSEED.items():
            ids = [MI[f'{c}{s}'] for s in range(k)]
            cm[ids] = np.bincount(rng.integers(0, k, k), minlength=k)
        ws = np.bincount(rng.integers(0, 250, 250), minlength=250).astype(float)
        wo = ws[oldA.SD] * cm[oldA.MA] * cm[oldA.MB]; wn = ws[newA.SD] * cm[newA.MA] * cm[newA.MB]
        RC_o.append(cfg_fit(oldA, wo)[0]); RC_n.append(cfg_fit(newA, wn)[0])
        RM_os.append(model_fit(oldA, ws[oldA.SD], sc_o)[0]); RM_ns.append(model_fit(newA, ws[newA.SD], sc_n)[0])
        if not a.scale_only:
            RM_o.append(model_fit(oldA, ws[oldA.SD])[0]); RM_n.append(model_fit(newA, ws[newA.SD])[0])
        CM.append(cm)
    RC_o, RC_n, RM_os, RM_ns, CM = map(np.array, (RC_o, RC_n, RM_os, RM_ns, CM))
    if not a.scale_only:
        RM_o, RM_n = np.array(RM_o), np.array(RM_n)
    # elo_boot for the metric-validity re-run (scale participants, game-seed draws only)
    names = ['safe_greedy_static'] + [f'{CODE[c]}_s{s}' for c in CFG[1:] for s in range(5)]
    np.savez(out / 'elo_boot_new.npz', names=np.array(names), elo=emod_ns[:41], draws=RM_ns[:, :41],
             n_games=int(sc_n.sum()))
    res = {'n_old_scale': len(old_s), 'n_old_cap': len(old_c), 'n_new': len(new), 'new_problems': pn,
           'new_incomplete': dict(inn), 'boot': B, 'scale_only': a.scale_only,
           'engines_new': dict(Counter(g['eng'] for g in new)),
           'check_old_vs_cs_json': {'config': chk, 'model': chkm}}
    # CPU / moved reads
    cpu = [g['cpu'] for g in new if g['cpu'] is not None]
    res['cpu_per_game'] = {sec: float(np.mean([g['cpu'] for g in new if g['section'] == sec and g['cpu'] is not None] or [np.nan]))
                           for sec in sorted({g['section'] for g in new})}
    res['moved_read_share'] = float(sum(g['sreads'] or 0 for g in new) / max(1, sum(g['reads'] or 0 for g in new)))
    res['cpu_total_hours'] = float(np.sum(cpu) / 3600)
    # ---------------- Q1: configuration level
    cfgtab = {}
    for c in CFG:
        k = CI[c]
        d = RC_n[:, k] - RC_o[:, k]
        cfgtab[c] = dict(old=float(ecfg_o[k]), old_lo=pct(RC_o[:, k], 2.5), old_hi=pct(RC_o[:, k], 97.5),
                         new=float(ecfg_n[k]), new_lo=pct(RC_n[:, k], 2.5), new_hi=pct(RC_n[:, k], 97.5),
                         change=float(ecfg_n[k] - ecfg_o[k]), change_lo=pct(d, 2.5), change_hi=pct(d, 97.5))
    res['config_elo'] = cfgtab
    diffs = {}
    for key, x, y, lab in A.PRIMARY + A.SECONDARY:
        ix, iy = CI[x], CI[y]
        do = RC_o[:, ix] - RC_o[:, iy]; dn = RC_n[:, ix] - RC_n[:, iy]; dd = dn - do
        po = float(ecfg_o[ix] - ecfg_o[iy]); pn_ = float(ecfg_n[ix] - ecfg_n[iy])
        # model level (c-weighted means of model Elos)
        mo = np.array([cfg_mean(RM_os[b], x, CM[b]) - cfg_mean(RM_os[b], y, CM[b]) for b in range(B)])
        mn = np.array([cfg_mean(RM_ns[b], x, CM[b]) - cfg_mean(RM_ns[b], y, CM[b]) for b in range(B)])
        one = np.ones(len(MODELS))
        mpo = cfg_mean(emod_os, x, one) - cfg_mean(emod_os, y, one); mpn = cfg_mean(emod_ns, x, one) - cfg_mean(emod_ns, y, one)
        diffs[key] = dict(label=lab, x=x, y=y, old=po, old_lo=pct(do, 2.5), old_hi=pct(do, 97.5),
                          old_verdict=verdict(pct(do, 2.5), pct(do, 97.5)),
                          new=pn_, new_lo=pct(dn, 2.5), new_hi=pct(dn, 97.5),
                          new_verdict=verdict(pct(dn, 2.5), pct(dn, 97.5)), new_half=(pct(dn, 97.5) - pct(dn, 2.5)) / 2,
                          change=pn_ - po, change_lo=pct(dd, 2.5), change_hi=pct(dd, 97.5),
                          model_old=mpo, model_new=mpn, model_new_lo=pct(mn, 2.5), model_new_hi=pct(mn, 97.5),
                          model_change=mpn - mpo, model_change_lo=pct(mn - mo, 2.5), model_change_hi=pct(mn - mo, 97.5))
    res['diffs'] = diffs
    # course answer by the table of the common-scale write-up 0.8
    def answer(v1, v2):
        if v1 == '显著为正' and v2 == '显著为正':
            return '是：两步都单调'
        if v1 == '显著为正' and v2 == '显著为负':
            return '否：不是单调的（去掉自杀有帮助，换成自我对弈反而变弱）'
        if v1 == '显著为正':
            return '部分：第一步成立，第二步分辨不出'
        return '第一步在等数据量下不成立或分辨不出'
    res['course_answer'] = {'equal_data': {'old': answer(diffs['D1']['old_verdict'], diffs['D2']['old_verdict']),
                                           'new': answer(diffs['D1']['new_verdict'], diffs['D2']['new_verdict'])},
                            'practice': {'old': answer(diffs['D3']['old_verdict'], diffs['D4']['old_verdict']),
                                         'new': answer(diffs['D3']['new_verdict'], diffs['D4']['new_verdict'])}}
    # rank agreement (8 configurations)
    v8 = [CI[c] for c in CFG[1:]]
    sp = float(stats.spearmanr(ecfg_o[v8], ecfg_n[v8]).correlation)
    kt = float(stats.kendalltau(ecfg_o[v8], ecfg_n[v8]).correlation)
    spb = [stats.spearmanr(ecfg_o[v8], RC_n[b, v8]).correlation for b in range(B)]
    flips = []
    for p_ in range(len(v8)):
        for q_ in range(p_ + 1, len(v8)):
            x, y = CFG[v8[p_]], CFG[v8[q_]]
            do_ = ecfg_o[CI[x]] - ecfg_o[CI[y]]; dn_ = ecfg_n[CI[x]] - ecfg_n[CI[y]]
            dist = RC_n[:, CI[x]] - RC_n[:, CI[y]]
            if np.sign(do_) != np.sign(dn_):
                flips.append(dict(x=x, y=y, old=float(do_), new=float(dn_), new_lo=pct(dist, 2.5), new_hi=pct(dist, 97.5),
                                  significant=bool((pct(dist, 2.5) > 0 and do_ < 0) or (pct(dist, 97.5) < 0 and do_ > 0))))
    res['rank'] = {'spearman_cfg': sp, 'kendall_cfg': kt,
                   'spearman_cfg_newdraws_vs_oldpoint': [pct(spb, 2.5), pct(spb, 50), pct(spb, 97.5)], 'flips': flips,
                   'order_old': [CFG[i] for i in np.argsort(-ecfg_o) if CFG[i] != 'SG'],
                   'order_new': [CFG[i] for i in np.argsort(-ecfg_n) if CFG[i] != 'SG']}
    # model level (40 nets)
    m40 = np.arange(1, 41)
    cfg40 = np.repeat(np.arange(8), 5)
    def within(v):
        return np.concatenate([v[m40][cfg40 == c] - v[m40][cfg40 == c].mean() for c in range(8)])
    res['rank']['spearman_40'] = float(stats.spearmanr(emod_os[m40], emod_ns[m40]).correlation)
    res['rank']['spearman_40_within'] = float(stats.spearmanr(within(emod_os), within(emod_ns)).correlation)
    wb = [stats.spearmanr(within(RM_os[b]), within(RM_ns[b])).correlation for b in range(B)]
    res['rank']['spearman_40_within_boot'] = [pct(wb, 2.5), pct(wb, 50), pct(wb, 97.5)]
    seed_tab = {}
    for c in CFG[1:]:
        ids = [MI[f'{c}{s}'] for s in range(5)]
        seed_tab[c] = dict(old=[float(x) for x in emod_os[ids]], new=[float(x) for x in emod_ns[ids]],
                           old_sd=float(np.std(emod_os[ids], ddof=1)), new_sd=float(np.std(emod_ns[ids], ddof=1)),
                           new_noise_sd=float(np.mean(RM_ns[:, ids].std(0, ddof=1))),
                           old_noise_sd=float(np.mean(RM_os[:, ids].std(0, ddof=1))))
    res['seeds'] = seed_tab
    # goodness of fit (new, configuration level and model level)
    G, npairs = A.deviance(Nn, Sn, ecfg_n / E)
    Pobs = Sn / np.where(Nn > 0, Nn, np.nan)
    Pf = 1 / (1 + np.exp(-(ecfg_n[:, None] - ecfg_n[None, :]) / E))
    # bootstrap variance of observed pair scores under the joint draws (recomputed)
    rng2 = np.random.default_rng(7)
    PBs = []
    for b in range(min(B, 1000)):
        cm = np.ones(len(MODELS))
        for c, k in NSEED.items():
            ids = [MI[f'{c}{s}'] for s in range(k)]
            cm[ids] = np.bincount(rng2.integers(0, k, k), minlength=k)
        ws = np.bincount(rng2.integers(0, 250, 250), minlength=250).astype(float)
        w = ws[newA.SD] * cm[newA.MA] * cm[newA.MB]
        m = newA.scale
        N_, S_ = mats(newA.CA[m], newA.CB[m], newA.SC[m], w[m], len(CFG))
        with np.errstate(invalid='ignore', divide='ignore'):
            PBs.append(S_ / N_)
    PSE = np.nanstd(np.array(PBs), axis=0, ddof=1)
    iu = [(i, j) for i in range(len(CFG)) for j in range(i + 1, len(CFG)) if Nn[i, j] > 0]
    X2r = float(sum((Pobs[i, j] - Pf[i, j]) ** 2 / PSE[i, j] ** 2 for i, j in iu))
    Gm, npm = A.deviance(Nms, Sms, emod_ns[~np.isnan(emod_ns)] / E)
    df = npairs - (len(CFG) - 1)
    res['gof_new'] = dict(G2=G, df=df, p=float(1 - stats.chi2.cdf(G, df)), X2_boot=X2r,
                          p_X2_boot=float(1 - stats.chi2.cdf(X2r, df)), model_G2=Gm,
                          model_df=npm - 40, model_p=float(1 - stats.chi2.cdf(Gm, npm - 40)))
    res['matrix_new'] = {f'{CFG[i]}|{CFG[j]}': [float(Pobs[i, j]), float(Pf[i, j]), int(Nn[i, j])] for i, j in iu}
    Pobs_o = So / np.where(No > 0, No, np.nan)
    res['matrix_old'] = {f'{CFG[i]}|{CFG[j]}': [float(Pobs_o[i, j]), int(No[i, j])] for i, j in iu if No[i, j] > 0}
    # ---------------- endings and DEFCON self-losses
    ce = list(CFG[1:]) + ([] if a.scale_only else list(CAPC))
    eo = endings(old_s, set(CFG[1:])); eo.update({k: v for k, v in endings(old_c, set(CAPC)).items()})
    en_s = endings([g for g in new if g['section'] in ('key', 'other', 'sg')], set(CFG[1:]))
    en_c = {} if a.scale_only else endings([g for g in new if g['section'] in ('cap', 'cap_sg')], set(CAPC))
    en = dict(en_s); en.update(en_c)
    W = np.stack([np.bincount(rng.integers(0, 250, 250), minlength=250).astype(float) for _ in range(B)])
    endtab, chg = {}, {}
    cols = ['win', 'draw', 'self', 'defcon', 'defcon_t2', 'other_loss', 'opp_self']
    for c in ce:
        for col in ('V', 'SG'):
            ro, rn = eo.get((c, col)), en.get((c, col))
            if ro is None or rn is None:
                continue
            ent = {'n_old': len(ro), 'n_new': len(rn)}
            for q, nm in enumerate(cols):
                ent[f'{nm}_old'] = float(100 * ro[:, 2 + q].mean()); ent[f'{nm}_new'] = float(100 * rn[:, 2 + q].mean())
            ent['turn_old'] = float(ro[:, 9].mean()); ent['turn_new'] = float(rn[:, 9].mean())
            # seed-cluster bootstrap of the change of the self-loss and DEFCON rates (shared seed weights)
            so_, sn_ = ro[:, 0].astype(int), rn[:, 0].astype(int)
            for nm, q in (('self', 4), ('defcon', 5), ('defcon_t2', 6)):
                bo = (W[:, so_] @ ro[:, q]) / W[:, so_].sum(1); bn = (W[:, sn_] @ rn[:, q]) / W[:, sn_].sum(1)
                d = 100 * (bn - bo)
                ent[f'{nm}_change'] = ent[f'{nm}_new'] - ent[f'{nm}_old']
                ent[f'{nm}_change_lo'] = pct(d, 2.5); ent[f'{nm}_change_hi'] = pct(d, 97.5)
                ent[f'{nm}_change_sd'] = float(d.std(ddof=1))
                if col == 'V':
                    chg.setdefault(nm, {})[c] = d
            endtab[f'{c}|{col}'] = ent
    res['endings'] = endtab
    het = {}
    for nm, dd in chg.items():
        cs_ = [c for c in ce if c in dd]
        dv = np.array([endtab[f'{c}|V'][f'{nm}_change'] for c in cs_]); sdv = np.array([dd[c].std(ddof=1) for c in cs_])
        wv = 1 / sdv ** 2; mu = float((wv * dv).sum() / wv.sum()); Q = float((wv * (dv - mu) ** 2).sum())
        het[nm] = dict(configs=cs_, pooled=mu, Q=Q, df=len(cs_) - 1, p=float(1 - stats.chi2.cdf(Q, len(cs_) - 1)),
                       min=float(dv.min()), max=float(dv.max()))
    res['defcon_heterogeneity'] = het
    # distortion bound for each primary comparison (and capacity - pool Nm full): differential change of the
    # self-loss rate (points) x 6.95 Elo / point
    dist = {}
    comps = [(k, v['x'], v['y'], v['new_half']) for k, v in diffs.items()]
    for key, x, y, half in comps:
        if x in chg['self'] and y in chg['self']:
            d = chg['self'][x] - chg['self'][y]
            pt = endtab[f'{x}|V']['self_change'] - endtab[f'{y}|V']['self_change']
            dist[key] = dict(points=pt, lo=pct(d, 2.5), hi=pct(d, 97.5), elo_bound=abs(pt) * 6.95, half=half,
                             flag=bool(abs(pt) * 6.95 >= half / 2 and (pct(d, 2.5) > 0 or pct(d, 97.5) < 0)))
    # DEFCON self-losses by turn, all new vs all old value-player games of the scale configurations
    def by_turn(games, cfgset):
        cnt = Counter(); n = 0
        for g in games:
            for role in ('A', 'B'):
                c = g[role]
                if c not in cfgset or g['A'] == 'SG' or g['B'] == 'SG':
                    continue
                n += 1
                myside = g['side'] if role == 'A' else ('USA' if g['side'] == 'USSR' else 'USSR')
                if (not g['draw']) and g['loser'] == myside and g['reason'] == 'defcon':
                    cnt[g['turn']] += 1
        return {'n': n, 'by_turn': {int(k): v for k, v in sorted(cnt.items())}}
    res['defcon_by_turn'] = {'old': by_turn(old_s, set(CFG[1:])),
                             'new': by_turn([g for g in new if g['section'] in ('key', 'other')], set(CFG[1:]))}
    # ---------------- Q2: capacity models
    if not a.scale_only:
        capres = {}
        PS = json.load(open(a.pred_settled)) if a.pred_settled else None
        trio_o, trio_n = [], []
        for c in CAPC:
            do = np.array([cfg_mean(RM_o[b], c, CM[b]) - cfg_mean(RM_o[b], 'N', CM[b]) for b in range(B)])
            dn = np.array([cfg_mean(RM_n[b], c, CM[b]) - cfg_mean(RM_n[b], 'N', CM[b]) for b in range(B)])
            one = np.ones(len(MODELS))
            po = cfg_mean(emod_o, c, one) - cfg_mean(emod_o, 'N', one); pn_ = cfg_mean(emod_n, c, one) - cfg_mean(emod_n, 'N', one)
            lo, hi = pct(dn, 2.5), pct(dn, 97.5); md = 1 if lo > 0 else (-1 if hi < 0 else 0)
            mdo = 1 if pct(do, 2.5) > 0 else (-1 if pct(do, 97.5) < 0 else 0)
            def rb(pred, mdir):
                return '未判定' if mdir == 0 else ('对' if np.sign(pred) == mdir else '错')
            e = dict(old=po, old_lo=pct(do, 2.5), old_hi=pct(do, 97.5), new=pn_, new_lo=lo, new_hi=hi,
                     change=pn_ - po, change_lo=pct(dn - do, 2.5), change_hi=pct(dn - do, 97.5),
                     elo_new=cfg_mean(emod_n, c, one), elo_old=cfg_mean(emod_o, c, one),
                     ruleB_logloss_old=rb(PRED_LL[c], mdo), ruleB_logloss_new=rb(PRED_LL[c], md),
                     ruleB_declevel_original_old=rb(PRED_DL_OLD[c], mdo), ruleB_declevel_original_new=rb(PRED_DL_OLD[c], md))
            if PS is not None and c in PS.get('delta_sign', {}):
                e['pred_declevel_settled_sign'] = PS['delta_sign'][c]
                e['ruleB_declevel_settled_new'] = rb(PS['delta_sign'][c], md)
                if 'delta' in PS and c in PS['delta']:
                    e['pred_declevel_settled_delta'] = PS['delta'][c]
            if c == 'Cb':
                if lo > 0:
                    e['worry'] = '小网络优势在修好的玩家上仍成立'
                elif hi < 0:
                    e['worry'] = '反转'
                elif pct(dn - do, 97.5) < 0:
                    e['worry'] = '优势显著缩小，修好后分辨不出'
                else:
                    e['worry'] = '未定'
            capres[c] = e
            if c != 'Rr':
                trio_o.append(do); trio_n.append(dn)
        to, tn = np.mean(trio_o, 0), np.mean(trio_n, 0)
        capres['trio'] = dict(old=float(np.mean([capres[c]['old'] for c in ('Cb', 'M64', 'M32')])),
                              new=float(np.mean([capres[c]['new'] for c in ('Cb', 'M64', 'M32')])),
                              old_lo=pct(to, 2.5), old_hi=pct(to, 97.5), new_lo=pct(tn, 2.5), new_hi=pct(tn, 97.5),
                              change_lo=pct(tn - to, 2.5), change_hi=pct(tn - to, 97.5))
        capres['trio']['change'] = capres['trio']['new'] - capres['trio']['old']
        capres['N_elo'] = {'old': cfg_mean(emod_o, 'N', np.ones(len(MODELS))), 'new': cfg_mean(emod_n, 'N', np.ones(len(MODELS)))}
        capres['models'] = {n: {'old': float(emod_o[MI[n]]), 'new': float(emod_n[MI[n]]),
                                'new_lo': pct(RM_n[:, MI[n]], 2.5), 'new_hi': pct(RM_n[:, MI[n]], 97.5)}
                            for n in MODELS[41:]}
        # direct scores of capacity models, new vs old
        dsc = defaultdict(lambda: [[], []])
        for k_, gs in ((0, old_c), (1, [g for g in new if g['section'] in ('cap', 'cap_sg')])):
            for g in gs:
                dsc[(g['A'], g['B'])][k_].append(g['score'])
        capres['direct'] = {f'{x}|{y}': dict(old=float(np.mean(v[0])), n_old=len(v[0]), new=float(np.mean(v[1])),
                                             n_new=len(v[1])) for (x, y), v in dsc.items()}
        res['capacity'] = capres
        for c in CAPC:
            if c in chg['self'] and 'N' in chg['self']:
                d = chg['self'][c] - chg['self']['N']
                pt = endtab[f'{c}|V']['self_change'] - endtab['N|V']['self_change']
                half = (capres[c]['new_hi'] - capres[c]['new_lo']) / 2
                dist[f'{c}-N'] = dict(points=pt, lo=pct(d, 2.5), hi=pct(d, 97.5), elo_bound=abs(pt) * 6.95, half=half,
                                      flag=bool(abs(pt) * 6.95 >= half / 2 and (pct(d, 2.5) > 0 or pct(d, 97.5) < 0)))
        res['model_elo_all'] = {n: {'old': float(emod_o[MI[n]]), 'new': float(emod_n[MI[n]])} for n in MODELS}
    res['defcon_distortion'] = dist
    res['model_elo_scale'] = {n: {'old': float(emod_os[MI[n]]), 'new': float(emod_ns[MI[n]]),
                                  'new_lo': pct(RM_ns[:, MI[n]], 2.5), 'new_hi': pct(RM_ns[:, MI[n]], 97.5)}
                              for n in SCALE_MODELS}
    tag = 'rescale_scale_only' if a.scale_only else 'rescale'
    json.dump(res, open(out / f'{tag}.json', 'w'), indent=1, default=float)
    write_md(res, out / f'{tag}.md')
    print(open(out / f'{tag}.md').read()[:6000])


def write_md(r, path):
    f0 = lambda x: f'{x:+.0f}'   # noqa: E731
    L = [f"# 结算后读数重做强弱刻度（analyze_rescale.py 自动生成）", '',
         f"旧刻度：尺子 {r['n_old_scale']:,} 局 + 容量 {r['n_old_cap']:,} 局；新刻度 {r['n_new']:,} 局；新局报错 / 中止 "
         f"{len(r['new_problems'])}；缺一边的种子 {sum(r['new_incomplete'].values())}；引擎 {r['engines_new']}；bootstrap {r['boot']} 次。"
         f"旧拟合与 cs.json 的最大差：配置级 {r['check_old_vs_cs_json']['config']:.1e}，模型级 {r['check_old_vs_cs_json']['model']:.1e}。", '',
         f"每局 CPU 秒（按部分）：{ {k: round(v, 1) for k, v in r['cpu_per_game'].items()} }；读数点被挪动的样本 {100 * r['moved_read_share']:.1f}%；"
         f"总 CPU {r['cpu_total_hours']:.0f} 核时。", '',
         '## 配置级 Elo（SafeGreedy = 0，两层 95%）', '',
         '| 配置 | 旧 | 旧 95% | 新 | 新 95% | 新 − 旧 | 95% |', '|---|---|---|---|---|---|---|']
    for c in r['rank']['order_new']:
        e = r['config_elo'][c]
        L.append(f"| {NAME[c]} | {e['old']:.0f} | {e['old_lo']:.0f} .. {e['old_hi']:.0f} | {e['new']:.0f} | {e['new_lo']:.0f} .. "
                 f"{e['new_hi']:.0f} | {f0(e['change'])} | {f0(e['change_lo'])} .. {f0(e['change_hi'])} |")
    L += ['', '## 主要与次要差（配置级 Elo；两层 95%；变化量 = 新 − 旧，联合 bootstrap）', '',
          '| 记号 | 比较 | 旧 | 旧 95% | 旧判读 | 新 | 新 95% | 新判读 | 变化量 | 95% | 模型级 新 [95%] | 模型级变化量 [95%] |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k, d in r['diffs'].items():
        L.append(f"| {k} | {d['label']} | {f0(d['old'])} | {f0(d['old_lo'])} .. {f0(d['old_hi'])} | {d['old_verdict']} | {f0(d['new'])} | "
                 f"{f0(d['new_lo'])} .. {f0(d['new_hi'])} | {d['new_verdict']} | {f0(d['change'])} | {f0(d['change_lo'])} .. {f0(d['change_hi'])} | "
                 f"{f0(d['model_new'])} [{f0(d['model_new_lo'])}, {f0(d['model_new_hi'])}] | {f0(d['model_change'])} [{f0(d['model_change_lo'])}, {f0(d['model_change_hi'])}] |")
    ca = r['course_answer']
    L += ['', f"课程问题（等数据量）：旧 {ca['equal_data']['old']}；新 {ca['equal_data']['new']}。实际做法族：旧 {ca['practice']['old']}；新 {ca['practice']['new']}。", '',
          '## 排序', '', f"8 个配置 Elo 新对旧：Spearman {r['rank']['spearman_cfg']:.2f}，Kendall {r['rank']['kendall_cfg']:.2f}；"
          f"新刻度抽样对旧点估计的 Spearman 2.5/50/97.5%：{[round(x, 2) for x in r['rank']['spearman_cfg_newdraws_vs_oldpoint']]}。",
          f"旧顺序：{' > '.join(NAME[c] for c in r['rank']['order_old'])}", f"新顺序：{' > '.join(NAME[c] for c in r['rank']['order_new'])}",
          f"排名翻转的配置对：" + ('；'.join(f"{NAME[x['x']]} 对 {NAME[x['y']]}：旧 {f0(x['old'])}，新 {f0(x['new'])}（{f0(x['new_lo'])} .. {f0(x['new_hi'])}）"
                                     f"{'，显著反转' if x['significant'] else ''}" for x in r['rank']['flips']) or '无'),
          f"40 个模型 Elo 新对旧 Spearman {r['rank']['spearman_40']:.2f}；配置之内（中心化）{r['rank']['spearman_40_within']:.2f}"
          f"（对局种子抽样 {[round(x, 2) for x in r['rank']['spearman_40_within_boot']]}）。", '',
          '| 配置 | 旧 s0–s4 | 新 s0–s4 | 旧种子 sd | 新种子 sd | 新单模型对局噪声 sd |', '|---|---|---|---|---|---|']
    for c, s in r['seeds'].items():
        L.append(f"| {NAME[c]} | {' / '.join(f'{x:.0f}' for x in s['old'])} | {' / '.join(f'{x:.0f}' for x in s['new'])} | "
                 f"{s['old_sd']:.0f} | {s['new_sd']:.0f} | {s['new_noise_sd']:.0f} |")
    g = r['gof_new']
    L += ['', f"新刻度拟合优度：配置级 G² = {g['G2']:.1f}（自由度 {g['df']}，p = {g['p']:.3g}）；两层 bootstrap 方差的 Pearson X² = "
          f"{g['X2_boot']:.1f}（p = {g['p_X2_boot']:.3g}）；模型级（尺子 41 个参与者）G² = {g['model_G2']:.1f}（自由度 {g['model_df']}，p = {g['model_p']:.3g}）。"]
    if 'capacity' in r:
        cp = r['capacity']
        L += ['', '## 容量模型（模型级 BT；相对池 Nm 全量；两层 95%）', '',
              f"池 Nm 全量 Elo：旧 {cp['N_elo']['old']:.0f}，新 {cp['N_elo']['new']:.0f}。", '',
              '| 模型 | 旧 Δ [95%] | 新 Δ [95%] | 变化量 [95%] | 规则 B：log-loss 旧 / 新 | 原读数决策层 旧 / 新 | 结算后决策层（新） |',
              '|---|---|---|---|---|---|---|']
        for c in list(CAPC) + ['trio']:
            e = cp[c]
            if c == 'trio':
                L.append(f"| 三个小网络等权 | {f0(e['old'])} [{f0(e['old_lo'])}, {f0(e['old_hi'])}] | {f0(e['new'])} [{f0(e['new_lo'])}, {f0(e['new_hi'])}] | "
                         f"{f0(e['change'])} [{f0(e['change_lo'])}, {f0(e['change_hi'])}] | | | |")
                continue
            L.append(f"| {NAME[c]} | {f0(e['old'])} [{f0(e['old_lo'])}, {f0(e['old_hi'])}] | {f0(e['new'])} [{f0(e['new_lo'])}, {f0(e['new_hi'])}] | "
                     f"{f0(e['change'])} [{f0(e['change_lo'])}, {f0(e['change_hi'])}] | {e['ruleB_logloss_old']} / {e['ruleB_logloss_new']} | "
                     f"{e['ruleB_declevel_original_old']} / {e['ruleB_declevel_original_new']} | {e.get('ruleB_declevel_settled_new', '—')} |")
        if 'worry' in cp['Cb']:
            L += ['', f"「担心」判读（小网络 3 轮）：{cp['Cb']['worry']}。"]
        L += ['', '| 新模型 对 | 旧得分% (局数) | 新得分% (局数) |', '|---|---|---|']
        for k, v in sorted(cp['direct'].items()):
            x, y = k.split('|')
            L.append(f"| {NAME[x]} 对 {NAME.get(y, y)} | {100 * v['old']:.1f} ({v['n_old']}) | {100 * v['new']:.1f} ({v['n_new']}) |")
    L += ['', '## 终局方式与己方即时判负（对价值玩家；%；变化量按对局种子聚类 95%）', '',
          '| 配置 | 局数 旧 / 新 | 胜 旧 / 新 | 己方即时判负 旧 / 新 | 变化 [95%] | DEFCON 旧 / 新 | 第 2 回合 DEFCON 旧 / 新 | 变化 [95%] | 其他负 旧 / 新 | 平均结束回合 旧 / 新 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for k, e in r['endings'].items():
        c, col = k.split('|')
        if col != 'V':
            continue
        L.append(f"| {NAME[c]} | {e['n_old']} / {e['n_new']} | {e['win_old']:.1f} / {e['win_new']:.1f} | {e['self_old']:.1f} / {e['self_new']:.1f} | "
                 f"{e['self_change']:+.1f} [{e['self_change_lo']:+.1f}, {e['self_change_hi']:+.1f}] | {e['defcon_old']:.1f} / {e['defcon_new']:.1f} | "
                 f"{e['defcon_t2_old']:.1f} / {e['defcon_t2_new']:.1f} | {e['defcon_t2_change']:+.1f} [{e['defcon_t2_change_lo']:+.1f}, {e['defcon_t2_change_hi']:+.1f}] | "
                 f"{e['other_loss_old']:.1f} / {e['other_loss_new']:.1f} | {e['turn_old']:.2f} / {e['turn_new']:.2f} |")
    L += ['', '对 SafeGreedy：']
    for k, e in r['endings'].items():
        c, col = k.split('|')
        if col == 'SG':
            L.append(f"- {NAME[c]}：胜 {e['win_old']:.1f} / {e['win_new']:.1f}，己方即时判负 {e['self_old']:.1f} / {e['self_new']:.1f}（{e['n_old']} / {e['n_new']} 局）")
    for nm, h in r['defcon_heterogeneity'].items():
        L.append(f"- 变化量的齐性（{nm}）：{len(h['configs'])} 个配置，合并 {h['pooled']:+.2f} 点，范围 {h['min']:+.1f} .. {h['max']:+.1f}，Cochran Q = {h['Q']:.1f}（自由度 {h['df']}，p = {h['p']:.3g}）")
    L += ['', '| 比较 | 两方己方即时判负变化之差（点）[95%] | 折合 Elo 上界 | 新区间半宽 | 可能扭曲 |', '|---|---|---|---|---|']
    for k, d in r['defcon_distortion'].items():
        L.append(f"| {k} | {d['points']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] | {d['elo_bound']:.0f} | {d['half']:.0f} | {'是' if d['flag'] else '否'} |")
    bt = r['defcon_by_turn']
    L += ['', f"DEFCON 己方判负按回合（尺子价值对价值，每局两方都计）：旧 {bt['old']['n']} 人局 {bt['old']['by_turn']}；新 {bt['new']['n']} 人局 {bt['new']['by_turn']}"]
    L += ['', '## 新刻度得分矩阵（行对列的观测得分% / BT 预测% / 局数）', '']
    for k, v in r['matrix_new'].items():
        x, y = k.split('|')
        o = r['matrix_old'].get(k)
        L.append(f"- {NAME[x]} 对 {NAME[y]}：新 {100 * v[0]:.1f}（预测 {100 * v[1]:.1f}，{v[2]} 局）" + (f"；旧 {100 * o[0]:.1f}（{o[1]} 局）" if o else ''))
    Path(path).write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
