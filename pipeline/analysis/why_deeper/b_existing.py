"""Question B, existing-data parts (the follow-up pre-registration 0.5: B2 refs a-e, B3 agreement, B4 smoothness,
B5 endings). Reads the final-player replay (final_scale/replay/chunk_*.pkl) with the conventions of
analysis/metric_validity/decision_metrics.py (option value = mean of its rows on a sample set, exact outcomes
substituted, fallback sample 0; choice = argmax over the pool of samples 0-3, ties uniform; reference value = weighted
mean of the reference models' samples 8-23 values; only pools >= 2).

References (weights over the 55 replay models; the evaluated model's own configuration is always removed except R1,
which removes only the model itself, as decision_metrics R1):
  a  R1: r1_N + r2_Nplus + r2_V2mixf (15) minus the model itself
  b  r2_Nplus + r2_V2mixf (10) minus own config
  c  small nets cap_best (5) + cap_mlp64x2 + cap_mlp32x2 minus own config
  d  cap_res1024x4 (3); undefined for the residual nets
  e  equal-weight mean of the b / c / d ensemble means (each minus own config; empty ones dropped)

    python b_existing.py --out <data>/why_deeper/b_existing [--procs 8] [--boot 1000]
"""
from __future__ import annotations

import os

import argparse, glob, json, pickle
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
REPLAY = D / 'final_scale' / 'replay'
S03, S47, SREF, SALL = tuple(range(4)), tuple(range(4, 8)), tuple(range(8, 24)), tuple(range(24))
REFS = ['a', 'b', 'c', 'd', 'e']
STRONG = ['r1_N', 'r2_Nplus', 'r2_V2mixf']
BREF = ['r2_Nplus', 'r2_V2mixf']
SMALL = ['cap_best', 'cap_mlp64x2', 'cap_mlp32x2']
RES = ['cap_res1024x4']
SCALE = ['cs_Smatch', 'r2_Nmatch', 'cs_V1fonly', 'r2_V2only', 'r1_S', 'r1_N', 'r2_Nplus', 'r2_V2mixf']
TB = [(1, 3), (4, 7), (8, 10)]


def cfg_of(m):
    return m.rsplit('_s', 1)[0]


def ref_weights(models):
    cfg = [cfg_of(m) for m in models]; M = len(models)

    def ens(cfgs, m):
        idx = [i for i in range(M) if cfg[i] in cfgs and cfg[i] != cfg[m]]
        if not idx:
            return None
        w = np.zeros(M); w[idx] = 1.0 / len(idx); return w
    W = {k: [] for k in REFS}
    for m in range(M):
        idx = [i for i in range(M) if cfg[i] in STRONG and i != m]
        w = np.zeros(M); w[idx] = 1.0 / len(idx); W['a'].append(w)
        W['b'].append(ens(BREF, m)); W['c'].append(ens(SMALL, m)); W['d'].append(ens(RES, m))
        parts = [x for x in (W['b'][m], W['c'][m], W['d'][m]) if x is not None]
        W['e'].append(sum(parts) / len(parts))
    return W


def weights(d, samples):
    n = len(d['keys']); own = d['owner'].astype(int); smp = d['samp'].astype(int)
    Wt = np.zeros((len(own), n)); ins = np.isin(smp, samples)
    for i in range(n):
        m = (own == i) & ins
        if not m.any():
            m = (own == i) & (smp == 0)
        Wt[m, i] = 1.0 / m.sum()
    return Wt


def choice_dist(V, pool):
    Vp = V[:, pool]; best = Vp.max(1, keepdims=True)
    T = (Vp >= best - 1e-9).astype(np.float64)
    return T / T.sum(1, keepdims=True)


def process(args):
    path, models = args
    W = ref_weights(models); M = len(models)
    groups = {}
    for k in REFS:
        g = {}
        for m in range(M):
            if W[k][m] is not None:
                g.setdefault(W[k][m].tobytes(), (W[k][m], []))[1].append(m)
        groups[k] = list(g.values())
    out = []
    for d in pickle.load(open(path, 'rb')):
        pool = np.asarray(d['pool'])
        if len(pool) < 2:
            continue
        raw0 = d['raw'].astype(np.float64)
        ex = ~np.isnan(d['exact'])
        raw = raw0.copy(); raw[:, ex] = d['exact'][ex]
        V03 = raw @ weights(d, S03); V47 = raw @ weights(d, S47); VR = raw @ weights(d, SREF)
        q03 = choice_dist(V03, pool); q47 = choice_dist(V47, pool)
        r = {'key': (d['group'], d['seed'], d['side']), 'dtype': d['dtype'], 'turn': int(d['turn']), 'npool': len(pool)}
        for k in REFS:
            ag = np.full(M, np.nan); ls = np.full(M, np.nan)
            for w, ms in groups[k]:
                R = (w @ VR)[pool]
                tr = (R >= R.max() - 1e-9).astype(float); tr /= tr.sum()
                ms = np.array(ms)
                ag[ms] = q03[ms] @ tr; ls[ms] = R.max() - q03[ms] @ R
            r[f'agree_{k}'] = ag; r[f'loss_{k}'] = ls
        r['P'] = (q03 @ q03.T).astype(np.float32)          # pairwise same-choice probability [M, M]
        r['self47'] = (q03 * q47).sum(1)
        # B4: reading noise (network rows only, no exact substitution), spread, gap / paired SE
        own = d['owner'].astype(int); smp = d['samp'].astype(int)
        sds = []
        for i in pool:
            mrow = (own == i) & ~ex
            if mrow.sum() >= 2:
                sds.append(raw0[:, mrow].std(1, ddof=1))
        r['sd_read'] = np.mean(sds, 0) if sds else np.full(M, np.nan)
        r['n_stoch'] = len(sds)
        X = V03[:, pool]
        r['spread'] = X.std(1, ddof=1)
        order = np.argsort(-X, axis=1)
        z = np.full(M, np.nan)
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
            z[m] = gap / se if se > 0 else np.inf
        r['gapz'] = z
        out.append(r)
    return out


def boot_diff(x, y, game, B, rng):
    """x [D] metric of model / group, y [D] baseline; cluster bootstrap over games of mean(x - y)."""
    dlt = x - y
    ok = ~np.isnan(dlt)
    g = game[ok]; v = dlt[ok]
    G = game.max() + 1
    s = np.bincount(g, v, G); c = np.bincount(g, minlength=G).astype(float)
    pt = v.mean()
    draws = []
    for _ in range(B):
        w = rng.multinomial(G, np.ones(G) / G).astype(float)
        draws.append((w * s).sum() / (w * c).sum())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def spearman(a, b):
    ra = rankdata(a); rb = rankdata(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = json.load(open(REPLAY / 'run.json'))['models']; M = len(models)
    cfg = np.array([cfg_of(m) for m in models])
    files = sorted(glob.glob(str(REPLAY / 'chunk_*.pkl')))
    import multiprocessing as mp
    with mp.Pool(a.procs) as pool:
        parts = pool.map(process, [(f, models) for f in files])
    rows = [r for p in parts for r in p]
    Dn = len(rows)
    gid = {}
    game = np.array([gid.setdefault(r['key'], len(gid)) for r in rows])
    dtype = np.array([r['dtype'] for r in rows]); turn = np.array([r['turn'] for r in rows])
    arr = {k: np.stack([r[k] for r in rows], 1) for k in rows[0] if isinstance(rows[0][k], np.ndarray) and k != 'P'}
    res = {'n_decisions': Dn, 'n_games': len(gid), 'models': models}

    # ---- check against decision_metrics.npz (final player) loss_R1 / agree_R1
    z = np.load(D / 'final_scale/metric_final/decision_metrics.npz')
    assert list(z['models']) == models and z['loss_R1'].shape[1] == Dn
    res['check_R1'] = {'loss_maxabs': float(np.nanmax(np.abs(z['loss_R1'] - arr['loss_a']))),
                       'agree_maxabs': float(np.nanmax(np.abs(z['agree_R1'] - arr['agree_a'])))}
    print('check', res['check_R1'], flush=True)

    rng = np.random.default_rng(20261128)
    idx = {c: np.where(cfg == c)[0] for c in set(cfg)}
    capgroups = {'cap_best': '小网络 3 轮（5）', 'cap_mlp64x2': 'MLP 64×2', 'cap_mlp32x2': 'MLP 32×2',
                 'cap_res1024x4': '残差 1024×4（3）'}
    # ---- B2
    b2 = {}
    for k in REFS:
        for met in ('loss', 'agree'):
            A_ = arr[f'{met}_{k}']
            base = np.nanmean(A_[idx['r1_N']], 0)
            for c in capgroups:
                x = np.nanmean(A_[idx[c]], 0) if not np.all(np.isnan(A_[idx[c]])) else None
                if x is None:
                    continue
                sign = -1.0 if met == 'loss' else 1.0   # + = cap predicted stronger
                pt, lo, hi = boot_diff(sign * x, sign * base, game, a.boot, rng)
                verdict = '分不出' if lo <= 0 <= hi else ('预测更强' if lo > 0 else '预测更弱')
                if c != 'cap_res1024x4':
                    rb = '判对' if lo > 0 else ('判反' if hi < 0 else '分不出')
                else:
                    rb = '只报'
                b2[f'{k}|{met}|{c}'] = dict(pt=pt, lo=lo, hi=hi, verdict=verdict, ruleB=rb,
                                            cap_mean=float(np.nanmean(x)), N_mean=float(np.nanmean(base)))
    res['B2'] = b2
    # within-config Spearman (40 scale models) vs final Elo
    eb = np.load(D / 'final_scale/analysis/elo_boot_final.npz')
    names = list(eb['names'])
    sm = [m for m in models if cfg_of(m) in SCALE]
    si = np.array([models.index(m) for m in sm]); ei = np.array([names.index(m) for m in sm])
    elo = eb['elo'][ei]; edraw = eb['draws'][:, ei]
    scfg = np.array([SCALE.index(cfg_of(m)) for m in sm])
    G = game.max() + 1
    wsp = {}
    for k in REFS:
        A_ = -arr[f'loss_{k}'][si]                    # [40, D] oriented (+ = stronger)
        if np.isnan(A_).any():
            continue
        S_ = np.stack([np.bincount(game, A_[j], G) for j in range(len(si))]); C_ = np.bincount(game, minlength=G)

        def within(v, e, picks=range(8)):
            vv, ee = [], []
            for c in picks:
                mm = scfg == c
                vv.append(v[mm] - v[mm].mean()); ee.append(e[mm] - e[mm].mean())
            return spearman(np.concatenate(vv), np.concatenate(ee))

        def between(v, e):
            return spearman(np.array([v[scfg == c].mean() for c in range(8)]), np.array([e[scfg == c].mean() for c in range(8)]))
        v0 = A_.mean(1)
        pw, pb, pa = within(v0, elo), between(v0, elo), spearman(v0, elo)
        dr_w, dr_b = [], []
        for b in range(a.boot):
            w = rng.multinomial(G, np.ones(G) / G).astype(float)
            v = (S_ * w).sum(1) / (C_ * w).sum()
            e = edraw[b % len(edraw)]
            picks = rng.integers(0, 8, 8)
            # config resampling for within: concatenate picked configs (duplicates allowed)
            vv, ee = [], []
            for c in picks:
                mm = scfg == c
                vv.append(v[mm] - v[mm].mean()); ee.append(e[mm] - e[mm].mean())
            dr_w.append(spearman(np.concatenate(vv), np.concatenate(ee)))
            dr_b.append(between(v, e))
        wsp[k] = dict(all=pa, between=pb, within=pw, within_lo=float(np.percentile(dr_w, 2.5)),
                      within_hi=float(np.percentile(dr_w, 97.5)), between_lo=float(np.percentile(dr_b, 2.5)),
                      between_hi=float(np.percentile(dr_b, 97.5)))
    res['B2_spearman'] = wsp

    # ---- B3 agreement
    P = np.zeros((M, M)); cell = {}
    for r in rows:
        P += r['P']
        tb = next(i for i, (l, h) in enumerate(TB) if l <= r['turn'] <= h)
        for key in (('dtype', r['dtype']), ('turn', tb)):
            if key not in cell:
                cell[key] = [np.zeros((M, M)), 0]
            cell[key][0] += r['P']; cell[key][1] += 1
    P /= Dn

    def mean_pairs(Pm, A, B):
        vals = [Pm[i, j] for i in A for j in B if i != j]
        return float(np.mean(vals)) if vals else None
    b3 = {'same_config_seeds': {}, 'self_resample_0_3_vs_4_7': {}}
    for c in sorted(set(cfg)):
        if len(idx[c]) > 1:
            b3['same_config_seeds'][c] = mean_pairs(P, idx[c], idx[c])
        b3['self_resample_0_3_vs_4_7'][c] = float(arr['self47'][idx[c]].mean())
    s512 = [c for c in SCALE] + ['r2_V2mix']
    cross = [mean_pairs(P, idx[x], idx[y]) for i, x in enumerate(s512) for y in s512[i + 1:]]
    b3['512_cross_data_configs_mean'] = float(np.mean(cross))
    nmish = ['r1_N', 'r2_Nplus', 'r2_Nmatch']
    b3['512_cross_Nm_family'] = float(np.mean([mean_pairs(P, idx[x], idx[y]) for i, x in enumerate(nmish) for y in nmish[i + 1:]]))
    for c in ['cap_best', 'cap_mlp64x2', 'cap_mlp32x2', 'cap_res1024x4', 'r2_Nplus', 'r2_V2mixf', 'r2_Nmatch']:
        b3[f'r1_N_vs_{c}'] = mean_pairs(P, idx['r1_N'], idx[c])
    b3['small_between'] = {f'{x}_vs_{y}': mean_pairs(P, idx[x], idx[y]) for i, x in enumerate(SMALL) for y in SMALL[i + 1:]}
    b3['small_vs_res'] = mean_pairs(P, np.concatenate([idx[c] for c in SMALL]), idx['cap_res1024x4'])
    b3['cap_best_vs_cap_mlp64'] = mean_pairs(P, idx['cap_best'], idx['cap_mlp64x2'])
    strat = {}
    for key, (Pk, n) in sorted(cell.items(), key=lambda t: str(t[0])):
        Pk = Pk / n
        nn = mean_pairs(Pk, idx['r1_N'], idx['r1_N'])
        strat[f'{key[0]}={key[1]}'] = dict(n=n, N_seeds=nn, N_vs_cb=mean_pairs(Pk, idx['r1_N'], idx['cap_best']),
                                           cb_seeds=mean_pairs(Pk, idx['cap_best'], idx['cap_best']),
                                           N_vs_res=mean_pairs(Pk, idx['r1_N'], idx['cap_res1024x4']),
                                           res_seeds=mean_pairs(Pk, idx['cap_res1024x4'], idx['cap_res1024x4']),
                                           N_vs_Np=mean_pairs(Pk, idx['r1_N'], idx['r2_Nplus']))
        e = strat[f'{key[0]}={key[1]}']
        e['excess_disagree_cb'] = (1 - e['N_vs_cb']) - (1 - nn)
        e['excess_disagree_res'] = (1 - e['N_vs_res']) - (1 - nn)
        e['excess_disagree_Np'] = (1 - e['N_vs_Np']) - (1 - nn)
    b3['strata'] = strat
    res['B3'] = b3
    np.save(out / 'agree_matrix.npy', P)

    # ---- B4 smoothness
    b4 = {}
    for c in sorted(set(cfg)):
        ii = idx[c]
        sd = arr['sd_read'][ii]; sp = arr['spread'][ii]; gz = arr['gapz'][ii]
        ok = ~np.isnan(sd[0])
        ratio = sd[:, ok] / np.maximum(sp[:, ok], 1e-9)
        b4[c] = dict(n_models=len(ii), sd_read_median=float(np.nanmedian(sd)), sd_read_mean=float(np.nanmean(sd)),
                     spread_median=float(np.median(sp)), spread_mean=float(sp.mean()),
                     noise_over_spread_median=float(np.median(ratio)),
                     gapz_median=float(np.median(gz[np.isfinite(gz)])),
                     undec=float(z['undec'][ii].mean()), stab=float(z['stab'][ii].mean()),
                     self47=float(arr['self47'][ii].mean()))
    res['B4'] = b4
    # same-decision paired comparison of noise ratio (cap vs r1_N), decisions with a stochastic candidate
    ok = ~np.isnan(arr['sd_read'][0])
    b4p = {}
    for c in ['cap_best', 'cap_mlp64x2', 'cap_mlp32x2', 'cap_res1024x4']:
        for q in ('sd_read', 'spread'):
            x = np.nanmean(arr[q][idx[c]], 0); y = np.nanmean(arr[q][idx['r1_N']], 0)
            msk = ok if q == 'sd_read' else np.ones(Dn, bool)
            b4p[f'{c}|{q}|log_ratio_mean'] = float(np.mean(np.log(x[msk] / np.maximum(y[msk], 1e-12))))
    res['B4_paired'] = b4p

    # ---- B5 endings: capacity model vs pool Nm full, same games (f_X{i}__N{j}); plus final.json tables
    fj = json.load(open(D / 'final_scale/analysis/final.json'))
    res['B5_final_json'] = {k: fj['endings'][k]['F'] for k in ['N|V', 'N|SG', 'Cb|V', 'Cb|SG', 'Rr|V', 'Rr|SG',
                                                                'M64|V', 'M64|SG', 'M32|V', 'M32|SG', 'Np|V', 'Vx|V']}
    b5 = {}
    for tag in ['Cb', 'Rr', 'M64', 'M32']:
        rs = []
        for f in glob.glob(str(D / f'final_scale/games/f_{tag}[0-9]__N[0-9].jsonl')):
            for l in open(f):
                g = json.loads(l)
                if not g.get('aborted'):
                    rs.append(g)
        n = len(rs)
        sc = np.array([g['score'] for g in rs])
        selfe = np.array([bool(g.get('self_end')) for g in rs]); opps = np.array([bool(g.get('opp_self_end')) for g in rs])
        dfc = np.array([g['win_reason'] == 'defcon' for g in rs])
        b5[tag] = dict(n=n, score=float(sc.mean()), cap_self_end=float(selfe.mean()),
                       cap_self_defcon=float((selfe & dfc).mean()), N_self_end=float(opps.mean()),
                       N_self_defcon=float((opps & dfc).mean()), mean_turn=float(np.mean([g['final_turn'] for g in rs])),
                       cap_win_turn10=float(np.mean([(g['score'] == 1.0) and g['final_turn'] == 10 for g in rs])),
                       reasons_capwin={r_: int(sum(1 for g in rs if g['score'] == 1.0 and g['win_reason'] == r_))
                                       for r_ in sorted({g['win_reason'] for g in rs})},
                       reasons_caploss={r_: int(sum(1 for g in rs if g['score'] == 0.0 and g['win_reason'] == r_))
                                        for r_ in sorted({g['win_reason'] for g in rs})},
                       score_no_selfend=float(sc[~selfe & ~opps].mean()))
    res['B5_same_games'] = b5
    json.dump(res, open(out / 'b_existing.json', 'w'), indent=1, ensure_ascii=False, default=float)
    np.savez_compressed(out / 'per_decision.npz', models=np.array(models), game=game, dtype=dtype, turn=turn,
                        **{k: v.astype(np.float32) for k, v in arr.items()})
    print('done', Dn, flush=True)


if __name__ == '__main__':
    main()
