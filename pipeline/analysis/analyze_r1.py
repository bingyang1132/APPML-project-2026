"""Round-1 analysis: per-group game tables, seed-level comparisons (two-level bootstrap + Welch), Q1 / Q2 correlations.

Group files: <games>/<cond>_<cfg>_<tag>.jsonl from agent/run_games_r1.py, cond in a (rules none vs
safe_greedy_static), b (rules safe vs safe_greedy_static), c (rules none vs greedy), d (V_Na, rules none vs sgs),
e (variance decomposition, rules none vs sgs), f (V vs V). Score = win 1 / draw 0.5 / loss 0; "win%" = score mean.

    python analysis/analyze_r1.py --games <dir> --offline <csv> --out-dir <dir>
"""
from __future__ import annotations

import argparse, csv, glob, json, math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(12345)
B = 10000


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_groups(d):
    G = {}
    for f in sorted(glob.glob(f'{d}/*.jsonl')):
        if f.endswith('.log.jsonl') or Path(f).name == 'errors.jsonl':
            continue
        rows = [json.loads(l) for l in open(f) if l.strip()]
        G[Path(f).stem] = rows
    return G


SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')


def group_row(name, rows):
    ok = [r for r in rows if 'error' not in r and not r.get('aborted')]
    for r in ok:  # rule attribution (recomputed: the first timing rows used the last-mover definition)
        r['self_end'] = bool(r.get('loser') == r['side'] and r['win_reason'] in SELF)
        r['opp_self_end'] = bool(r.get('loser') not in (None, r['side']) and r['win_reason'] in SELF)
    n = len(ok); sc = sum(r['score'] for r in ok); w = sum(r['won'] for r in ok)
    lo, hi = wilson(sc, n)
    side = {s: [r for r in ok if r['side'] == s] for s in ('USSR', 'USA')}
    endw = Counter(r['win_reason'] for r in ok if r['won']); endl = Counter(r['win_reason'] for r in ok
                                                                            if not r['won'] and not r['draw'])
    return {'group': name, 'n': n, 'errors': sum('error' in r for r in rows), 'aborted': sum(bool(r.get('aborted')) for r in rows),
            'wins': w, 'draws': sum(r['draw'] for r in ok), 'score_pct': 100 * sc / n if n else float('nan'),
            'wilson_lo': 100 * lo, 'wilson_hi': 100 * hi,
            'ussr_pct': 100 * np.mean([r['score'] for r in side['USSR']]) if side['USSR'] else float('nan'),
            'usa_pct': 100 * np.mean([r['score'] for r in side['USA']]) if side['USA'] else float('nan'),
            'self_end': sum(r.get('self_end', False) for r in ok), 'opp_self_end': sum(r.get('opp_self_end', False) for r in ok),
            'mean_turn': np.mean([r['final_turn'] for r in ok]) if ok else float('nan'),
            'sec_per_game': np.mean([r['seconds'] for r in ok]) if ok else float('nan'),
            'win_ends': dict(endw.most_common()), 'loss_ends': dict(endl.most_common())}


def seed_scores(rows):
    """game seed -> mean score over the (up to two) sides: the resampling unit inside a model."""
    d = defaultdict(list)
    for r in rows:
        if 'error' not in r and not r.get('aborted'):
            d[r['seed']].append(r['score'])
    return np.array([np.mean(v) for v in d.values()])


def two_level(A, Bm, reps=B):
    """A, Bm: lists of per-model arrays of per-game-seed scores. Returns (diff mean B-A, 2.5%, 97.5%)."""
    out = np.empty(reps)
    for i in range(reps):
        ms = []
        for grp in (A, Bm):
            pick = RNG.integers(0, len(grp), len(grp))
            ms.append(np.mean([grp[j][RNG.integers(0, len(grp[j]), len(grp[j]))].mean() for j in pick]))
        out[i] = ms[1] - ms[0]
    return float(np.mean([g.mean() for g in Bm]) - np.mean([g.mean() for g in A])), *np.percentile(out, [2.5, 97.5])


def welch(a, b):
    from scipy import stats
    a, b = np.asarray(a), np.asarray(b)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = stats.t.ppf(0.975, df); d = b.mean() - a.mean()
    p = 2 * (1 - stats.t.cdf(abs(d) / se, df)) if se > 0 else float('nan')
    return d, d - t * se, d + t * se, p


def spearman(x, y):
    from scipy import stats
    return float(stats.spearmanr(x, y).correlation)


def fmt(x, nd=1):
    return '-' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', required=True)
    ap.add_argument('--offline', default=None)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--min-n', type=int, default=1, help='only groups with at least this many finished games')
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    G = load_groups(args.games)
    rows = [group_row(k, v) for k, v in G.items()]
    rows = [r for r in rows if r['n'] >= args.min_n]
    md = ['# Round-1 game results (auto-generated by analysis/analyze_r1.py)', '']
    # ---- per-group table
    md += ['## Per group', '', '| group | n | score% | Wilson 95% | USSR% | USA% | draws | self-end (own immediate loss) | opp self-end | mean end turn | s/game | errors | win ends | loss ends |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['group']} | {r['n']} | {fmt(r['score_pct'])} | {fmt(r['wilson_lo'])}-{fmt(r['wilson_hi'])} | "
                  f"{fmt(r['ussr_pct'])} | {fmt(r['usa_pct'])} | {r['draws']} | {r['self_end']} | {r['opp_self_end']} | "
                  f"{fmt(r['mean_turn'])} | {fmt(r['sec_per_game'], 0)} | {r['errors']} | "
                  f"{', '.join(f'{k} {v}' for k, v in r['win_ends'].items())} | {', '.join(f'{k} {v}' for k, v in r['loss_ends'].items())} |")
    with open(out / 'groups.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({**r, 'win_ends': json.dumps(r['win_ends']), 'loss_ends': json.dumps(r['loss_ends'])})
    by = {r['group']: r for r in rows}
    # ---- seed-level comparison per condition
    md += ['', '## Configurations, 5 training seeds each (unit = trained model)', '',
           'game-noise sd = mean standard error of one model\'s score from its own games (seed pairs as units): the sd across models expected if all models were equally strong.', '',
           '| condition | config | models | mean score% | sd | min | max | range | game-noise sd | scores |', '|---|---|---|---|---|---|---|---|---|---|']
    comps = []
    conds = {'a': 'rules none vs safe_greedy_static', 'b': 'rules safe vs safe_greedy_static', 'c': 'rules none vs greedy'}
    cfg_models = {}
    for c in ('a', 'b', 'c', 'd'):
        for cfg in ('S', 'N', 'Na'):
            names = [f'{c}_{cfg}_s{s}' for s in range(5) if f'{c}_{cfg}_s{s}' in by]
            if not names:
                continue
            v = np.array([by[n]['score_pct'] for n in names]); cfg_models[(c, cfg)] = names
            noise = np.mean([seed_scores(G[n]).std(ddof=1) / math.sqrt(len(seed_scores(G[n]))) * 100 for n in names])
            md.append(f"| {c} ({conds.get(c, 'rules none vs safe_greedy_static')}) | V_{cfg} | {len(names)} | {fmt(v.mean())} | "
                      f"{fmt(v.std(ddof=1) if len(v) > 1 else float('nan'))} | {fmt(v.min())} | {fmt(v.max())} | {fmt(v.max()-v.min())} | "
                      f"{fmt(noise)} | {', '.join(fmt(x) for x in v)} |")
    md += ['', '## V_N - V_S (and V_Na - V_S, V_Na - V_N), score points', '',
           'Two-level bootstrap: resample the 5 models of each config, then the game seeds (both sides of a seed together) inside each model; 10,000 reps. Welch: the 5 per-model scores as 5 observations.', '',
           '| condition | comparison | models | diff | 2-level bootstrap 95% | Welch 95% | Welch p | conclusive? |', '|---|---|---|---|---|---|---|---|']
    pairs = [('S', 'N'), ('S', 'Na'), ('N', 'Na')]
    for c in ('a', 'b', 'c'):
        for x, y in pairs:
            cx, cy = (c, x), (('a' if c == 'a' else c) if y != 'Na' else 'd', y)
            if y == 'Na' and c != 'a':
                continue
            if cx not in cfg_models or cy not in cfg_models:
                continue
            A = [seed_scores(G[n]) * 100 for n in cfg_models[cx]]; Bm = [seed_scores(G[n]) * 100 for n in cfg_models[cy]]
            d, lo, hi = two_level(A, Bm)
            if len(A) > 1 and len(Bm) > 1:
                wd, wlo, whi, p = welch([a.mean() for a in A], [b.mean() for b in Bm])
            else:
                wlo = whi = p = float('nan')
            concl = 'yes' if (lo > 0 or hi < 0) and (wlo > 0 or whi < 0) else ('bootstrap only' if (lo > 0 or hi < 0) else 'no')
            comps.append({'cond': c, 'cmp': f'V_{y} - V_{x}', 'diff': d, 'boot_lo': lo, 'boot_hi': hi, 'welch_lo': wlo,
                          'welch_hi': whi, 'welch_p': p, 'nA': len(A), 'nB': len(Bm)})
            md.append(f"| {c} | V_{y} - V_{x} | {len(A)} vs {len(Bm)} | {fmt(d)} | {fmt(lo)} .. {fmt(hi)} | {fmt(wlo)} .. {fmt(whi)} | {fmt(p, 3)} | {concl} |")
    # ---- variance decomposition (e): around V_N s0 (subset/init/order 0, full data = a_N_s0)
    vd = {}
    for cls in ('init', 'order', 'sub'):
        names = [n for n in sorted(by) if n.startswith(f'e_N_{cls}')]
        base = 'a_N_s0' if cls != 'sub' else 'e_N_sub0'
        ms = ([base] if base in by else []) + [n for n in names if n != base]
        if len(ms) >= 2:
            v = np.array([by[n]['score_pct'] for n in ms])
            # expected sd from game noise alone: binomial-ish, per model sd of the score mean (seed-paired)
            noise = np.mean([seed_scores(G[n]).std(ddof=1) / math.sqrt(len(seed_scores(G[n]))) * 100 for n in ms])
            vd[cls] = {'models': ms, 'scores': v.tolist(), 'sd': float(v.std(ddof=1)), 'range': float(v.max() - v.min()),
                       'game_noise_sd': float(noise)}
    if vd:
        md += ['', '## Variance decomposition (rules none vs safe_greedy_static; pool Nm; one seed source varied at a time)', '',
               'Base for init / order = V_N s0 (a_N_s0, full data); base for sub = N_sub0 (0.8 of the training games, subset seed 0). '
               'game-noise sd = mean over models of the standard error of a model\'s score from its own games (what the sd would be if all models were equally strong).', '',
               '| source varied | models | scores | sd | range | game-noise sd |', '|---|---|---|---|---|---|']
        for cls, r in vd.items():
            md.append(f"| {cls} | {len(r['models'])} | {', '.join(fmt(x) for x in r['scores'])} | {fmt(r['sd'])} | {fmt(r['range'])} | {fmt(r['game_noise_sd'])} |")
    # ---- seed heterogeneity: is the spread across trained models larger than game noise? (Cochran's Q)
    fam = {}
    for (c, cfg), names in cfg_models.items():
        if len(names) >= 2:
            fam[f'{c}: V_{cfg} s0-4'] = names
    nfam = [n for n in ['a_N_s0', 'a_N_s1', 'a_N_s2', 'a_N_s3', 'a_N_s4'] if n in by] + \
        [n for n in sorted(by) if n.startswith('e_N_init') or n.startswith('e_N_order')]
    if len(nfam) > 5:
        fam['a/e: V_N recipe, full Nm (s0-4 + init / order variants)'] = nfam
    sfam = [n for n in sorted(by) if n.startswith('e_N_sub')]
    if len(sfam) >= 2:
        fam['e: N_sub (0.8 of Nm, subset seed varies)'] = sfam
    het = {}
    if fam:
        from scipy import stats as _st
        md += ['', '## Training-seed spread vs game noise', '',
               "Cochran's Q over the models of a family (each model's score with its own seed-paired standard error); excess sd = sqrt(max(0, sd^2 - mean se^2)), the spread attributable to training seeds.", '',
               '| family | models | games / model | sd of scores | game-noise sd | excess (seed) sd | Q | df | p (heterogeneity) |', '|---|---|---|---|---|---|---|---|---|']
        for lab, names in fam.items():
            x = np.array([seed_scores(G[n]).mean() * 100 for n in names])
            se = np.array([seed_scores(G[n]).std(ddof=1) / math.sqrt(len(seed_scores(G[n]))) * 100 for n in names])
            w = 1 / se ** 2; xb = (w * x).sum() / w.sum(); Q = float((w * (x - xb) ** 2).sum()); df = len(x) - 1
            p = float(1 - _st.chi2.cdf(Q, df)); sd = float(x.std(ddof=1)); noise = float(np.sqrt(np.mean(se ** 2)))
            exc = math.sqrt(max(0.0, sd ** 2 - noise ** 2))
            het[lab] = {'models': names, 'sd': sd, 'noise': noise, 'excess': exc, 'Q': Q, 'df': df, 'p': p}
            ng = sorted({by[n]['n'] for n in names})
            md.append(f"| {lab} | {len(names)} | {'/'.join(map(str, ng))} | {fmt(sd)} | {fmt(noise)} | {fmt(exc)} | {Q:.1f} | {df} | {p:.3f} |")
        json.dump(het, open(out / 'heterogeneity.json', 'w'), indent=1)
    # ---- f: V vs V (score of the first-named model)
    fg = [n for n in sorted(by) if n.startswith('f_')]
    if fg:
        arrs = [seed_scores(G[n]) * 100 for n in fg]
        reps = []
        for _ in range(B):
            pick = RNG.integers(0, len(arrs), len(arrs))
            reps.append(np.mean([arrs[j][RNG.integers(0, len(arrs[j]), len(arrs[j]))].mean() for j in pick]))
        lo, hi = np.percentile(reps, [2.5, 97.5])
        md += ['', '## f: value player vs value player (both rules none; score of the first-named model)', '',
               f"{len(fg)} pairings, mean {np.mean([a.mean() for a in arrs]):.1f}; two-level bootstrap (pairings, then seeds) 95% {lo:.1f} .. {hi:.1f}.", '',
               '| pairing | n | score% of first | Wilson 95% |', '|---|---|---|---|']
        for n in fg:
            md.append(f"| {n[2:]} | {by[n]['n']} | {fmt(by[n]['score_pct'])} | {fmt(by[n]['wilson_lo'])}-{fmt(by[n]['wilson_hi'])} |")
    # ---- Q2
    md += ['', '## Q2: does the ranking depend on the opponent? (rules none: vs safe_greedy_static (a) vs greedy (c))', '']
    m10 = [f'{cfg}_s{s}' for cfg in ('S', 'N') for s in range(5) if f'a_{cfg}_s{s}' in by and f'c_{cfg}_s{s}' in by]
    q2 = {}
    if len(m10) >= 4:
        xa = np.array([by['a_' + m]['score_pct'] for m in m10]); xc = np.array([by['c_' + m]['score_pct'] for m in m10])
        rho = spearman(xa, xc)
        sa = {m: seed_scores(G['a_' + m]) for m in m10}; sc_ = {m: seed_scores(G['c_' + m]) for m in m10}
        bg, bm = [], []
        for _ in range(2000):  # games inside models (noise of the win rates)
            ra = [sa[m][RNG.integers(0, len(sa[m]), len(sa[m]))].mean() for m in m10]
            rc = [sc_[m][RNG.integers(0, len(sc_[m]), len(sc_[m]))].mean() for m in m10]
            bg.append(spearman(ra, rc))
            pick = RNG.integers(0, len(m10), len(m10))  # models and games
            if len(set(pick)) > 2:
                bm.append(spearman([ra[i] for i in pick], [rc[i] for i in pick]))
        lo, hi = np.nanpercentile(bg, [2.5, 97.5]); lo2, hi2 = np.nanpercentile(bm, [2.5, 97.5])
        q2 = {'models': m10, 'rho': rho, 'boot_games': (lo, hi), 'boot_models_games': (lo2, hi2)}
        md += [f'{len(m10)} models. Spearman rho = {rho:.2f}; bootstrap over games inside models 95% {lo:.2f} .. {hi:.2f}; '
               f'over models and games {lo2:.2f} .. {hi2:.2f}.', '',
               '| model | vs safe_greedy_static (a) | vs greedy (c) | rank a | rank c |', '|---|---|---|---|---|']
        ra_, rc_ = (-xa).argsort().argsort() + 1, (-xc).argsort().argsort() + 1
        for i, m in enumerate(m10):
            md.append(f'| {m} | {fmt(xa[i])} | {fmt(xc[i])} | {ra_[i]} | {rc_[i]} |')
        sgn = [c for c in comps if c['cmp'] == 'V_N - V_S' and c['cond'] in ('a', 'b', 'c')]
        md += ['', 'Sign of V_N - V_S: ' + ', '.join(f"{c['cond']}: {c['diff']:+.1f}" for c in sgn)]
        md += ['', 'Rank agreement between conditions, all 10 models and within each config (5 models; the seed-to-seed ranking):', '',
               '| conditions | rho all 10 | rho within V_S | rho within V_N | mean within |', '|---|---|---|---|---|']
        for c1, c2 in (('a', 'c'), ('a', 'b'), ('b', 'c')):
            ms = [m for m in m10 if f'{c1}_{m}' in by and f'{c2}_{m}' in by]
            if len(ms) < 4:
                continue
            x1 = [by[f'{c1}_{m}']['score_pct'] for m in ms]; x2 = [by[f'{c2}_{m}']['score_pct'] for m in ms]
            w = {}
            for cfg in ('S', 'N'):
                idx = [i for i, m in enumerate(ms) if m.startswith(cfg + '_')]
                w[cfg] = spearman([x1[i] for i in idx], [x2[i] for i in idx]) if len(idx) >= 4 else float('nan')
            q2[f'{c1}{c2}'] = {'all': spearman(x1, x2), **w}
            md.append(f"| {c1} vs {c2} | {fmt(spearman(x1, x2), 2)} | {fmt(w['S'], 2)} | {fmt(w['N'], 2)} | {fmt(np.nanmean(list(w.values())), 2)} |")
    # ---- Q1
    if args.offline and Path(args.offline).exists():
        off = list(csv.DictReader(open(args.offline)))
        O = defaultdict(dict)
        for r in off:
            O[r['model']][r['pool']] = r
        md += ['', '## Q1: offline metrics vs playing strength (score% in condition a / d / e: rules none vs safe_greedy_static)', '']
        cand = []
        for g, r in by.items():
            c, rest = g.split('_', 1)
            if c in ('a', 'd', 'e'):
                cand.append(('r1_' + rest, r['score_pct'], c))   # group a_S_s0 <-> checkpoint r1_S_s0
        cand = [(m, s, c) for m, s, c in cand if m in O]
        for m in O:  # own training pool (S for V_S, Nm for V_N / V_Na / decomposition models)
            O[m]['own'] = O[m]['S' if m.split('_')[1] == 'S' else 'Nm']
        def cfg_of(m):  # recipe: S, N (full Nm; also the init / order variants), Na, Nsub (0.8 of Nm)
            return 'Nsub' if m.split('_')[2].startswith('sub') else m.split('_')[1]
        metrics = [(f'{k}@{p}', p, k) for p in ('S', 'Nm', 'own') for k in ('auc', 'logloss', 'ece', 'brier', 'auc_t1-3', 'auc_t4-7', 'auc_t8-10')]
        md += [f'{len(cand)} models (main seeds a + d; e = variance-decomposition models where played).', '',
               '| metric | all models rho | n | within-config rho per recipe (configs with >= 4 models); pooled over recipes after removing each recipe mean, permutation p | config means rho (n configs) |', '|---|---|---|---|---|']
        q1 = []
        for lab, p, k in metrics:
            xs = np.array([float(O[m][p][k]) for m, _, _ in cand]); ys = np.array([s for _, s, _ in cand])
            rho = spearman(xs, ys) if len(cand) > 3 else float('nan')
            cfgs = defaultdict(list)
            for (m, s, c), x in zip(cand, xs):
                cfgs[cfg_of(m)].append((x, s))
            wr = {k: spearman([a for a, _ in v], [b for _, b in v]) for k, v in sorted(cfgs.items()) if len(v) >= 4}
            dx, dy = [], []
            for v in cfgs.values():
                a = np.array(v)
                if len(a) >= 2:
                    dx += list(a[:, 0] - a[:, 0].mean()); dy += list(a[:, 1] - a[:, 1].mean())
            pooled = spearman(dx, dy) if len(dx) > 3 else float('nan')
            # permutation p (two-sided): shuffle the scores inside each config, recompute the pooled within rho
            perm_p = float('nan')
            if len(dx) > 3:
                groups = [np.array(v) for v in cfgs.values() if len(v) >= 2]
                hits = 0
                for _ in range(2000):
                    px, py = [], []
                    for a in groups:
                        ys_ = RNG.permutation(a[:, 1])
                        px += list(a[:, 0] - a[:, 0].mean()); py += list(ys_ - ys_.mean())
                    hits += abs(spearman(px, py)) >= abs(pooled) - 1e-12
                perm_p = hits / 2000
            cm = [(np.mean([a for a, _ in v]), np.mean([b for _, b in v])) for v in cfgs.values()]
            crho = spearman([a for a, _ in cm], [b for _, b in cm]) if len(cm) >= 3 else float('nan')
            q1.append({'metric': lab, 'rho_all': rho, 'n': len(cand), 'within': wr, 'pooled_within': pooled,
                       'pooled_within_perm_p': perm_p, 'config_rho': crho})
            md.append(f"| {lab} | {fmt(rho, 2)} | {len(cand)} | {', '.join(f'{k} {fmt(x, 2)}' for k, x in wr.items())}; pooled {fmt(pooled, 2)} (perm p {fmt(perm_p, 3)}) | {fmt(crho, 2)} ({len(cm)}) |")
        md += ['', '| model | score% | ' + ' | '.join(l for l, _, _ in metrics[:4] + metrics[7:11]) + ' |', '|---' * 10 + '|']
        for m, s, c in sorted(cand):
            md.append(f'| {m} | {fmt(s)} | ' + ' | '.join(fmt(float(O[m][p][k]), 4) for _, p, k in metrics[:4] + metrics[7:11]) + ' |')
        json.dump(q1, open(out / 'q1.json', 'w'), indent=1, default=float)
    json.dump({'comparisons': comps, 'q2': q2}, open(out / 'comparisons.json', 'w'), indent=1, default=float)
    (out / 'games_summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
