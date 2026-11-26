"""Round-2 cross-play table: all pairs of a player set on game seeds 7000-7199 x both sides (400 games per pair),
pairwise score matrix, Bradley-Terry / Elo fit, goodness of fit, intransitive triples.

Every pair's games come from exactly one source list (see SOURCES): existing groups with identical settings are reused
(round-1 condition b, round-2 head-to-head P1, search sweep / final), the rest is games_r2/cross/x_<P>__<O>.jsonl
(agent/run_queue.py + search/run_search.py seat specs). In every file the row's 'score' is the score of the file's
player (named first); games are restricted to seeds --lo .. --hi with both sides finished (or all finished games of
those seeds with --allow-partial).

BT model: P(i beats j) = sigmoid(r_i - r_j), a draw counts as half a win (quasi-likelihood), r_SG = 0; Elo = r * 400 /
ln 10. Fit on pair totals by maximum likelihood. Goodness of fit: deviance G2 against the saturated model (each pair
its own rate) with df = pairs - (players - 1), chi2 p and a parametric-bootstrap p (binomial resampling from the
fitted model, refit); Pearson X2 with binomial variances and with seed-bootstrap variances (robust to side / seed
correlation). Elo intervals: bootstrap over game seeds inside each pair (both sides of a seed together), refit.

    python analysis/cross_r2.py --out-dir <dir> [--allow-partial]      # from <repo>/pipeline; games under $APPML_DATA
"""
from __future__ import annotations

import argparse, itertools, json, math, os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import optimize, stats

D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[2] / 'runs' / 'data'))   # games_r1/, games_r2/, remote_in/, search/
RNG = np.random.default_rng(20261126)
PLAYERS = ['SG', 'VS0', 'VN0', 'VM0', 'VP0', 'SL', 'SA2']
LABEL = {'SG': 'SafeGreedy (safe_greedy_static)', 'VS0': 'value r1_S_s0 + mask', 'VN0': 'value r1_N_s0 + mask',
         'VM0': 'value r2_V2mix_s0 + mask', 'VP0': 'value r2_Nplus_s0 + mask',
         'SL': 'search, linear leaf (search:linear, L)', 'SA2': 'search, V leaf r1_N_s0, alpha 0.5 (A2)'}
X = D / 'games_r2/cross'
# (player, opponent) -> files whose rows are scored for `player`
SOURCES = {
    ('VS0', 'SG'): [D / 'games_r1/b_S_s0.jsonl'],
    ('VN0', 'SG'): [D / 'games_r1/b_N_s0.jsonl'],
    ('VM0', 'VN0'): [D / 'games_r2/h_V2mix_s0.jsonl'],
    ('VP0', 'VN0'): [D / 'games_r2/h_Nplus_s0.jsonl'],
    ('SL', 'VN0'): [D / 'search/sweep/L_lin_n6m4k4_own.jsonl', X / 'x_SL__VN0.jsonl'],
    ('SA2', 'VN0'): [D / 'search/sweep/A2_n6m4k4_play_alpha05.jsonl', X / 'x_SA2__VN0.jsonl'],
    ('SA2', 'SG'): [D / 'search/final/F_A2_vs_sg_s7000a.jsonl', D / 'search/final/F_A2_vs_sg_s7000b.jsonl'],
}
for a, b in [('VM0', 'SG'), ('VP0', 'SG'), ('SL', 'SG'), ('VS0', 'VN0'), ('VS0', 'VM0'), ('VS0', 'VP0'), ('VM0', 'VP0'),
             ('SL', 'VS0'), ('SL', 'VM0'), ('SL', 'VP0'), ('SA2', 'VS0'), ('SA2', 'VM0'), ('SA2', 'VP0'), ('SA2', 'SL')]:
    SOURCES[(a, b)] = [X / f'x_{a}__{b}.jsonl']


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_pair(files, lo, hi, allow_partial):
    rows = []
    for f in files:
        if f.exists():
            rows += [json.loads(l) for l in open(f) if l.strip()]
    rows = [r for r in rows if 'error' not in r and not r.get('aborted') and lo <= r['seed'] <= hi]
    by = defaultdict(dict)
    for r in rows:
        by[r['seed']][r['side']] = r
    if not allow_partial:
        by = {s: v for s, v in by.items() if len(v) == 2}
    return by


def fit_bt(n, w, k):
    """n, w: k x k arrays (games, score of row vs col; only i<j filled with n, w for both orders consistent).
    Returns r (r[0] = 0)."""
    idx = [(i, j) for i in range(k) for j in range(i + 1, k) if n[i, j] > 0]

    def nll(x):
        r = np.concatenate([[0.0], x]); s = 0.0; g = np.zeros(k)
        for i, j in idx:
            p = 1 / (1 + math.exp(-(r[i] - r[j])))
            p = min(max(p, 1e-12), 1 - 1e-12)
            s -= w[i, j] * math.log(p) + (n[i, j] - w[i, j]) * math.log(1 - p)
            gr = -(w[i, j] - n[i, j] * p)
            g[i] += gr; g[j] -= gr
        return s, g[1:]
    res = optimize.minimize(nll, np.zeros(k - 1), jac=True, method='L-BFGS-B', bounds=[(-12, 12)] * (k - 1))
    return np.concatenate([[0.0], res.x])


def deviance(n, w, r, k):
    G = 0.0; X2 = 0.0; cells = []
    for i in range(k):
        for j in range(i + 1, k):
            if n[i, j] == 0:
                continue
            p = 1 / (1 + math.exp(-(r[i] - r[j]))); o = w[i, j] / n[i, j]
            for a, e in ((w[i, j], n[i, j] * p), (n[i, j] - w[i, j], n[i, j] * (1 - p))):
                if a > 0:
                    G += 2 * a * math.log(a / e)
            z = (o - p) / math.sqrt(p * (1 - p) / n[i, j])
            X2 += z * z
            cells.append((i, j, o, p, z))
    return G, X2, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--lo', type=int, default=7000)
    ap.add_argument('--hi', type=int, default=7199)
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    k = len(PLAYERS); P = {p: i for i, p in enumerate(PLAYERS)}
    n = np.zeros((k, k)); w = np.zeros((k, k))
    seedarr = {}   # (i, j) i<j -> array of per-seed mean score of i (seed-level unit)
    pairinfo = []
    for (pa, pb), files in SOURCES.items():
        by = load_pair(files, a.lo, a.hi, a.allow_partial)
        i, j = P[pa], P[pb]
        sc = np.array([np.mean([r['score'] for r in v.values()]) for v in by.values()])
        allr = [r for v in by.values() for r in v.values()]
        ng = len(allr); tot = sum(r['score'] for r in allr)
        # store with i<j orientation
        if i < j:
            n[i, j] = n[j, i] = ng; w[i, j] = tot; w[j, i] = ng - tot; seedarr[(i, j)] = sc
        else:
            n[i, j] = n[j, i] = ng; w[j, i] = ng - tot; w[i, j] = tot; seedarr[(j, i)] = 1 - sc
        ends = defaultdict(int)
        for r in allr:
            if r['win_reason'] in ('defcon', 'cuban_missile_crisis', 'held_scoring_card'):
                ends[('player' if r.get('loser') == r['side'] else 'opp') + '_' + r['win_reason']] += 1
        pairinfo.append({'player': pa, 'opponent': pb, 'games': ng, 'seeds': len(by), 'score': tot / ng if ng else float('nan'),
                         'files': [str(f) for f in files], 'immediate_losses': dict(ends),
                         'draws': sum(r['draw'] for r in allr), 'mean_turn': float(np.mean([r['final_turn'] for r in allr])) if allr else None})
    # matrix (row's score vs column), Wilson and seed-bootstrap 95%
    M = np.full((k, k), np.nan); L = np.full((k, k), np.nan); U = np.full((k, k), np.nan)
    BL = np.full((k, k), np.nan); BU = np.full((k, k), np.nan); SE = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if i == j or n[i, j] == 0:
                continue
            M[i, j] = w[i, j] / n[i, j]; L[i, j], U[i, j] = wilson(w[i, j], n[i, j])
            s = seedarr[(min(i, j), max(i, j))]; s = s if i < j else 1 - s
            bs = np.array([s[RNG.integers(0, len(s), len(s))].mean() for _ in range(a.boot)])
            BL[i, j], BU[i, j] = np.percentile(bs, [2.5, 97.5]); SE[i, j] = bs.std(ddof=1)
    have = [(i, j) for i in range(k) for j in range(i + 1, k) if n[i, j] > 0]
    r = fit_bt(n, w, k)
    G, X2, cells = deviance(n, w, r, k)
    df = len(have) - (k - 1)
    pG = 1 - stats.chi2.cdf(G, df) if df > 0 else float('nan')
    X2r = float(sum(((o - p) / SE[i, j]) ** 2 for i, j, o, p, _ in cells if SE[i, j] > 0))
    pXr = 1 - stats.chi2.cdf(X2r, df) if df > 0 else float('nan')
    # parametric bootstrap of G2 (binomial on the fitted BT probabilities; draws ignored)
    Gb = []
    for _ in range(a.boot):
        wb = np.zeros((k, k))
        for i, j in have:
            p = 1 / (1 + math.exp(-(r[i] - r[j])))
            wb[i, j] = RNG.binomial(int(n[i, j]), p); wb[j, i] = n[i, j] - wb[i, j]
        rb = fit_bt(n, wb, k); Gb.append(deviance(n, wb, rb, k)[0])
    pGb = float(np.mean(np.array(Gb) >= G))
    # Elo intervals: resample seeds in each pair
    rbs = []
    for _ in range(a.boot):
        wb = np.zeros((k, k)); nb = np.zeros((k, k))
        for i, j in have:
            s = seedarr[(i, j)]; pick = s[RNG.integers(0, len(s), len(s))]
            nb[i, j] = nb[j, i] = n[i, j]; wb[i, j] = pick.mean() * n[i, j]; wb[j, i] = n[i, j] - wb[i, j]
        rbs.append(fit_bt(nb, wb, k))
    rbs = np.array(rbs); E = 400 / math.log(10)
    elo = r * E; elo_lo, elo_hi = np.percentile(rbs * E, [2.5, 97.5], axis=0)
    order = list(np.argsort(-r))
    # intransitive triples
    sig = lambda i, j: L[i, j] > 0.5   # noqa: E731  i beats j, Wilson interval above 50%
    sigb = lambda i, j: BL[i, j] > 0.5   # noqa: E731
    cyc, cyc_pt, cyc_b = [], [], []
    for x, y, z in itertools.permutations(range(k), 3):
        if x != min(x, y, z):
            continue
        if any(n[p, q] == 0 for p, q in ((x, y), (y, z), (z, x))):
            continue
        if M[x, y] > .5 and M[y, z] > .5 and M[z, x] > .5:
            t = (PLAYERS[x], PLAYERS[y], PLAYERS[z]); cyc_pt.append(t)
            if sig(x, y) and sig(y, z) and sig(z, x):
                cyc.append(t)
            if sigb(x, y) and sigb(y, z) and sigb(z, x):
                cyc_b.append(t)
    # order violations: pairs where the observed winner is the lower-rated player, with the interval excluding 50%
    viol = []
    for i, j in have:
        hi_, lo_ = (i, j) if r[i] > r[j] else (j, i)
        if M[lo_, hi_] > .5:
            viol.append({'lower_rated': PLAYERS[lo_], 'higher_rated': PLAYERS[hi_], 'score_of_lower': M[lo_, hi_],
                         'wilson': (L[lo_, hi_], U[lo_, hi_]), 'significant': bool(L[lo_, hi_] > .5)})
    res = {'players': PLAYERS, 'labels': LABEL, 'seeds': [a.lo, a.hi], 'pairs': pairinfo,
           'matrix': M.tolist(), 'wilson_lo': L.tolist(), 'wilson_hi': U.tolist(), 'boot_lo': BL.tolist(), 'boot_hi': BU.tolist(),
           'boot_se': SE.tolist(), 'games': n.tolist(),
           'bt_r': r.tolist(), 'elo': elo.tolist(), 'elo_lo': elo_lo.tolist(), 'elo_hi': elo_hi.tolist(),
           'G2': G, 'df': df, 'p_G2_chi2': pG, 'p_G2_parametric_boot': pGb, 'X2_binomial': X2,
           'p_X2_binomial': 1 - stats.chi2.cdf(X2, df) if df > 0 else float('nan'), 'X2_seedboot_var': X2r, 'p_X2_seedboot': pXr,
           'cells': [{'row': PLAYERS[i], 'col': PLAYERS[j], 'obs': o, 'pred': p, 'z': z} for i, j, o, p, z in cells],
           'cycles_point': cyc_pt, 'cycles_sig_wilson': cyc, 'cycles_sig_boot': cyc_b, 'order_violations': viol}
    json.dump(res, open(out / 'cross.json', 'w'), indent=1, default=float)
    f1 = lambda x: '-' if x != x else f'{100 * x:.1f}'   # noqa: E731
    md = ['# Cross-play table (auto-generated by analysis/cross_r2.py)', '',
          f'Seeds {a.lo}-{a.hi} x both sides. Cell = score% of the row player against the column player '
          '[Wilson 95%] (n games).', '',
          '| row \\ col | ' + ' | '.join(PLAYERS[c] for c in order) + ' |', '|---' * (k + 1) + '|']
    for i in order:
        cells_ = []
        for j in order:
            cells_.append('-' if i == j else (f'{f1(M[i, j])} [{f1(L[i, j])}, {f1(U[i, j])}] ({int(n[i, j])})' if n[i, j] else 'n/a'))
        md.append(f'| {PLAYERS[i]} | ' + ' | '.join(cells_) + ' |')
    md += ['', '## Bradley-Terry / Elo (SafeGreedy = 0)', '', '| player | description | Elo | 95% (seed bootstrap) | mean score% vs the others |', '|---|---|---|---|---|']
    for i in order:
        ms = np.nanmean([M[i, j] for j in range(k) if j != i])
        md.append(f'| {PLAYERS[i]} | {LABEL[PLAYERS[i]]} | {elo[i]:.0f} | {elo_lo[i]:.0f} .. {elo_hi[i]:.0f} | {f1(ms)} |')
    md += ['', f'Goodness of fit: deviance G2 = {G:.1f} on {df} df, chi2 p = {pG:.3g}, parametric-bootstrap p = {pGb:.3g}; '
           f'Pearson X2 (binomial variances) = {X2:.1f}, p = {res["p_X2_binomial"]:.3g}; Pearson X2 with seed-bootstrap '
           f'variances = {X2r:.1f}, p = {pXr:.3g}.', '',
           '| pair (row vs col) | observed% | BT predicted% | residual (points) | z (binomial) | z (seed-bootstrap se) |', '|---|---|---|---|---|---|']
    for i, j, o, p, z in sorted(cells, key=lambda c: -abs(c[4])):
        md.append(f'| {PLAYERS[i]} vs {PLAYERS[j]} | {f1(o)} | {f1(p)} | {100 * (o - p):+.1f} | {z:+.2f} | {(o - p) / SE[i, j]:+.2f} |')
    md += ['', f'Intransitive triples (A > B > C > A on point estimates): {cyc_pt or "none"}; with every Wilson interval '
           f'above 50%: {cyc or "none"}; with every seed-bootstrap interval above 50%: {cyc_b or "none"}.', '',
           'Pairs won by the lower-rated player: ' + ('; '.join(
               f"{v['lower_rated']} vs {v['higher_rated']} {f1(v['score_of_lower'])}% [{f1(v['wilson'][0])}, {f1(v['wilson'][1])}]"
               f"{' (significant)' if v['significant'] else ''}" for v in viol) or 'none'), '',
           '## Sources', '', '| player | opponent | games | seeds | score% of player | own / opp immediate losses | files |', '|---|---|---|---|---|---|---|']
    for p in pairinfo:
        md.append(f"| {p['player']} | {p['opponent']} | {p['games']} | {p['seeds']} | {f1(p['score'])} | {p['immediate_losses']} | "
                  f"{', '.join(Path(f).relative_to(D).as_posix() for f in p['files'])} |")
    (out / 'cross.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
