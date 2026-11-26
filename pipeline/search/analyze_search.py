"""Summaries of run_search.py groups (and round-1 baseline groups for comparison).

    python search/analyze_search.py <dir or group .jsonl> ... [--json out.json] [--boot 10000]

Per group: games, wins (draws count as non-wins) with Wilson 95% interval, mean score (win 1 / draw 0.5) with a
seed-paired bootstrap 95% interval (resampling seeds; a seed's score = mean over its two sides), win-rate bootstrap
interval (same resampling), P(score <= 0.5) under the bootstrap, by side, immediate-loss counts (self_end: lost by
DEFCON / Cuban Missile Crisis / held scoring card; opp_self_end), ending distribution, mean final turn, think time per
game of each seat (CPU seconds, single-threaded) and the player's search totals.
"""
from __future__ import annotations

import argparse, json, math, random, statistics
from collections import Counter, defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot(rows, B=10000, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[r['seed']].append(r)
    seeds = sorted(by)
    sc = [statistics.fmean(x['score'] for x in by[s]) for s in seeds]
    wr = [statistics.fmean(float(x['won']) for x in by[s]) for s in seeds]
    rng = random.Random(seed); n = len(seeds)
    ms, mw = [], []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        ms.append(sum(sc[i] for i in idx) / n); mw.append(sum(wr[i] for i in idx) / n)
    ms.sort(); mw.sort()
    q = lambda v, a: v[min(len(v) - 1, int(a * len(v)))]
    return {'seeds': n, 'score_ci': (q(ms, .025), q(ms, .975)), 'win_ci': (q(mw, .025), q(mw, .975)),
            'p_score_le_half': sum(m <= 0.5 for m in ms) / B}


def summarize(rows, B=10000):
    rows = [r for r in rows if 'error' not in r and not r.get('aborted')]
    n = len(rows)
    if not n:
        return {'n': 0}
    w = sum(r['won'] for r in rows); lo, hi = wilson(w, n)
    out = {'n': n, 'wins': w, 'draws': sum(r['draw'] for r in rows), 'win_rate': w / n, 'wilson': (lo, hi),
           'score': statistics.fmean(r['score'] for r in rows),
           'by_side': {s: {'n': len(x), 'win_rate': sum(r['won'] for r in x) / len(x)}
                       for s in ('USSR', 'USA') if (x := [r for r in rows if r['side'] == s])},
           'self_end': sum(r.get('self_end', False) for r in rows),
           'self_end_own_move': sum(r.get('self_end_own_move', False) for r in rows),
           'opp_self_end': sum(r.get('opp_self_end', False) for r in rows),
           'endings': dict(Counter(r['win_reason'] for r in rows).most_common()),
           'endings_lost': dict(Counter(r['win_reason'] for r in rows if r.get('loser') == r['side']).most_common()),
           'mean_final_turn': statistics.fmean(r['final_turn'] for r in rows),
           'game_seconds': statistics.fmean(r['seconds'] for r in rows)}
    if 'p_seconds' in rows[0]:
        out['p_seconds'] = statistics.fmean(r['p_seconds'] for r in rows)
        out['o_seconds'] = statistics.fmean(r['o_seconds'] for r in rows)
        sd = sum(r.get('p_search_dec', 0) for r in rows)
        out['search_dec_per_game'] = sd / n
        out['search_s_per_dec'] = (sum(r.get('p_search_s', 0) for r in rows) / sd) if sd else None
        out['clones_per_dec'] = (sum(r.get('p_clones', 0) for r in rows) / sd) if sd else None
        out['leaves_per_dec'] = (sum(r.get('p_leaves', 0) for r in rows) / sd) if sd else None
    out.update(boot(rows, B))
    return out


def load(paths):
    groups = {}
    for p in map(Path, paths):
        files = sorted(p.glob('*.jsonl')) if p.is_dir() else [p]
        for f in files:
            if f.name.endswith('.log.jsonl') or f.name == 'errors.jsonl':
                continue
            rows = [json.loads(l) for l in open(f) if l.strip()]
            if rows:
                groups[f.stem] = rows
    return groups


def fmt(name, s):
    if not s.get('n'):
        return f'{name}: no games'
    t = (f"{name:<34} n={s['n']:>3} win {s['win_rate']:.1%} [{s['wilson'][0]:.1%}, {s['wilson'][1]:.1%}] "
         f"score {s['score']:.3f} boot[{s['score_ci'][0]:.3f}, {s['score_ci'][1]:.3f}] "
         f"USSR {s['by_side'].get('USSR', {}).get('win_rate', float('nan')):.0%} "
         f"USA {s['by_side'].get('USA', {}).get('win_rate', float('nan')):.0%} | self_end {s['self_end']} "
         f"opp_self_end {s['opp_self_end']} | turn {s['mean_final_turn']:.2f}")
    if 'p_seconds' in s:
        t += f" | p {s['p_seconds']:.0f}s o {s['o_seconds']:.0f}s/game"
        if s.get('search_s_per_dec'):
            t += f", {s['search_dec_per_game']:.0f} searches x {s['search_s_per_dec']:.1f}s, {s['clones_per_dec']:.0f} clones"
    else:
        t += f" | {s['game_seconds']:.0f}s/game"
    return t + f"\n{'':<34} endings {s['endings']}; lost by {s['endings_lost']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--json')
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()
    res = {}
    for name, rows in load(a.paths).items():
        res[name] = summarize(rows, a.boot)
        print(fmt(name, res[name]))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
