"""Seed-paired score differences between run_search.py groups played on the same seeds (and the same sides).

    python search/paired.py A.jsonl B.jsonl [C.jsonl ...] [--boot 10000]   # every pair: first - second, ...

Only (seed, side) games present in both groups are used. A seed's difference = mean over its common sides of
score(first) - score(second); the 95% interval resamples seeds (bootstrap). Also: discordant games (one won, the
other lost on the same seed and side) and an exact sign test over those.
"""
from __future__ import annotations

import argparse, itertools, json, math, random
from collections import defaultdict
from pathlib import Path


def load(f):
    return {(r['seed'], r['side']): r['score'] for r in map(json.loads, open(f))
            if 'error' not in r and not r.get('aborted') and r.get('score') is not None}


def paired(a, b, B=10000, seed=0):
    common = sorted(set(a) & set(b))
    by = defaultdict(list)
    for k in common:
        by[k[0]].append(a[k] - b[k])
    seeds = sorted(by)
    d = [sum(v) / len(v) for v in (by[s] for s in seeds)]
    n = len(d)
    if not n:
        return {'games': 0}
    rng = random.Random(seed)
    m = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    wins_a = sum(a[k] > b[k] for k in common); wins_b = sum(a[k] < b[k] for k in common)
    nd = wins_a + wins_b
    p = min(1.0, 2 * sum(math.comb(nd, i) for i in range(0, min(wins_a, wins_b) + 1)) / 2 ** nd) if nd else 1.0
    return {'games': len(common), 'seeds': n, 'mean_a': sum(a[k] for k in common) / len(common),
            'mean_b': sum(b[k] for k in common) / len(common), 'diff': sum(d) / n,
            'ci': (m[int(.025 * B)], m[int(.975 * B) - 1]), 'a_better_games': wins_a, 'b_better_games': wins_b,
            'sign_p': p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--json')
    x = ap.parse_args()
    G = {Path(f).name.replace('.jsonl', ''): load(f) for f in x.files}
    res = {}
    for (na, a), (nb, b) in itertools.combinations(G.items(), 2):
        r = paired(a, b, x.boot); res[f'{na} - {nb}'] = r
        if r['games']:
            print(f"{na} - {nb}: {r['games']} games / {r['seeds']} seeds, {r['mean_a']:.3f} vs {r['mean_b']:.3f}, "
                  f"diff {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}], discordant {r['a_better_games']}:"
                  f"{r['b_better_games']} (sign p {r['sign_p']:.3f})")
    if x.json:
        Path(x.json).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
