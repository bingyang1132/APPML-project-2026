"""Question B(1) games: score of each training-length variant vs pool Nm full on the final-scale capacity cells, side by
side with the four capacity models' games on the same cells (final_scale/games/f_<X><i>__N<j>.jsonl). Score -> Elo
difference by the logistic; 95% intervals: game-seed bootstrap (common seed weights for every model, 2,000 draws),
and for multi-seed groups also the two-level version (training seeds resampled within the group).

    python b1_analyze.py --out <dir>
"""
from __future__ import annotations

import os

import argparse, glob, json, math
from pathlib import Path

import numpy as np

D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
GROUPS = {'小网络 3 轮（128×2，3 轮，5 种子）': ('final', ['Cb0', 'Cb1', 'Cb2', 'Cb3', 'Cb4']),
          'MLP 64×2（3 轮）': ('final', ['M640']), 'MLP 32×2（3 轮）': ('final', ['M320']),
          '残差 1024×4（3 轮，3 种子）': ('final', ['Rr0', 'Rr1', 'Rr2']),
          '512×2 1 轮（3 种子）': ('why', ['E512a', 'E512b', 'E512c']),
          '128×2 6 轮': ('why', ['E128x6']), '2048×2 1 轮 dropout 0.5': ('why', ['E2048']),
          '2048×2 1 轮 dropout 0.5（3 种子，事后补 2 个）': ('mix', ['why:E2048', 'whyb:E2048b', 'whyb:E2048c']),
          '512×2 3 轮（池 Nm 孪生，事后对照）': ('whyb', ['Twin512'])}


def load(src, name):
    rows = []
    if src == 'mix':
        src, name = name.split(':')
    sub = {'why': 'games', 'whyb': 'games_b'}.get(src)
    for j in range(5):
        f = (D / 'final_scale' / 'games' / f'f_{name}__N{j}.jsonl') if src == 'final' else \
            (D / 'why_deeper' / 'b1_games' / sub / f'w_{name}__N{j}.jsonl')
        if not f.exists():
            continue
        for l in open(f):
            r = json.loads(l)
            if r.get('score') is None or r.get('aborted') or 'error' in r:
                continue
            rows.append((r['seed'], r['side'], float(r['score'])))
    return rows


def elo(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 400 * math.log10(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    seeds = np.arange(7000, 7250)
    W = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=a.boot).astype(float)  # [B, 250]
    res = {}
    data = {}
    for g, (src, names) in GROUPS.items():
        per = {}
        for n in names:
            rows = load(src, n)
            S = np.zeros(250); C = np.zeros(250)
            for s, _, sc in rows:
                S[s - 7000] += sc; C[s - 7000] += 1
            per[n] = (S, C, len(rows))
        data[g] = per
        Ssum = sum(v[0] for v in per.values()); Csum = sum(v[1] for v in per.values())
        if Csum.sum() == 0:
            continue
        p = Ssum.sum() / Csum.sum()
        bt = (W @ Ssum) / (W @ Csum)
        e_bt = np.array([elo(x) for x in bt])
        ent = {'games': int(Csum.sum()), 'score': float(p), 'elo': elo(p), 'lo': float(np.percentile(e_bt, 2.5)),
               'hi': float(np.percentile(e_bt, 97.5)), 'per_model': {n: {'games': v[2], 'score': float(v[0].sum() / max(v[1].sum(), 1)),
                                                                         'elo': elo(v[0].sum() / max(v[1].sum(), 1))} for n, v in per.items()}}
        if len(names) > 1:   # two-level: resample training seeds within the group, then game seeds
            e2 = []
            for b in range(a.boot):
                pick = rng.integers(0, len(names), len(names))
                Ss = sum(per[names[i]][0] for i in pick); Cs = sum(per[names[i]][1] for i in pick)
                e2.append(elo((W[b] @ Ss) / (W[b] @ Cs)))
            ent['lo2'], ent['hi2'] = float(np.percentile(e2, 2.5)), float(np.percentile(e2, 97.5))
        res[g] = ent
    # paired: 512x2 1 epoch minus small net 3 epochs (common seed weights)
    def grp_elo(g, w):
        Ss = sum(v[0] for v in data[g].values()); Cs = sum(v[1] for v in data[g].values())
        return elo((w @ Ss) / (w @ Cs))
    pairs = {}
    for g1, g2 in [('512×2 1 轮（3 种子）', '小网络 3 轮（128×2，3 轮，5 种子）'), ('512×2 1 轮（3 种子）', 'MLP 64×2（3 轮）'),
                   ('128×2 6 轮', '小网络 3 轮（128×2，3 轮，5 种子）'), ('2048×2 1 轮 dropout 0.5', '小网络 3 轮（128×2，3 轮，5 种子）'),
                   ('2048×2 1 轮 dropout 0.5（3 种子，事后补 2 个）', '小网络 3 轮（128×2，3 轮，5 种子）'),
                   ('2048×2 1 轮 dropout 0.5（3 种子，事后补 2 个）', '512×2 1 轮（3 种子）')]:
        if g1 in res and g2 in res:
            pt = res[g1]['elo'] - res[g2]['elo']
            bt = [grp_elo(g1, W[b]) - grp_elo(g2, W[b]) for b in range(a.boot)]
            pairs[f'{g1} − {g2}'] = {'pt': pt, 'lo': float(np.percentile(bt, 2.5)), 'hi': float(np.percentile(bt, 97.5))}
    res['_pairs'] = pairs
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / 'b1_games.json', 'w'), indent=1, ensure_ascii=False)
    L = ['| 模型 | 局数 | 对池 Nm 全量得分 | Elo 差（对局种子 95%） | 两层 95%（多种子） | 逐模型 Elo |', '|---|---|---|---|---|---|']
    for g, e in res.items():
        if g.startswith('_'):
            continue
        two = f"[{e['lo2']:+.0f}, {e['hi2']:+.0f}]" if 'lo2' in e else '—'
        pm = ' / '.join(f"{v['elo']:+.0f}" for v in e['per_model'].values())
        L.append(f"| {g} | {e['games']} | {e['score']:.3f} | {e['elo']:+.0f} [{e['lo']:+.0f}, {e['hi']:+.0f}] | {two} | {pm} |")
    L.append('\n| 配对差（同一组对局种子权重） | Elo 差 [95%] |'); L.append('|---|---|')
    for k, v in pairs.items():
        L.append(f"| {k} | {v['pt']:+.0f} [{v['lo']:+.0f}, {v['hi']:+.0f}] |")
    open(out / 'b1_games.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
