"""Acceptance check for the playout truth (pre-registered 0.2): 10 decision points, stratified by decision type, drawn at
random (seed 2026) among those whose truth top-2 gap > 2 x paired SE. Prints the situation, every candidate's playout
value +- SE, and the choices of the pool-Nm ensemble, the small-net ensemble and the strong-ensemble reference.

    TS_ENV_DIR=<repo>/third_party/ts-env python eyeball.py --tm <truth_metrics.npz> --out <txt>
"""
from __future__ import annotations

import os

import argparse, glob, pickle, random, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout_lib as RL  # noqa: E402
from twilight import Side  # noqa: E402

REPLAY = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'replay'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    z = np.load(a.tm)
    models = [str(m) for m in z['models']]; ix = {}; [ix.setdefault(m, i) for i, m in enumerate(models)]
    VT = {r['idx']: r for r in pickle.load(open(Path(a.tm).with_suffix('.VT.pkl'), 'rb')) if 'T' in r}
    ok = z['has'] & (z['gap'] > 2 * z['gap_se'])
    rng = random.Random(2026)
    types = sorted(set(z['dtype'][ok]))
    by = {t: [int(i) for i, o, d in zip(z['idx'], ok, z['dtype']) if o and d == t] for t in types}
    order = sorted(types, key=lambda t: -len(by[t]))
    pick = []
    while len(pick) < 10 and any(by[t] for t in order):
        for t in order:
            if len(pick) < 10 and by[t]:
                i = rng.choice(by[t]); by[t].remove(i); pick.append(i)
    recs = {}
    for ci, f in enumerate(sorted(glob.glob(str(REPLAY / 'chunk_*.pkl')))):
        want = [i for i in pick if i // 500 == ci]
        if want:
            L = pickle.load(open(f, 'rb'))
            for i in want:
                recs[i] = L[i % 500]
    H = RL.load_hists([(r['group'], r['seed'], r['side']) for r in recs.values()])
    N = [ix[f'r1_N_s{i}'] for i in range(5)]; C = [ix[f'cap_best_s{i}'] for i in range(5)]
    out = []
    for i in pick:
        d = recs[i]; r = VT[i]
        g = RL.base_game(d['seed'], H[(d['group'], d['seed'], d['side'])], d['step'])
        st = g.state; me = Side.from_label(d['side']); dec = g.decision
        pool = list(d['pool']); keys = [d['keys'][p] for p in pool]
        T = r['T']; se = r['se']; V = r['V']
        vn = V[N].mean(0); vc = V[C].mean(0)
        out.append(f"=== 决策 {i}  {d['dtype']}  {d['side']}  第 {st.turn} 回合 AR {st.action_round}  DEFCON {st.defcon}  VP {st.vp:+d}（+ = 苏联领先）  "
                   f"太空 {getattr(st, 'space', '?')}  军事行动 {getattr(st, 'milops', '?')}")
        out.append(f"手牌（{me.label}）：{sorted(st.hands[me])}")
        out.append(f"提示：{dec.prompt}  上下文：{ {k: v for k, v in dec.context.items() if k in ('card', 'ops', 'remaining', 'event', 'source')} }")
        o = np.argsort(-T)
        for j in o:
            tags = []
            if j == int(np.argmax(vn)): tags.append('池Nm集成选')
            if j == int(np.argmax(vc)): tags.append('小网络集成选')
            if keys[j] == d['chosen']: tags.append('实际走的')
            out.append(f"  {keys[j]:40s} 真实 {T[j]:.3f} ± {se[j]:.3f}   池Nm读数 {vn[j]:.3f}  小网络读数 {vc[j]:.3f}  {' '.join(tags)}")
        out.append(f"  前两名之差 {z['gap'][list(z['idx']).index(i)]:.3f}，配对标准误 {z['gap_se'][list(z['idx']).index(i)]:.3f}\n")
    open(a.out, 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
