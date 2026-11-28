"""Plans of the final-player rescale (2026-11-27, pre-registered in the final-scale pre-registration section 0).

Every value player -- both sides of every game -- is the final player value_agent_defcon.DefconSafeAgent(trap='soft',
settled=True), --prune 10 --k 4 --rules safe, completer / scorer / mask opponent SafeGreedy (run_games_defcon.py
defaults). The plan's player: salt 'a', agent seed = game seed; the value opponent: salt 'a/opp', seed + 9999;
SafeGreedy seed + 9999. Orientation as the common scale (mkplan_cs.ORDER; a capacity model is always the player).
Seed blocks as mkplan_cs.block: model pair (A_i, B_j) plays game seeds block(j) .. block(j) + m - 1, both sides, full
5 x k crossing; vs SafeGreedy: game seeds 7000 .. 7000 + n - 1, both sides.

Sizes (every cell at least the original scale's; the original-scale value in brackets):
  scale key pairs (7)      m = 50        [40 / 40 / 40 / 40 / 40 / 50 / 50]
  scale other pairs (21)   m = 20        [20 for 14 pairs, 10 for the 7 pairs with self-play (light)]
  scale vs SafeGreedy      200 seeds     [200]
  capacity vs N            m = 50        [20 Cb / 20 Rr / 30 M64 / 30 M32]
  capacity vs Np           m = 20        [20 / 10 / 10 / 10]
  capacity vs Vx, Nmt, S   m = 10        [10]
  capacity vs SafeGreedy   Cb 200, others 100 seeds   [same]

Output: <out>/final.json (one group per model pair; run with agent/run_games_defcon_cap.py), <out>/manifest.json
(entries in the analyze_cs layout: A, i, B, j, pair, host, lo, hi, file; plus section).

    python analysis/final_scale/mkplan_final.py --out <data>/final_scale/plans
"""
from __future__ import annotations

import os
import argparse, json, sys
from pathlib import Path

H = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(H / 'agent'))
import mkplan_cs as P  # noqa: E402

D = os.environ.get('APPML_DATA', str(Path(__file__).resolve().parents[3] / 'runs' / 'data'))
OUT_GAMES = f'{D}/final_scale/games'
NEW = {'Cb': ('cap_best', 5), 'Rr': ('cap_res1024x4', 3), 'M64': ('cap_mlp64x2', 1), 'M32': ('cap_mlp32x2', 1)}
KEY = [('Sm', 'Nmt'), ('Nmt', 'Vf'), ('Sm', 'Vf'), ('S', 'N'), ('Np', 'Vx'), ('Np', 'N'), ('Vx', 'N')]
M_KEY, M_OTHER, SG_SEEDS = 50, 20, 200
CAP_SG = {'Cb': 200, 'Rr': 100, 'M64': 100, 'M32': 100}
CAP_PAIRS = [(c, b, m) for c in NEW for b, m in (('N', 50), ('Np', 20), ('Vx', 10), ('Nmt', 10), ('S', 10))]
TRAP = 'soft'


def ckpt(c, i):
    return f'{P.CK}/{NEW[c][0]}_s{i}' if c in NEW else P.ck(c, i)


def nseeds(c):
    return NEW[c][1] if c in NEW else 5


def group(A, i, B, j, lo, n, section):
    if B == 'SG':
        name = f'f_{A}{i}__SG'
        g = {'name': name, 'value': ckpt(A, i), 'k': 4, 'seeds': list(range(lo, lo + n)), 'rules': 'safe',
             'settled': True, 'trap': TRAP, 'opponent': 'safe_greedy_static'}
    else:
        name = f'f_{A}{i}__{B}{j}'
        g = {'name': name, 'value': ckpt(A, i), 'k': 4, 'seeds': list(range(lo, lo + n)), 'rules': 'safe',
             'settled': True, 'trap': TRAP, 'opponent': 'value:' + ckpt(B, j), 'opponent_rules': 'safe',
             'opponent_k': 4, 'opponent_settled': True, 'opponent_trap': TRAP}
    ent = dict(A=A, i=i, B=B, j=j, pair=f'{A}-{B}', host='eda03', lo=lo, hi=lo + n - 1, reused=False,
               section=section, file=f'{OUT_GAMES}/{name}.jsonl')
    return g, ent


def build():
    plan, man = [], []
    vcfg = [c for c in P.ORDER if c != 'SG']
    pairs = []
    for x in range(len(vcfg)):
        for y in range(x + 1, len(vcfg)):
            A, B = vcfg[x], vcfg[y]
            key = (A, B) in KEY or (B, A) in KEY
            if (B, A) in KEY:
                A, B = B, A
            pairs.append((A, B, M_KEY if key else M_OTHER, 'key' if key else 'other'))
    for c in vcfg:
        pairs.append((c, 'SG', SG_SEEDS, 'sg'))
    for A, B, m in CAP_PAIRS:
        pairs.append((A, B, m, 'cap'))
    for c in NEW:
        pairs.append((c, 'SG', CAP_SG[c], 'cap_sg'))
    for A, B, m, sec in pairs:
        for i in range(nseeds(A)):
            for j in ([None] if B == 'SG' else range(nseeds(B))):
                lo = 7000 if B == 'SG' else P.block(j)
                g, e = group(A, i, B, j, lo, m, sec)
                plan.append(g); man.append(e)
    return plan, man, pairs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plan, man, pairs = build()
    json.dump(plan, open(out / 'final.json', 'w'), indent=1)
    json.dump({'pairs': [list(p) for p in pairs], 'new': NEW, 'entries': man}, open(out / 'manifest.json', 'w'), indent=1)
    by = {}
    for e in man:
        by.setdefault(e['section'], 0); by[e['section']] += 2 * (e['hi'] - e['lo'] + 1)
    print(f'{len(plan)} groups, {sum(2 * len(g["seeds"]) for g in plan)} games; by section {by}')
    for A, B, m, sec in pairs:
        n = sum(2 * (e['hi'] - e['lo'] + 1) for e in man if e['pair'] == f'{A}-{B}')
        print(f'  {A}-{B:4s} m={m:3d} {sec:6s} {n:5d}')


if __name__ == '__main__':
    main()
