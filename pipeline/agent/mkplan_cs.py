"""Common-scale cross-play plans (2026-11-26; design pre-registered in the common-scale pre-registration).

Configurations (5 training seeds each, all played as value_agent2 --prune 10 --k 4 --rules safe, salt a; the
opponent value player salt a/opp, seed + 9999 -- agent/run_games_r1.py defaults):
  equal-data triple : Sm = cs_Smatch, Nmt = r2_Nmatch, Vf = cs_V1fonly        (secondary: V1o = r2_V2only)
  practice family   : S = r1_S, N = r1_N, Np = r2_Nplus, Vx = r2_V2mixf
  anchor            : SG = safe_greedy_static (no seeds)
Orientation: in a pair the configuration earlier in ORDER is the plan's player (salt a, agent seed = game seed).
Seeds: value-vs-value model pair (A_i, B_j) plays game seeds block(j) .. block(j) + m - 1, both sides, with
block(j) = 7000 + 50 * ((j - 1) mod 5) (B's seed index j: 1 -> 7000, 2 -> 7050, 3 -> 7100, 4 -> 7150, 0 -> 7200),
i.e. all 25 model pairs (full 5 x 5 crossing), m seeds each; a pair with smaller m uses the first m seeds of every
block (nested). Model vs SG: seeds 7000-7199 both sides (400 games per model).
Reused (identical settings, seeds, engine-equivalence checked by agent/cs_reuse_check.py):
  S vs SG   = games_r1/b_S_s<i>          N vs SG = games_r1/b_N_s<i>                 (eda03, 7000-7199)
  Np vs N_j = games_r2/sibs/o_Nplus_s<i>_vs<j>, Vx vs N_j = o_V2mixf_s<i>_vs<j>, j = 1..4 (eda03, m = 50, block(j))
Remote pairs (eda01 / eda02): each model-pair group split by seed, first half of every block on eda01, second half on
eda02 (SG pairs 7000-7099 / 7100-7199).

    python agent/mkplan_cs.py --out-dir data/appml_v2/games_cs/plans
"""
from __future__ import annotations

import os
import argparse, json
from pathlib import Path

CK = os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[2] / 'checkpoints'))
D = os.environ.get('APPML_DATA', str(Path(__file__).resolve().parents[2] / 'runs' / 'data'))
CKPT = {'Sm': 'cs_Smatch', 'Nmt': 'r2_Nmatch', 'Vf': 'cs_V1fonly', 'V1o': 'r2_V2only',
        'S': 'r1_S', 'N': 'r1_N', 'Np': 'r2_Nplus', 'Vx': 'r2_V2mixf'}
ORDER = ['Sm', 'Nmt', 'Vf', 'V1o', 'S', 'Np', 'Vx', 'N', 'SG']
# (A, B, m or 'sg', where, reuse) ; where = eda03 section 1/2/3 or 'remote'
PAIRS = [
    # section 1 (priority): equal-data triple internal pairs and vs SG
    ('Sm', 'Nmt', 40, 's1', None), ('Nmt', 'Vf', 40, 's1', None), ('Sm', 'Vf', 40, 's1', None),
    ('Sm', 'SG', 'sg', 's1', None), ('Nmt', 'SG', 'sg', 's1', None), ('Vf', 'SG', 'sg', 's1', None),
    # section 2: practice family internal pairs and vs SG
    ('S', 'N', 40, 's2', None), ('Np', 'Vx', 40, 's2', None),
    ('Np', 'N', 50, 's2', 'sibs'), ('Vx', 'N', 50, 's2', 'sibs'),
    ('Np', 'SG', 'sg', 's2', None), ('Vx', 'SG', 'sg', 's2', None),
    ('S', 'SG', 'sg', 's2', 'r1b'), ('N', 'SG', 'sg', 's2', 'r1b'),
    # section 3: remaining practice pairs and the triple x practice links on eda03
    ('S', 'Np', 20, 's3', None), ('S', 'Vx', 20, 's3', None),
    ('Sm', 'S', 20, 's3', None), ('Nmt', 'S', 20, 's3', None), ('Vf', 'S', 20, 's3', None),
    ('Sm', 'N', 20, 's3', None), ('Nmt', 'N', 20, 's3', None), ('Vf', 'N', 20, 's3', None),
    ('Nmt', 'Vx', 20, 's3', None),
    # remote: the other triple x practice links, and the secondary configuration V1o against everything
    ('Sm', 'Np', 20, 'remote', None), ('Nmt', 'Np', 20, 'remote', None), ('Vf', 'Np', 20, 'remote', None),
    ('Sm', 'Vx', 20, 'remote', None), ('Vf', 'Vx', 20, 'remote', None),
    ('Sm', 'V1o', 10, 'remote', None), ('Nmt', 'V1o', 10, 'remote', None), ('Vf', 'V1o', 10, 'remote', None),
    ('V1o', 'S', 10, 'remote', None), ('V1o', 'Np', 10, 'remote', None), ('V1o', 'Vx', 10, 'remote', None),
    ('V1o', 'N', 10, 'remote', None), ('V1o', 'SG', 'sg', 'remote', None),
]
REUSE_CFG = {'Np': 'Nplus', 'Vx': 'V2mixf', 'S': 'S', 'N': 'N'}


def block(j):
    return 7000 + 50 * ((j - 1) % 5)


def ck(c, i):
    return f'{CK}/{CKPT[c]}_s{i}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    plans = {k: [] for k in ('eda03_s1', 'eda03_s2', 'eda03_s3', 'eda01', 'eda02')}
    manifest = []   # one entry per (model pair, host, seed range): what the analysis reads
    for A, B, m, where, reuse in PAIRS:
        assert ORDER.index(A) < ORDER.index(B), (A, B)
        for i in range(5):
            opps = [None] if B == 'SG' else range(5)
            for j in opps:
                if B == 'SG':
                    name = f'c_{A}{i}__SG'; lo, n = 7000, 200
                    opp, orules = 'safe_greedy_static', None
                else:
                    name = f'c_{A}{i}__{B}{j}'; lo, n = block(j), m
                    opp, orules = 'value:' + ck(B, j), 'safe'
                base = {'value': ck(A, i), 'rules': 'safe', 'opponent': opp}
                if orules:
                    base['opponent_rules'] = orules
                ent = dict(A=A, i=i, B=B, j=j, pair=f'{A}-{B}')
                if reuse == 'r1b':
                    manifest.append(dict(ent, host='eda03', lo=7000, hi=7199, reused=True,
                                         file=f'{D}/games_r1/b_{REUSE_CFG[A]}_s{i}.jsonl'))
                    continue
                if reuse == 'sibs' and j != 0:
                    manifest.append(dict(ent, host='eda03', lo=lo, hi=lo + n - 1, reused=True,
                                         file=f'{D}/games_r2/sibs/o_{REUSE_CFG[A]}_s{i}_vs{j}.jsonl'))
                    continue
                if where != 'remote':
                    plans[f'eda03_{where}'].append(dict(name=name, games=n, seed=lo, **base))
                    manifest.append(dict(ent, host='eda03', lo=lo, hi=lo + n - 1, reused=False,
                                         file=f'{D}/games_cs/{name}.jsonl'))
                else:
                    h = n // 2
                    for host, s0, k in (('eda01', lo, h), ('eda02', lo + h, n - h)):
                        plans[host].append(dict(name=name, games=k, seed=s0, **base))
                        manifest.append(dict(ent, host=host, lo=s0, hi=s0 + k - 1, reused=False,
                                             file=f'{D}/remote_in/{host}/cs_main/{name}.jsonl'))
    for k, p in plans.items():
        json.dump(p, open(out / f'{k}.json', 'w'), indent=1)
        print(f'{k}: {len(p)} groups, {sum(2 * g["games"] for g in p)} games')
    json.dump({'order': ORDER, 'ckpt': CKPT, 'pairs': [list(p) for p in PAIRS], 'entries': manifest},
              open(out / 'manifest.json', 'w'), indent=1)
    by = {}
    for e in manifest:
        by.setdefault(e['pair'], [0, 0])[e['reused']] += 2 * (e['hi'] - e['lo'] + 1)
    print('pair: new / reused games')
    for k, (nw, ru) in by.items():
        print(f'  {k:8s} {nw:5d} {ru:5d}')
    print('total new', sum(v[0] for v in by.values()), 'reused', sum(v[1] for v in by.values()))


if __name__ == '__main__':
    main()
