"""Explain the first divergent decision of re-played games: option values on THIS machine at that decision.

    python remote/diag_divergence.py --compare-json cmp.json --plan plan.json --out diag_<host>.json [--workers 4]
           [--prune 10 --k 4 ...  (runner settings, default = run_games_r1 defaults)]

For each divergence listed by compare_games.py --json, the game is replayed with the same agents as
agent/run_games_r1.py one_game (same seeds / salts / settings) up to the divergent step (the moves before it are the
same on both machines, and each replayed move is checked against the recorded history), then the mover's agent is
asked once more at that decision with its full state, and its option values (ValueGreedyAgent2.last), the chosen
action, and the tie set (values within 1e-9 of the best) are recorded. Run it on the main server (eda03) and on the node, then
--merge the two outputs to see the per-option value differences.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse, json, socket, sys  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import node_run  # noqa: E402,F401  (sys.path and engine setup, as on a node)
import run_games_r1 as r1  # noqa: E402


def job(args):
    cfg, d = args
    r1._init(cfg)
    from twilight import Game, Side
    g = next(x for x in cfg['plan'] if x['name'] == d['group'])
    seed, side = d['seed'], d['side']
    me = Side.from_label(side)
    agent = r1._agent(g, g['value'], seed, g['rules'], cfg['salt'])
    if g['opponent'].startswith('value:'):
        opp = r1._agent(g, g['opponent'][6:], seed + 9999, g.get('opponent_rules', 'none'), cfg['salt'] + '/opp')
    else:
        opp = r1.AGENTS[g['opponent']](seed=seed + 9999)
    agents = {me: agent, me.opponent: opp}
    game = Game(seed=seed)
    hist = d['history_prefix']
    for n in range(d['first_step'] + 1):
        dec = game.decision
        r = agents[dec.player].act(game, dec)
        act = r[0] if isinstance(r, tuple) else r
        if n < d['first_step']:
            if act.key != hist[n]:
                return {**{k: d[k] for k in ('group', 'seed', 'side', 'first_step')}, 'error': f'replay differs at {n}'}
            game.step(act)
            continue
        ag = agents[dec.player]
        vals = getattr(ag, 'last', None) or {}
        best = max(vals.values()) if vals else None
        return {**{k: d[k] for k in ('group', 'seed', 'side', 'first_step')}, 'host': socket.gethostname(),
                'mover': dec.player.label, 'dtype': dec.type.value, 'chosen': act.key, 'values': vals,
                'tied': [k for k, v in vals.items() if best is not None and v >= best - 1e-9],
                'mover_kind': type(ag).__name__}


def merge(a, b):
    A = {(x['group'], x['seed'], x['side']): x for x in json.load(open(a))}
    B = {(x['group'], x['seed'], x['side']): x for x in json.load(open(b))}
    for k in sorted(A):
        if k not in B:
            continue
        x, y = A[k], B[k]
        if 'error' in x or 'error' in y:
            print(k, x.get('error'), y.get('error')); continue
        vx, vy = x['values'], y['values']
        top = sorted(vx, key=lambda o: -vx[o])[:3]
        gap = (vx[top[0]] - vx[top[1]]) if len(top) > 1 else None
        diffs = {o: vy.get(o, float('nan')) - vx[o] for o in top}
        print(f"{k[0]} {k[1]} {k[2]} step {x['first_step']} {x['mover']} {x['dtype']} ({x['mover_kind']}): "
              f"{x['host']} chose {x['chosen']!r} tied {len(x['tied'])}, {y['host']} chose {y['chosen']!r} tied {len(y['tied'])}; "
              f"top-2 gap on {x['host']} {gap:.3g}; value diffs {', '.join(f'{o}: {d:+.3g}' for o, d in diffs.items())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--compare-json')
    ap.add_argument('--plan')
    ap.add_argument('--out')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--prune', type=int, default=10)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--salt', default='a')
    ap.add_argument('--merge', nargs=2)
    a = ap.parse_args()
    if a.merge:
        return merge(*a.merge)
    plan = json.load(open(a.plan))
    cfg = dict(plan=plan, prune=a.prune or None, k=a.k, salt=a.salt, completer='safe_greedy_static',
               scorer='safe_greedy_static', mask_opponent='safe_greedy_static', max_steps=3000, max_seconds=3600)
    cmp = json.load(open(a.compare_json))
    divs = [d for rep in cmp.values() for d in rep['divergences']]
    jobs = [(cfg, d) for d in divs]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        res = pool.map(job, jobs)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in res:
        print(r.get('group'), r.get('seed'), r.get('side'), r.get('chosen'), r.get('tied'), r.get('error', ''))


if __name__ == '__main__':
    main()
