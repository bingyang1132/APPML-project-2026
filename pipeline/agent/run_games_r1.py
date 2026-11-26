"""Round-1 batch runner: many (model, rules, opponent) groups in ONE worker pool, same per-game logic as
value_agent2.one_game (agent seed = game seed, opponent seed = seed + 9999, salt 'a'; value opponent salt 'a/opp').

Additions over value_agent2's runner (nothing in value_agent2 is changed):
  * per-game exceptions are caught: the row gets 'error' + traceback, the (seed, side, history) repro is written to
    <out_dir>/errors.jsonl, and the run continues (an errored game is not counted in any statistic);
  * who ended the game: 'last_mover' (side of the last decision before the end), 'last_dtype', 'last_action',
    'final_phasing'; 'self_end' = the agent lost with an immediate-loss reason (defcon / cuban_missile_crisis /
    held_scoring_card; the engine assigns these to the responsible player: phasing player / holder),
    'self_end_own_move' = and the agent made the last move, 'opp_self_end' = the opponent lost that way;
  * models are loaded lazily per worker and cached (all groups share the pool);
  * --resume per group file.

    python agent/run_games_r1.py --plan plan.json --workers 124 --out-dir <dir> [--resume]
plan.json: [{"name": "a_S_s0", "value": "<ckpt dir>", "rules": "none", "opponent": "safe_greedy_static",
             "opponent_rules": "safe", "games": 200, "seed": 7000}, ...]  (jobs are queued in plan order)
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, json, sys, time, traceback  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tsenv2  # noqa: E402

from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402
import value_agent2 as va  # noqa: E402

SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')
_MODELS: dict = {}
_CFG: dict = {}


def _init(cfg):
    global _CFG
    _CFG = cfg
    import torch
    torch.set_num_threads(1)


def _model(path):
    if path not in _MODELS:
        _MODELS[path] = va.load_value(path)
    return _MODELS[path]


def _agent(g, value, seed, rules, salt):
    c = _CFG
    return va.ValueGreedyAgent2(_model(value), seed=seed, completer=c['completer'], scorer=c['scorer'], rules=rules,
                                prune=c['prune'], k=c['k'], salt=salt, mask_opponent=c['mask_opponent'])


def one_game(job):
    gi, seed, side_label = job
    g = _CFG['plan'][gi]; c = _CFG
    me = Side.from_label(side_label)
    t0 = time.perf_counter()
    game = None; n = 0; last = (None, None, None)
    notes, dec = [], []
    try:
        agent = _agent(g, g['value'], seed, g['rules'], c['salt'])
        if g['opponent'].startswith('value:'):
            opp = _agent(g, g['opponent'][6:], seed + 9999, g.get('opponent_rules', 'none'), c['salt'] + '/opp')
        else:
            opp = AGENTS[g['opponent']](seed=seed + 9999)
        agents = {me: agent, me.opponent: opp}
        game = Game(seed=seed)
        while game.decision is not None and n < c['max_steps'] and time.perf_counter() - t0 < c['max_seconds']:
            va.check_not_over(game)
            d = game.decision
            r = agents[d.player].act(game, d)
            act, note = (r if isinstance(r, tuple) else (r, None))
            if d.player is me and note:
                m = va._VRE.search(note)
                if m:
                    notes.append([n, float(m.group(1)), float(m.group(2)), len(d.options)])
                li = getattr(agent, 'last_info', None)
                if li:
                    dec.append([n, d.type.value, game.state.turn, game.state.defcon, li['n_legal'], li['n_allowed'],
                                li['n_eval'], li['n_lethal'], li['n_static'], int(li['all_lethal'])])
            last = (d.player.label, d.type.value, getattr(act, 'key', str(act)))
            game.step(act); n += 1
    except Exception as e:  # noqa: BLE001
        row = {'group': g['name'], 'seed': seed, 'side': side_label, 'error': f'{type(e).__name__}: {e}',
               'steps': n, 'seconds': round(time.perf_counter() - t0, 1)}
        log = {'group': g['name'], 'seed': seed, 'side': side_label, 'error': row['error'],
               'traceback': traceback.format_exc(), 'history': list(game.history) if game is not None else None,
               'last': last}
        return row, log
    aborted = game.decision is not None
    w = game.state.winner
    winner = None if aborted else ('draw' if w is None else w.label)
    reason = 'aborted' if aborted else (game.state.win_reason.value if game.state.win_reason else 'draw')
    loser = None if (aborted or w is None) else w.opponent.label
    # rule attribution: DEFCON 1 / CMC lose for the phasing player, a held scoring card for its holder (even when
    # the opponent made the last move, e.g. a coup granted by the loser's own card play)
    self_end = bool(loser == side_label and reason in SELF)
    opp_self_end = bool(loser is not None and loser != side_label and reason in SELF)
    ph = getattr(game.state, 'phasing_player', None)
    row = {'group': g['name'], 'seed': seed, 'side': side_label, 'winner': winner, 'win_reason': reason,
           'final_turn': game.state.turn, 'final_vp': game.state.vp, 'final_defcon': game.state.defcon,
           'steps': n, 'won': winner == side_label, 'draw': winner == 'draw', 'aborted': aborted,
           'score': None if aborted else va.outcome(game.state, me), 'seconds': round(time.perf_counter() - t0, 1),
           'last_mover': last[0], 'last_dtype': last[1], 'last_action': last[2], 'loser': loser,
           'self_end': self_end, 'opp_self_end': opp_self_end, 'self_end_own_move': bool(self_end and last[0] == side_label),
           'final_phasing': getattr(ph, 'label', None)}
    log = {'group': g['name'], 'seed': seed, 'side': side_label, 'history': list(game.history), 'value_notes': notes,
           'dec': dec}
    return row, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--interleave', action='store_true',
                    help='queue seed-major across groups (seed i of every group before seed i+1), so a run stopped '
                         'early leaves every group with the same seeds (round 2)')
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--max-seconds', type=float, default=3600)
    ap.add_argument('--prune', type=int, default=10)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--salt', default='a')
    ap.add_argument('--completer', default='safe_greedy_static')
    ap.add_argument('--scorer', default='safe_greedy_static')
    ap.add_argument('--mask-opponent', default='safe_greedy_static')
    args = ap.parse_args()
    prov = tsenv2.require()
    plan = json.load(open(args.plan))
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for g in plan:
        va.load_value(g['value'])  # fail fast
        if g['opponent'].startswith('value:'):
            va.load_value(g['opponent'][6:])
        elif g['opponent'] not in AGENTS:
            raise SystemExit(f"unknown opponent {g['opponent']}")
    cfg = dict(plan=plan, prune=args.prune or None, k=args.k, salt=args.salt, completer=args.completer,
               scorer=args.scorer, mask_opponent=args.mask_opponent, max_steps=args.max_steps,
               max_seconds=args.max_seconds)
    jobs, files, logs = [], {}, {}
    for gi, g in enumerate(plan):
        f = out / f"{g['name']}.jsonl"
        done = set()
        if args.resume and f.exists():
            done = {(r['seed'], r['side']) for r in map(json.loads, open(f)) if 'error' not in r}
        (out / f"{g['name']}.jsonl.run.json").write_text(json.dumps(
            {'argv': sys.argv, 'group': g, 'cfg': {k: v for k, v in cfg.items() if k != 'plan'}, 'provenance': prov,
             'start': time.strftime('%F %T')}, indent=1, default=str))
        if args.resume and f.exists():  # drop error rows (they are retried)
            keep = [l for l in open(f) if l.strip() and 'error' not in json.loads(l)]
            f.write_text(''.join(keep))
        files[g['name']] = open(f, 'a' if args.resume else 'w')
        logs[g['name']] = open(out / f"{g['name']}.log.jsonl", 'a' if args.resume else 'w')
        jobs += [(gi, g['seed'] + i, s) for i in range(g['games']) for s in ('USSR', 'USA')
                 if (g['seed'] + i, s) not in done]
    if args.interleave:
        jobs.sort(key=lambda j: (j[1] - plan[j[0]]['seed'], j[0], j[2]))
    print(f'{len(jobs)} games to play in {len(plan)} groups, {args.workers} workers', flush=True)
    err = open(out / 'errors.jsonl', 'a')
    left = {g['name']: sum(1 for j in jobs if j[0] == gi) for gi, g in enumerate(plan)}
    t0 = time.perf_counter()
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, (r, l) in enumerate(pool.imap_unordered(one_game, jobs), 1):
            name = r['group']
            files[name].write(json.dumps(r) + '\n'); files[name].flush()
            if 'error' in r:
                err.write(json.dumps(l) + '\n'); err.flush()
                print(f"  ERROR {name} seed {r['seed']} {r['side']}: {r['error']}", flush=True)
            else:
                logs[name].write(json.dumps(l) + '\n'); logs[name].flush()
            left[name] -= 1
            if left[name] == 0:
                print(f'  GROUP DONE {name} at {(time.perf_counter()-t0)/60:.1f} min', flush=True)
            if i % 100 == 0:
                print(f'  {i}/{len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min', flush=True)
    print(f'DONE {len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
