"""Game runner of the DEFCON-trap fix check (2026-11-27, the trap-mask study).

Copy of agent/run_games_settled.py (same per-game logic, seeds, salts, row and log fields, seed-major queue,
--resume) with one addition: a group may set 'trap' for the tested player ('off' | 'diag' | 'hard' | 'soft') and
'opponent_trap' for a value opponent; such a player is value_agent_defcon.DefconSafeAgent(trap=..., settled=...), which with trap='off' is
SettledValueAgent unchanged. Without 'trap' the group runs exactly as in run_games_settled.py. Rows also get
'trap_decisions' / 'trap_changed' (decisions where some evaluated option was trapped / where the trap tiers changed
the choice) and the log gets 'trap_log'.

    python agent/run_games_defcon.py --plan plan.json --out-dir <dir> --workers 110 [--resume]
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
from ensemble_player import EnsembleValue  # noqa: E402
from value_agent_settled import SettledValueAgent  # noqa: E402
from value_agent_defcon import DefconSafeAgent  # noqa: E402

SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')
_MODELS: dict = {}
_CFG: dict = {}
_PROV: dict = {}


def _init(cfg):
    global _CFG
    _CFG = cfg
    import torch
    torch.set_num_threads(1)


def _model(value):
    key = tuple(value) if isinstance(value, list) else value
    if key not in _MODELS:
        _MODELS[key] = EnsembleValue(value) if isinstance(value, list) else va.load_value(value)
    return _MODELS[key]


def _agent(value, seed, rules, salt, k, settled=False, trap=None):
    c = _CFG
    kw = dict(seed=seed, completer=c['completer'], scorer=c['scorer'], rules=rules, prune=c['prune'], k=k, salt=salt,
              mask_opponent=c['mask_opponent'])
    if trap is not None:
        return DefconSafeAgent(_model(value), trap=trap, settled=bool(settled), **kw)
    return SettledValueAgent(_model(value), settled=bool(settled), **kw)


def one_game(job):
    gi, seed, side_label = job
    g = _CFG['plan'][gi]; c = _CFG
    me = Side.from_label(side_label)
    t0 = time.perf_counter(); c0 = time.process_time()
    game = None; n = 0; last = (None, None, None)
    notes, dec = [], []
    try:
        agent = _agent(g['value'], seed, g['rules'], c['salt'], g['k'], g.get('settled', False), g.get('trap'))
        if g['opponent'].startswith('value:'):
            opp = _agent(g['opponent'][6:], seed + 9999, g.get('opponent_rules', 'none'), c['salt'] + '/opp',
                         g.get('opponent_k', 4), g.get('opponent_settled', False), g.get('opponent_trap'))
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
    self_end = bool(loser == side_label and reason in SELF)
    opp_self_end = bool(loser is not None and loser != side_label and reason in SELF)
    ph = getattr(game.state, 'phasing_player', None)
    row = {'group': g['name'], 'seed': seed, 'side': side_label, 'winner': winner, 'win_reason': reason,
           'final_turn': game.state.turn, 'final_vp': game.state.vp, 'final_defcon': game.state.defcon,
           'steps': n, 'won': winner == side_label, 'draw': winner == 'draw', 'aborted': aborted,
           'score': None if aborted else va.outcome(game.state, me), 'seconds': round(time.perf_counter() - t0, 1),
           'last_mover': last[0], 'last_dtype': last[1], 'last_action': last[2], 'loser': loser,
           'self_end': self_end, 'opp_self_end': opp_self_end, 'self_end_own_move': bool(self_end and last[0] == side_label),
           'final_phasing': getattr(ph, 'label', None), 'cpu_seconds': round(time.process_time() - c0, 2),
           'settled_reads': agent.n_settled_reads, 'reads': agent.n_reads,
           'trap_decisions': getattr(agent, 'n_trap_decisions', None), 'trap_changed': getattr(agent, 'n_trap_changed', None)}
    log = {'group': g['name'], 'seed': seed, 'side': side_label, 'history': list(game.history), 'value_notes': notes,
           'dec': dec, 'trap_log': getattr(agent, 'trap_log', None)}
    return row, log


def make_cfg(plan, prune=10, salt='a', max_steps=3000, max_seconds=3600):
    return dict(plan=plan, prune=prune or None, salt=salt, completer='safe_greedy_static', scorer='safe_greedy_static',
                mask_opponent='safe_greedy_static', max_steps=max_steps, max_seconds=max_seconds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--max-tasks-per-child', type=int, default=20)
    args = ap.parse_args()
    prov = tsenv2.require()
    plan = json.load(open(args.plan))
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for g in plan:  # fail fast
        _model(g['value'])
        if g['opponent'].startswith('value:'):
            _model(g['opponent'][6:])
        elif g['opponent'] not in AGENTS:
            raise SystemExit(f"unknown opponent {g['opponent']}")
    _MODELS.clear()
    cfg = make_cfg(plan)
    jobs, files, logs = [], {}, {}
    for gi, g in enumerate(plan):
        f = out / f"{g['name']}.jsonl"
        done = set()
        if args.resume and f.exists():
            keep = [l for l in open(f) if l.strip() and 'error' not in json.loads(l)]
            f.write_text(''.join(keep))
            done = {(r['seed'], r['side']) for r in map(json.loads, keep)}
        (out / f"{g['name']}.jsonl.run.json").write_text(json.dumps(
            {'argv': sys.argv, 'group': g, 'cfg': {k: v for k, v in cfg.items() if k != 'plan'}, 'provenance': prov,
             'runner': 'agent/run_games_defcon.py', 'runner_sha256': tsenv2.sha256(Path(__file__)),
             'value_agent_defcon_sha256': tsenv2.sha256(Path(__file__).with_name('value_agent_defcon.py')),
             'defcon_trap_sha256': tsenv2.sha256(Path(__file__).with_name('defcon_trap.py')),
             'ensemble_player_sha256': tsenv2.sha256(Path(__file__).with_name('ensemble_player.py')),
             'value_agent_settled_sha256': tsenv2.sha256(Path(__file__).with_name('value_agent_settled.py')),
             'value_agent2_sha256': tsenv2.sha256(Path(__file__).with_name('value_agent2.py')),
             'start': time.strftime('%F %T')}, indent=1, default=str))
        files[gi] = open(f, 'a' if args.resume else 'w')
        logs[gi] = open(out / f"{g['name']}.log.jsonl", 'a' if args.resume else 'w')
        jobs += [(gi, s, sd) for s in g['seeds'] for sd in ('USSR', 'USA') if (s, sd) not in done]
    jobs.sort(key=lambda j: (j[1], j[0], j[2]))
    print(f'{len(jobs)} games to play in {len(plan)} groups, {args.workers} workers', flush=True)
    err = open(out / 'errors.jsonl', 'a')
    t0 = time.perf_counter()
    commit = prov['engine_commit'][:7]
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(cfg,),
                                      maxtasksperchild=args.max_tasks_per_child) as pool:
        for i, (r, l) in enumerate(pool.imap_unordered(one_game, jobs), 1):
            gi = next(k for k, g in enumerate(plan) if g['name'] == r['group'])
            r['engine_commit'] = commit
            files[gi].write(json.dumps(r) + '\n'); files[gi].flush()
            if 'error' in r:
                err.write(json.dumps(l) + '\n'); err.flush()
                print(f"  ERROR {r['group']} seed {r['seed']} {r['side']}: {r['error']}", flush=True)
            else:
                logs[gi].write(json.dumps(l) + '\n'); logs[gi].flush()
            if i % 100 == 0:
                print(f'  {time.strftime("%F %T")} {i}/{len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min', flush=True)
    print(f'DONE {len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
