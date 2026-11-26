"""Head-to-head runner for the search player (and any other seat), many groups in one worker pool, resumable.

    PY=python   # numpy + torch; run from <repo>/pipeline
    TS_ENV_DIR=../third_party/ts-env $PY search/run_search.py --plan plan.json --out-dir <dir> --workers 32 [--resume] [--interleave]

plan.json: [{"name": "s_n6m4k4_vs_vsafe", "games": 50, "seed": 7000,
             "player":   {"kind": "search", "leaf": "r1_N_s0", "n_me": 6, "m_opp": 4, "k": 4, "depth": 2},
             "opponent": {"kind": "value", "value": "r1_N_s0", "rules": "safe"}}, ...]
Seat specs: kind 'search' (SearchAgent kwargs; leaf = model name / 'linear'), kind 'value' (ValueGreedyAgent2:
value, rules, prune 10, k 4), kind 'agent' (AGENTS[name]). Seeds as in agent/run_games_r1.py: the player has seed =
game seed and salt 'a'; the opponent seed + 9999 and salt 'a/opp' -- so a value opponent is the same player that
played round 1. Each seed is played once per side ('side' = the player's side).

Row fields: those of run_games_r1.py (winner, win_reason, self_end / opp_self_end, last mover, ...) plus the think
time of each seat (p_seconds / o_seconds, CPU-bound, single-threaded) and the player's search totals.
Log rows: history + per-decision stats of the player [step, dtype, turn, defcon, mode, n_eval, samples, clones,
leaves, seconds, best value, 12-hex digest of all evaluated option values] (the last two since 2026-11-25 23:15).
Rows also carry `engine` (short commit of the imported ts-env) since then; rows without it were played on dd93090.
--resume keeps the previous run.json as `<group>.jsonl.run.json.prev_<time>`. --only <json> plays just the listed
[group, seed, side] games (engine audits: search/audit_compare.py).
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, json, sys, time, traceback  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_agent as sa  # noqa: E402  (imports tsenv2 first)
import tsenv2  # noqa: E402

from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402
import value_agent2 as va  # noqa: E402

SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')
_LEAVES: dict = {}
_CFG: dict = {}


def _init(cfg):
    global _CFG
    _CFG = cfg
    import torch
    torch.set_num_threads(1)


def _leaf(spec):
    if spec not in _LEAVES:
        _LEAVES[spec] = sa.make_leaf(spec)
    return _LEAVES[spec]


def make_seat(spec, seed, salt):
    spec = dict(spec); kind = spec.pop('kind')
    if kind == 'search':
        leaf = spec.pop('leaf')
        if spec.get('opp_model', 'min') != 'min':   # 'policy': search_policy_opp.PolicyOppSearchAgent (diagnostic)
            try:
                import search_policy_opp as spo
            except ImportError:
                raise SystemExit("opp_model 'policy' (sweep setting D, a diagnostic) needs search/search_policy_opp.py, "
                                 'which is not part of this repository')
            return spo.PolicyOppSearchAgent(_leaf(leaf), seed=seed, salt=salt, **spec)
        spec.pop('opp_model', None)
        return sa.SearchAgent(_leaf(leaf), seed=seed, salt=salt, **spec)
    if kind == 'value':
        v = spec.pop('value')
        return va.ValueGreedyAgent2(_leaf(v).model, seed=seed, salt=salt, **spec)
    if kind == 'agent':
        return AGENTS[spec['name']](seed=seed)
    raise ValueError(kind)


def _vdigest(last):
    """12-hex digest of every evaluated option's value (key, repr(float)), for bit-exact engine audits."""
    import hashlib
    return hashlib.blake2b(repr(sorted((k, repr(v)) for k, v in last.items())).encode(), digest_size=6).hexdigest() \
        if last else None


def one_game(job):
    gi, seed, side_label = job
    g = _CFG['plan'][gi]
    me = Side.from_label(side_label)
    t0 = time.perf_counter()
    game = None; n = 0; last = (None, None, None)
    dec = []; think = {me: 0.0, me.opponent: 0.0}
    tot = {'clones': 0, 'leaves': 0, 'search_dec': 0, 'search_s': 0.0}
    try:
        agent = make_seat(g['player'], seed, 'a')
        opp = make_seat(g['opponent'], seed + 9999, 'a/opp')
        agents = {me: agent, me.opponent: opp}
        game = Game(seed=seed)
        while game.decision is not None and n < _CFG['max_steps'] and time.perf_counter() - t0 < _CFG['max_seconds']:
            va.check_not_over(game)
            d = game.decision
            ta = time.perf_counter()
            r = agents[d.player].act(game, d)
            think[d.player] += time.perf_counter() - ta
            act, note = (r if isinstance(r, tuple) else (r, None))
            if d.player is me:
                li = getattr(agent, 'last_info', None)
                if li and 'mode' in li:
                    lv = getattr(agent, 'last', None) or {}
                    dec.append([n, d.type.value, game.state.turn, game.state.defcon, li['mode'], li.get('n_eval'),
                                li.get('samples'), li.get('clones'), li.get('leaves'), round(li['seconds'], 3),
                                max(lv.values()) if lv else None, _vdigest(lv)])
                    if li['mode'].startswith('search'):
                        tot['clones'] += li['clones']; tot['leaves'] += li['leaves']
                        tot['search_dec'] += 1; tot['search_s'] += li['seconds']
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
           'p_seconds': round(think[me], 1), 'o_seconds': round(think[me.opponent], 1),
           'last_mover': last[0], 'last_dtype': last[1], 'last_action': last[2], 'loser': loser,
           'self_end': self_end, 'opp_self_end': opp_self_end,
           'self_end_own_move': bool(self_end and last[0] == side_label),
           'final_phasing': getattr(ph, 'label', None), 'engine': _CFG.get('engine'), **{f'p_{k}': (round(v, 1) if isinstance(v, float) else v)
                                                            for k, v in tot.items()}}
    log = {'group': g['name'], 'seed': seed, 'side': side_label, 'history': list(game.history), 'dec': dec}
    return row, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--interleave', action='store_true', help='seed-major queue across groups')
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--max-seconds', type=float, default=4 * 3600)
    ap.add_argument('--only', help='JSON [[group, seed, side], ...]: play only these games (engine audits)')
    args = ap.parse_args()
    prov = tsenv2.require()
    plan = json.load(open(args.plan))
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for g in plan:  # fail fast
        for k in ('player', 'opponent'):
            s = g[k]
            if s['kind'] in ('search', 'value'):
                _leaf(s.get('leaf') or s.get('value'))
            elif s['name'] not in AGENTS:
                raise SystemExit(f"unknown agent {s['name']}")
    cfg = dict(plan=plan, max_steps=args.max_steps, max_seconds=args.max_seconds, engine=prov['engine_commit'][:7])
    only = None
    if args.only:   # audit reruns: [[group, seed, side], ...]
        only = {(gn, int(s), sd) for gn, s, sd in json.load(open(args.only))}
    stamp = time.strftime('%F_%H%M%S')
    jobs, files, logs = [], {}, {}
    for gi, g in enumerate(plan):
        gdir = Path(g['out_dir']) if g.get('out_dir') else out   # optional per-group directory
        gdir.mkdir(parents=True, exist_ok=True)
        f = gdir / f"{g['name']}.jsonl"
        done = set()
        if args.resume and f.exists():
            keep = [l for l in open(f) if l.strip() and 'error' not in json.loads(l)]
            f.write_text(''.join(keep))
            done = {(r['seed'], r['side']) for r in map(json.loads, keep)}
        rj = gdir / f"{g['name']}.jsonl.run.json"
        if args.resume and rj.exists():   # keep the provenance of earlier (possibly other-engine) segments
            rj.rename(rj.with_name(rj.name + f'.prev_{stamp}'))
        rj.write_text(json.dumps(
            {'argv': sys.argv, 'group': g, 'cfg': {k: v for k, v in cfg.items() if k != 'plan'}, 'provenance': prov,
             'search_agent_sha256': tsenv2.sha256(Path(sa.__file__)),
             'search_policy_opp_sha256': tsenv2.sha256(Path(sa.__file__).with_name('search_policy_opp.py')),
             'run_search_sha256': tsenv2.sha256(Path(__file__).resolve()), 'start': time.strftime('%F %T')},
            indent=1, default=str))
        files[g['name']] = open(f, 'a' if args.resume else 'w')
        logs[g['name']] = open(gdir / f"{g['name']}.log.jsonl", 'a' if args.resume else 'w')
        jobs += [(gi, g['seed'] + i, s) for i in range(g['games']) for s in ('USSR', 'USA')
                 if (g['seed'] + i, s) not in done and (only is None or (g['name'], g['seed'] + i, s) in only)]
    if args.interleave:   # seed-major across groups; a group's optional "priority" (default 0, lower first) goes first
        jobs.sort(key=lambda j: (plan[j[0]].get('priority', 0), j[1] - plan[j[0]]['seed'], j[0], j[2]))
    print(f'{len(jobs)} games to play in {len(plan)} groups, {args.workers} workers', flush=True)
    err = open(out / 'errors.jsonl', 'a')
    left = {g['name']: sum(1 for j in jobs if j[0] == gi) for gi, g in enumerate(plan)}
    t0 = time.perf_counter()
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(cfg,), maxtasksperchild=20) as pool:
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
            if i % 10 == 0:
                print(f'  {i}/{len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min', flush=True)
    print(f'DONE {len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
