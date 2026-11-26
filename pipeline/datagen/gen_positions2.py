"""(position, outcome) pairs for V from games of a scripted opponent pool, or of a value-greedy v2 seat (on-policy).

Port of ts-eval oracle/gen_positions.py (release 6d8d17b) to the rules-fixed engine. Unchanged: seat draw
(random.Random(seed).choices twice, USSR then USA, pool weights), agent seeds (seed*7+1 USSR, seed*7+2 USA), each
decision state recorded with probability --p from the same rng (both perspectives), the terminal state always (both
perspectives), meta layout (seed, step, turn, perspective 0 USSR / 1 USA, to_move (-1 terminal), seat USSR, seat USA,
is_terminal), y = result for the perspective side (1 / 0.5 / 0). Changed: X is float32 (never float16), written per
job (`pos_<first seed>.npz`, np.savez_compressed by default), seat columns use players.POL_INDEX, a decision after the
game is decided raises (the old filter became an assertion), aborted games (step cap) are dropped and counted.

    PY=python   # numpy + torch; run from <repo>/pipeline
    TS_ENV_DIR=../third_party/ts-env $PY datagen/gen_positions2.py --pool S --seed 200000 --games 100000 \
        --p 0.04 --workers 12 --out-dir ../runs/data/positions/S
    ... --pool onpolicy --value <model> --opponent safe_greedy ...   # value-greedy v2 seat vs an AGENTS opponent

Pools (agent/players.py POOLS): S = round-1b mixture (greedy .40, eps10 .25, eps30 .20, safe_random .15, exactly the
2026-10-04 round-1b generator); N = the same with greedy -> safe_greedy, eps -> SafeGreedy-eps (random part
unrestricted; SafeGreedy = safe_greedy_static); Nm = N with the random part (eps moves, safe_random seat) restricted by SafeGreedy's safety judgement.
onpolicy: the value seat is USSR on even seeds, USA on odd (seat index 4), opponent seeded seed + 9999.
selfplay (round 2): --value plays both seats; --mix Vm = Nm's seat draw and weights with the value player as the base
(value_greedy .40, v_eps10_m .25, v_eps30_m .20, safe_random_m .15; seat indices 4, 15, 16, 10), --mix pure = value
on both seats; agent seeds as the scripted pools, value salt <--salt>/<side>.

Each job also writes `pos_<first>.games.jsonl` (seats, result, win reason, the loser's seat, steps, CPU seconds,
history) and `pos_<first>.done`; --resume skips finished jobs. `run.json` holds argv + provenance.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse, json, random, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tsenv2  # noqa: E402

import numpy as np  # noqa: E402
from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402
import players  # noqa: E402
from features2 import featurize, DIM  # noqa: E402
from value_agent2 import check_not_over, outcome  # noqa: E402

_CFG: dict = {}


#: round 2 (2026-11-25): self-play of a value-greedy v2 player with the Nm exploration convention (same seat weights;
#: eps moves and the random seat restricted by SafeGreedy's safety judgement, players.MaskedSafeRandom);
#: --mix pure = both seats the value player
SELFPLAY_MIX = {
    'Vm': {'value_greedy': 0.40, 'v_eps10_m': 0.25, 'v_eps30_m': 0.20, 'safe_random_m': 0.15},
    'pure': {'value_greedy': 1.0},
}


class ValueEps:
    """players.EpsAgent with a value-greedy v2 base: with probability eps a decision is answered by MaskedSafeRandom
    (SafeGreedy-safe options, judge safe_greedy_static), otherwise by the value player; coin random.Random(seed),
    base seed seed + 1, random part seed + 2 (EpsAgent's seeding)."""

    def __init__(self, make_value, seed: int, eps: float):
        self.rng = random.Random(seed)
        self.eps = eps
        self.base = make_value(seed + 1) if eps < 1 else None
        self.safe = players.MaskedSafeRandom(seed=seed + 2)

    def act(self, game, decision):
        if self.eps >= 1 or self.rng.random() < self.eps:
            return self.safe.act(game, decision)
        r = self.base.act(game, decision)
        return r[0] if isinstance(r, tuple) else r


def _selfplay_agent(name, seed, side, cfg):
    import value_agent2 as va

    def make_value(s):
        return va.ValueGreedyAgent2(cfg['_model'], seed=s, rules=cfg['rules'], prune=cfg['prune'], k=cfg['k'],
                                    salt=f"{cfg['salt']}/{side.label}", completer=cfg['completer'],
                                    scorer=cfg['scorer'], mask_opponent=cfg['mask_opponent'])
    eps = {'value_greedy': 0.0, 'v_eps10_m': 0.10, 'v_eps30_m': 0.30, 'safe_random_m': 1.0}[name]
    if eps == 0.0:
        return make_value(seed)
    return ValueEps(make_value, seed, eps)


def _init(cfg):
    global _CFG
    _CFG = cfg
    if cfg['pool'] in ('onpolicy', 'selfplay'):
        import torch
        torch.set_num_threads(1)
        import value_agent2 as va
        cfg['_model'] = va.load_value(cfg['value'])


def seat_agents(seed, cfg):
    rng = random.Random(seed)
    if cfg['pool'] == 'onpolicy':
        import value_agent2 as va
        ref = Side.USSR if seed % 2 == 0 else Side.USA
        v = va.ValueGreedyAgent2(cfg['_model'], seed=seed, rules=cfg['rules'], prune=cfg['prune'], k=cfg['k'],
                                 salt=cfg['salt'], completer=cfg['completer'], scorer=cfg['scorer'],
                                 mask_opponent=cfg['mask_opponent'])
        agents = {ref: v, ref.opponent: AGENTS[cfg['opponent']](seed=seed + 9999)}
        names = ('value_greedy', cfg['opponent']) if ref is Side.USSR else (cfg['opponent'], 'value_greedy')
        return rng, names, agents
    pool = SELFPLAY_MIX[cfg['mix']] if cfg['pool'] == 'selfplay' else players.POOLS[cfg['pool']]
    names = list(pool); w = [pool[n] for n in names]
    pa, pb = rng.choices(names, w)[0], rng.choices(names, w)[0]
    if cfg['pool'] == 'selfplay':
        return rng, (pa, pb), {Side.USSR: _selfplay_agent(pa, seed * 7 + 1, Side.USSR, cfg),
                               Side.USA: _selfplay_agent(pb, seed * 7 + 2, Side.USA, cfg)}
    return rng, (pa, pb), {Side.USSR: AGENTS[pa](seed=seed * 7 + 1), Side.USA: AGENTS[pb](seed=seed * 7 + 2)}


def play(seed, cfg):
    t0 = time.perf_counter(); c0 = time.process_time()
    rng, names, agents = seat_agents(seed, cfg)
    pi = (players.POL_INDEX[names[0]], players.POL_INDEX[names[1]])
    game = Game(seed=seed); step = 0
    X, meta = [], []
    while game.decision is not None and step < cfg['max_steps']:
        check_not_over(game)
        d = game.decision
        if rng.random() < cfg['p']:
            for side in (Side.USSR, Side.USA):
                X.append(featurize(game, side))
                meta.append((seed, step, game.state.turn, int(side is Side.USA), int(d.player is Side.USA), pi[0], pi[1], 0))
        r = agents[d.player].act(game, d)
        game.step(r[0] if isinstance(r, tuple) else r); step += 1
    st = game.state
    aborted = game.decision is not None
    w = st.winner
    info = {'seed': seed, 'seats': list(names), 'aborted': aborted, 'steps': step, 'final_turn': st.turn,
            'final_vp': st.vp, 'final_defcon': st.defcon,
            'winner': None if aborted else ('draw' if w is None else w.label),
            'win_reason': 'aborted' if aborted else (st.win_reason.value if st.win_reason else 'draw'),
            'loser_seat': None if (aborted or w is None) else names[int(w.opponent)],
            'seconds': round(time.perf_counter() - t0, 3), 'cpu': round(time.process_time() - c0, 3)}
    if aborted:
        return np.zeros((0, DIM), np.float32), np.zeros(0, np.float32), np.zeros((0, 8), np.int32), info, game
    for side in (Side.USSR, Side.USA):
        X.append(featurize(game, side))
        meta.append((seed, step, st.turn, int(side is Side.USA), -1, pi[0], pi[1], 1))
    y = np.array([outcome(st, Side.USA if m[3] else Side.USSR) for m in meta], np.float32)
    info['positions'] = len(meta)
    return np.stack(X).astype(np.float32), y, np.array(meta, np.int32), info, game


def run_job(job):
    first, n = job
    cfg = _CFG; out = Path(cfg['out_dir'])
    Xs, ys, Ms, rows = [], [], [], []
    t0 = time.perf_counter()
    for seed in range(first, first + n):
        X, y, M, info, game = play(seed, cfg)
        Xs.append(X); ys.append(y); Ms.append(M)
        if cfg['history']:
            info['history'] = list(game.history)
        rows.append(info)
    stem = out / f'pos_{first:07d}'
    X = np.concatenate(Xs); y = np.concatenate(ys); M = np.concatenate(Ms)
    save = np.savez_compressed if cfg['compress'] else np.savez
    save(str(stem) + '.tmp.npz', X=X, y=y, meta=M); os.replace(str(stem) + '.tmp.npz', str(stem) + '.npz')
    with open(str(stem) + '.games.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    info = {'first': first, 'n': n, 'positions': int(len(y)), 'aborted': sum(r['aborted'] for r in rows),
            'cpu': round(sum(r['cpu'] for r in rows), 2), 'seconds': round(time.perf_counter() - t0, 1),
            'bytes': os.path.getsize(str(stem) + '.npz')}
    Path(str(stem) + '.done').write_text(json.dumps(info))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True, choices=sorted(players.POOLS) + ['onpolicy', 'selfplay'])
    ap.add_argument('--mix', default='Vm', choices=sorted(SELFPLAY_MIX), help='selfplay: seat mixture')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--games', type=int, required=True)
    ap.add_argument('--p', type=float, default=0.04)
    ap.add_argument('--games-per-job', type=int, default=200)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--no-compress', action='store_true')
    ap.add_argument('--no-history', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--value', default=None, help='onpolicy: common.load_model name / path')
    ap.add_argument('--opponent', default='safe_greedy_static', help='onpolicy: AGENTS name')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
    from value_agent2 import add_agent_args
    add_agent_args(ap)
    args = ap.parse_args()
    if args.pool in ('onpolicy', 'selfplay') and not args.value:
        ap.error('--pool onpolicy / selfplay needs --value')
    prov = tsenv2.require()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(pool=args.pool, p=args.p, out_dir=str(out), max_steps=args.max_steps, compress=not args.no_compress,
               history=not args.no_history, value=args.value, opponent=args.opponent, rules=args.rules,
               prune=args.prune or None, k=args.k, salt=args.salt, completer=args.completer, scorer=args.scorer,
               mask_opponent=args.mask_opponent, mix=args.mix)
    if args.oracle_peek:
        ap.error('--oracle-peek is not allowed for data generation')
    json.dump({'argv': sys.argv, 'args': vars(args),
               'pool': SELFPLAY_MIX[args.mix] if args.pool == 'selfplay' else players.POOLS.get(args.pool), 'provenance': prov,
               'started': time.strftime('%F %T')},
              open(out / ('run.json' if not (out / 'run.json').exists() else f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"), 'w'),
              indent=1, default=str)  # a restart / second range keeps the first run.json
    jobs = [(s, min(args.games_per_job, args.seed + args.games - s)) for s in range(args.seed, args.seed + args.games, args.games_per_job)]
    if args.resume:
        jobs = [j for j in jobs if not (out / f'pos_{j[0]:07d}.done').exists()]
    print(f'{len(jobs)} jobs, {args.workers} workers, pool {args.pool}', flush=True)
    t0 = time.perf_counter(); tot = {'positions': 0, 'aborted': 0, 'cpu': 0.0, 'bytes': 0, 'games': 0}
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, info in enumerate(pool.imap_unordered(run_job, jobs), 1):
            for k in ('positions', 'aborted', 'cpu', 'bytes'):
                tot[k] += info[k]
            tot['games'] += info['n']
            print(f'{i}/{len(jobs)} jobs, {(time.perf_counter()-t0)/60:.1f} min, {tot}', flush=True)
    print('DONE', json.dumps(tot), f'{(time.perf_counter()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
