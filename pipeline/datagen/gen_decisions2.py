"""Sibling (after-state) decision data on the rules-fixed engine: every legal option of a sampled decision, evaluated
exactly as ValueGreedyAgent2 does.

Port of ts-lab/experiments/2026-11-24_appml_data/gen_appml.py to agent/value_agent2.py.

    PY=python   # numpy + torch; run from <repo>/pipeline
    TS_ENV_DIR=../third_party/ts-env $PY datagen/gen_decisions2.py scripted --pool S --seed 3000000 --games 11600 \
        --p 0.02 --value S_s0 --out-dir ../runs/data/decisions/S_train --workers 12
    ... onpolicy --play-value S_s0 --opponent safe_greedy --p-dec 0.015 --p-pos 0.08 ...

Sources: `scripted` = both seats from a players.POOLS pool (S / N / Nm; seat draw and seeds as gen_positions2), every
decision with >= 2 options sampled with probability --p (rng blake2b(salt,'sample',seed)); `onpolicy` = a
ValueGreedyAgent2 seat (--play-value, the evaluator's configuration) vs --opponent, USSR on even seeds; its decisions
with probability --p-dec; with --p-pos also positions (gen_positions2 layout) to `.pos.npz`.

Per sampled decision, for EVERY legal option (no rule, no pruning) and the samples j the agent would use: the
after-state row (featurize after the option and the completer's chain, float32, 3,081), the exact outcome where the
look-ahead ended the game, and the --rules safe continuation verdict (lethal). Models (--value, one or more
common.load_model names) are read on the same rows. A decision after the game is decided raises (assertion).

Arrays per job (`job_<first>.npz`, flat CSR like data/appml; X / X_state float32):
  dec_*  seed, step, turn, ar, side (0 USSR / 1 USA), defcon, vp (USSR-positive), type, n_opt, opt_start, chosen,
         source, seat_ussr, seat_usa (players.POL_INDEX), split (train / val by seed % 10 == 9, or test), y (mover's
         result 1 / 0.5 / 0), legacy_cut (B1/B2 removes something), scoring_cut (corrected B1 removes something),
         n_lethal
  opt_*  dec, key, row_start, n_rows, legacy (allowed by apply_rules_legacy), scoring_ok (allowed by scoring_rule),
         lethal (any sample lethal), safe (what --rules safe allows: scoring_ok & ~lethal, all scoring_ok options if
         none is safe), agent (evaluated by the --rules safe agent with --prune), used_rng, tie, used_hidden (V-chain
         flags of sample 0), s_rng, s_tie, s_hidden, cont_steps (safety continuation of sample 0), exact0,
         v_<i> (option value under model i, = what the agent computes), play (on-policy: value during play, NaN
         elsewhere)
  row_*  opt, exact (NaN if V was read), raw_<i> (model i on the float32 row), lethal (this sample)
  X (rows x 3081 float32), X_state (decisions x 3081 float32: the position before the decision, mover's view)
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_QUIET_OLD', '1')

import argparse, json, random, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tsenv2  # noqa: E402

import numpy as np  # noqa: E402
from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402
import players  # noqa: E402
import value_agent2 as va  # noqa: E402
from features2 import featurize  # noqa: E402

_CFG: dict = {}


def _init(cfg):
    global _CFG
    _CFG = cfg
    import torch
    torch.set_num_threads(1)
    cfg['_models'] = [va.load_value(m) for m in cfg['values']]
    cfg['_ev'] = make_agent(cfg, cfg['_models'][0], 0)
    if cfg['mode'] == 'onpolicy':
        cfg['_play_model'] = va.load_value(cfg['play_value'])


def make_agent(cfg, model, seed):
    return va.ValueGreedyAgent2(model, seed=seed, rules='safe', prune=cfg['prune'], k=cfg['k'], salt=cfg['salt'],
                                completer=cfg['completer'], scorer=cfg['scorer'], mask_opponent=cfg['mask_opponent'])


def agent_sets(ev, game, decision, lethal_by_key):
    """(keys ValueGreedyAgent2.act with --rules safe evaluates, keys it may choose among, static-lethal per legal key):
    the agent's own prepare / eval_plan / choice_pool, fed with the all-option look-ahead verdicts."""
    allowed, ranked, static = ev.prepare(game, decision)
    ev_opts, leth = ev.eval_plan(ranked, static, lambda batch: [lethal_by_key[a.key] for a in batch])
    pool = ev.choice_pool(ev_opts, leth, static, True)
    st_all = {k: v <= ev._lethal for k, v in ev.static_scores(game, decision, list(decision.options)).items()}
    return {a.key for a in ev_opts}, {ev_opts[i].key for i in pool}, st_all


class Buffer:
    def __init__(self):
        self.dec, self.opt, self.rows, self.X, self.Xs = [], [], [], [], []
        self.n_opt = self.n_rows = 0

    def add(self, cfg, game, decision, chosen_key, source, seats, play=None):
        ev = cfg['_ev']; models = cfg['_models']
        options = list(decision.options); keys = [a.key for a in options]
        st = game.state; mover = decision.player
        r = ev.evaluate(game, decision, options, safety=True, keep_rows=True)
        F, owner = r['F'], r['owner']
        raws = [r['raw']] + [np.asarray(m(F), np.float32).reshape(-1) for m in models[1:]]
        rex = r['row_exact']
        vals = []
        for raw in raws:
            v = np.where(np.isnan(rex), raw, rex)
            vals.append(np.array([float(v[owner == i].mean()) for i in range(len(options))]))
        legacy = {a.key for a in (va.apply_rules_legacy(game, decision, options) or options)}
        scoring_ok = {a.key for a in (va.scoring_rule(game, decision, options) or options)}
        lethal = {k: bool(x) for k, x in zip(keys, r['lethal'])}
        agent, choosable, static = agent_sets(ev, game, decision, lethal)
        safe = {k for k in scoring_ok if not lethal[k] and not static[k]} or {k for k in scoring_ok if not lethal[k]} \
            or set(scoring_ok)
        self.dec.append(dict(seed=game.seed, step=len(game.history), turn=st.turn, ar=st.action_round,
                             side=int(mover is Side.USA), defcon=st.defcon, vp=st.vp, type=decision.type.value,
                             n_opt=len(options), opt_start=self.n_opt, chosen=keys.index(chosen_key), source=source,
                             seat_ussr=seats[0], seat_usa=seats[1], legacy_cut=len(legacy) < len(options),
                             scoring_cut=len(scoring_ok) < len(options), n_lethal=int(sum(lethal.values()))))
        self.Xs.append(featurize(game, mover))
        # sample-level lethal: evaluate() keeps only the any-sample verdict; recompute per row from exact == 0 is not
        # enough (the continuation), so store the option verdict on each of its rows
        for i, k in enumerate(keys):
            rows = np.flatnonzero(owner == i)
            fl, sf = r['flags'][i], r['sflags'][i]
            self.opt.append(dict(dec=len(self.dec) - 1, key=k, row_start=self.n_rows + int(rows[0]), n_rows=len(rows),
                                 legacy=k in legacy, scoring_ok=k in scoring_ok, lethal=lethal[k], safe=k in safe,
                                 static_lethal=static[k], agent=k in agent, choosable=k in choosable, used_rng=fl[0], tie=fl[1], used_hidden=fl[2], s_rng=sf[0],
                                 s_tie=sf[1], s_hidden=sf[2], cont_steps=sf[3], exact0=float(rex[rows[0]]),
                                 v=[float(x[i]) for x in vals],
                                 play=np.nan if play is None or k not in play else play[k]))
        self.X.append(F.astype(np.float32))
        self.rows.append((owner + self.n_opt, rex, raws, np.array([lethal[keys[o]] for o in owner])))
        self.n_opt += len(options); self.n_rows += len(owner)

    def arrays(self, y_by_seed, split):
        if not self.dec:
            return None
        D, O = self.dec, self.opt
        out = {}
        for f, dt in [('seed', np.int64), ('step', np.int32), ('turn', np.int16), ('ar', np.int16), ('side', np.int8),
                      ('defcon', np.int8), ('vp', np.int16), ('n_opt', np.int32), ('opt_start', np.int64),
                      ('chosen', np.int32), ('seat_ussr', np.int8), ('seat_usa', np.int8), ('legacy_cut', bool),
                      ('scoring_cut', bool), ('n_lethal', np.int32)]:
            out['dec_' + f] = np.array([d[f] for d in D], dt)
        out['dec_type'] = np.array([d['type'] for d in D]); out['dec_source'] = np.array([d['source'] for d in D])
        out['dec_split'] = np.array(['test' if split == 'test' else ('val' if d['seed'] % 10 == 9 else 'train') for d in D])
        out['dec_y'] = np.array([y_by_seed[d['seed']][d['side']] for d in D], np.float32)
        for f, dt in [('dec', np.int64), ('row_start', np.int64), ('n_rows', np.int8), ('legacy', bool),
                      ('scoring_ok', bool), ('lethal', bool), ('safe', bool), ('static_lethal', bool), ('agent', bool),
                      ('choosable', bool), ('used_rng', bool),
                      ('tie', bool), ('used_hidden', bool), ('s_rng', bool), ('s_tie', bool), ('s_hidden', bool),
                      ('cont_steps', np.int16), ('exact0', np.float32), ('play', np.float64)]:
            out['opt_' + f] = np.array([o[f] for o in O], dt)
        out['opt_key'] = np.array([o['key'] for o in O])
        for i in range(len(O[0]['v'])):
            out[f'opt_v_{i}'] = np.array([o['v'][i] for o in O], np.float64)
        out['row_opt'] = np.concatenate([r[0] for r in self.rows]).astype(np.int64)
        out['row_exact'] = np.concatenate([r[1] for r in self.rows]).astype(np.float32)
        out['row_lethal'] = np.concatenate([r[3] for r in self.rows]).astype(bool)
        for i in range(len(self.rows[0][2])):
            out[f'row_raw_{i}'] = np.concatenate([r[2][i] for r in self.rows]).astype(np.float32)
        out['X'] = np.concatenate(self.X).astype(np.float32)
        out['X_state'] = np.stack(self.Xs).astype(np.float32)
        return out


def play_game(seed, cfg, buf, pos):
    t0 = time.perf_counter()
    if cfg['mode'] == 'scripted':
        rng = random.Random(seed)
        pool = players.POOLS[cfg['pool']]; names = list(pool); w = [pool[n] for n in names]
        pa, pb = rng.choices(names, w)[0], rng.choices(names, w)[0]
        names = (pa, pb)
        agents = {Side.USSR: AGENTS[pa](seed=seed * 7 + 1), Side.USA: AGENTS[pb](seed=seed * 7 + 2)}
        ref = None
    else:
        ref = Side.USSR if seed % 2 == 0 else Side.USA
        agent = make_agent(cfg, cfg['_play_model'], seed)
        agents = {ref: agent, ref.opponent: AGENTS[cfg['opponent']](seed=seed + 9999)}
        names = ('value_greedy', cfg['opponent']) if ref is Side.USSR else (cfg['opponent'], 'value_greedy')
    seats = (players.POL_INDEX[names[0]], players.POL_INDEX[names[1]])
    srng = random.Random(va._h(cfg['salt'], 'sample', seed)); prng = random.Random(va._h(cfg['salt'], 'positions', seed))
    game = Game(seed=seed); step = 0; n_dec = 0
    X, M = pos
    nX0 = len(M)
    while game.decision is not None and step < cfg['max_steps'] and time.perf_counter() - t0 < cfg['max_seconds']:
        va.check_not_over(game)
        d = game.decision
        if cfg['p_pos'] and prng.random() < cfg['p_pos']:
            for side in (Side.USSR, Side.USA):
                X.append(featurize(game, side))
                M.append((seed, step, game.state.turn, int(side is Side.USA), int(d.player is Side.USA), seats[0], seats[1], 0))
        p = cfg['p'] if ref is None else (cfg['p_dec'] if d.player is ref else 0.0)
        sample = len(d.options) >= 2 and p > 0 and srng.random() < p
        r = agents[d.player].act(game, d)
        a = d.resolve(r[0] if isinstance(r, tuple) else r)
        if sample:
            play = agents[d.player].last if ref is not None else None
            buf.add(cfg, game, d, a.key, cfg['mode'], seats, play); n_dec += 1
        game.step(a); step += 1
    aborted = game.decision is not None
    if not aborted and cfg['p_pos']:
        for side in (Side.USSR, Side.USA):
            X.append(featurize(game, side))
            M.append((seed, step, game.state.turn, int(side is Side.USA), -1, seats[0], seats[1], 1))
    elif aborted:
        del X[nX0:]; del M[nX0:]
    w = game.state.winner
    return game, {'seed': seed, 'seats': list(names), 'aborted': aborted, 'steps': step, 'final_turn': game.state.turn,
                  'winner': None if aborted else ('draw' if w is None else w.label),
                  'win_reason': 'aborted' if aborted else (game.state.win_reason.value if game.state.win_reason else 'draw'),
                  'n_dec': n_dec, 'seconds': round(time.perf_counter() - t0, 2), 'history': list(game.history)}


def run_job(job):
    first, n = job
    cfg = _CFG; out = Path(cfg['out_dir'])
    buf = Buffer(); pos = ([], [])
    rows, y = [], {}
    t0 = time.perf_counter()
    for seed in range(first, first + n):
        nd, no, nr = len(buf.dec), buf.n_opt, buf.n_rows
        game, info = play_game(seed, cfg, buf, pos)
        if info['aborted']:
            del buf.dec[nd:]; del buf.opt[no:]; del buf.Xs[nd:]; del buf.X[nd:]; del buf.rows[nd:]
            buf.n_opt, buf.n_rows = no, nr
        y[seed] = (va.outcome(game.state, Side.USSR), va.outcome(game.state, Side.USA))
        rows.append(info)
    stem = out / f'job_{first:07d}'
    arr = buf.arrays(y, cfg['split'])
    if arr is not None:
        np.savez_compressed(str(stem) + '.tmp.npz', **arr); os.replace(str(stem) + '.tmp.npz', str(stem) + '.npz')
    if pos[1]:
        P = dict(X=np.stack(pos[0]).astype(np.float32), meta=np.array(pos[1], np.int32))
        P['y'] = np.array([y[m[0]][m[3]] for m in pos[1]], np.float32)
        np.savez_compressed(str(stem) + '.pos.tmp.npz', **P); os.replace(str(stem) + '.pos.tmp.npz', str(stem) + '.pos.npz')
    with open(str(stem) + '.games.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    info = {'first': first, 'n': n, 'decisions': 0 if arr is None else int(len(arr['dec_seed'])),
            'rows': 0 if arr is None else int(len(arr['X'])), 'positions': len(pos[1]),
            'aborted': sum(r['aborted'] for r in rows), 'seconds': round(time.perf_counter() - t0, 1)}
    Path(str(stem) + '.done').write_text(json.dumps(info))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['scripted', 'onpolicy'])
    ap.add_argument('--pool', default='S', choices=sorted(players.POOLS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--games', type=int, required=True)
    ap.add_argument('--games-per-job', type=int, default=20)
    ap.add_argument('--p', type=float, default=0.02, help='scripted: decision sampling probability')
    ap.add_argument('--p-dec', type=float, default=0.015, help='onpolicy: value-seat decision sampling probability')
    ap.add_argument('--p-pos', type=float, default=0.0, help='position recording probability (both perspectives)')
    ap.add_argument('--value', nargs='+', required=True, help='models read on the rows (first = evaluator model)')
    ap.add_argument('--play-value', default=None, help='onpolicy: the value seat model (default: first --value)')
    ap.add_argument('--opponent', default='safe_greedy_static')
    ap.add_argument('--split', choices=['trainval', 'test'], default='trainval')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--max-seconds', type=float, default=7200)
    ap.add_argument('--resume', action='store_true')
    va.add_agent_args(ap)
    args = ap.parse_args()
    if args.oracle_peek:
        ap.error('--oracle-peek is not allowed for data generation')
    if args.rules != 'safe':
        print('note: rows and all masks are written whatever --rules says; the agent mask is the --rules safe one', file=sys.stderr)
    prov = tsenv2.require()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(mode=args.mode, pool=args.pool, p=args.p, p_dec=args.p_dec, p_pos=args.p_pos, values=args.value,
               play_value=args.play_value or args.value[0], opponent=args.opponent, split=args.split,
               out_dir=str(out), max_steps=args.max_steps, max_seconds=args.max_seconds, prune=args.prune or None,
               k=args.k, salt=args.salt, completer=args.completer, scorer=args.scorer, mask_opponent=args.mask_opponent)
    json.dump({'argv': sys.argv, 'args': vars(args), 'provenance': prov, 'started': time.strftime('%F %T')},
              open(out / 'run.json', 'w'), indent=1, default=str)
    jobs = [(s, min(args.games_per_job, args.seed + args.games - s)) for s in range(args.seed, args.seed + args.games, args.games_per_job)]
    if args.resume:
        jobs = [j for j in jobs if not (out / f'job_{j[0]:07d}.done').exists()]
    print(f'{len(jobs)} jobs, {args.workers} workers', flush=True)
    t0 = time.perf_counter(); tot = {'decisions': 0, 'rows': 0, 'positions': 0, 'aborted': 0}
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, info in enumerate(pool.imap_unordered(run_job, jobs), 1):
            for k in tot:
                tot[k] += info[k]
            print(f'{i}/{len(jobs)} jobs, {(time.perf_counter()-t0)/60:.1f} min, {tot}', flush=True)
    print('DONE', json.dumps(tot), f'{(time.perf_counter()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
