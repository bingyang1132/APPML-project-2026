"""Consistency gate for gen_decisions2.py / gen_positions2.py output, in fresh processes (nothing shared with the
generator). Port of ts-lab/experiments/2026-11-24_appml_data/check_replay.py.

    PY=python   # numpy + torch; run from <repo>/pipeline
    TS_ENV_DIR=../third_party/ts-env $PY datagen/check_replay2.py decisions --dir <shards> --frac 1 --workers 12 --out <json>
    TS_ENV_DIR=... $PY datagen/check_replay2.py positions --dir <shards> --frac 1 --workers 12 --out <json>

decisions: rebuild the position from (seed, stored history[:step]) on $TS_ENV_DIR, re-run the all-option evaluation
with the generation configuration (run.json) and compare bit for bit: option keys, chosen key (= history[step]),
every after-state row (float32), the raw value of every model on every row, the option values, the masks (legacy,
scoring_ok, lethal, safe, agent) and the pre-decision state row; for on-policy decisions also the values the value
seat computed during the game (opt_play) against opt_v_0 on the options it evaluated (max |diff|; equal up to the
last float32 bit, the batch shapes differ) and that the chosen option is in its argmax.
positions: replay every game once and compare each stored row with featurize(perspective) bit for bit, the label
with the game result, and the step / turn / to_move metadata.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_QUIET_OLD', '1')

import argparse, glob, json, random, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_decisions2 as GD  # noqa: E402  (tsenv2 first)
import numpy as np  # noqa: E402
from twilight import Game, Side  # noqa: E402
import value_agent2 as va  # noqa: E402
from features2 import featurize  # noqa: E402

_CFG = None


def _init(cfg):
    global _CFG
    _CFG = cfg
    if cfg.get('values'):
        GD._init(cfg)


def check_decisions(job):
    path, frac, seed = job
    cfg = GD._CFG
    a = dict(np.load(path))
    games = {}
    for l in open(path.replace('.npz', '.games.jsonl')):
        r = json.loads(l); games[r['seed']] = r['history']
    rng = random.Random(seed)
    idx = [i for i in range(len(a['dec_seed'])) if rng.random() < frac]
    st = dict(checked=0, fail_keys=0, fail_chosen=0, fail_X=0, fail_raw=0, fail_opt=0, fail_masks=0, fail_state=0,
              play_checked=0, play_exact=0, play_diff_max=0.0, play_argmax_ok=0, fails=[])
    nm = len(cfg['values'])
    for i in idx:
        sg, step = int(a['dec_seed'][i]), int(a['dec_step'][i])
        hist = games[sg]
        g = Game(seed=sg)
        for k in hist[:step]:
            g.step(k)
        d = g.decision
        o0, n = int(a['dec_opt_start'][i]), int(a['dec_n_opt'][i]); sl = slice(o0, o0 + n)
        keys = [x.key for x in d.options]
        ok = True
        if keys != list(a['opt_key'][sl]):
            st['fail_keys'] += 1; st['fails'].append((sg, step, 'keys')); continue
        if hist[step] != keys[int(a['dec_chosen'][i])]:
            st['fail_chosen'] += 1; ok = False
        buf = GD.Buffer()
        buf.add(cfg, g, d, hist[step], str(a['dec_source'][i]), (int(a['dec_seat_ussr'][i]), int(a['dec_seat_usa'][i])))
        b = buf.arrays({sg: (0.0, 0.0)}, 'test')
        r0 = int(a['opt_row_start'][o0]); rs = slice(r0, r0 + len(b['X']))
        if b['X'].shape[1] != 3081 or not np.array_equal(b['X'], a['X'][rs]):
            st['fail_X'] += 1; ok = False
        if not (np.array_equal(b['row_opt'] + o0, a['row_opt'][rs]) and
                all(np.array_equal(b[f'row_raw_{m}'], a[f'row_raw_{m}'][rs]) for m in range(nm)) and
                np.array_equal(b['row_exact'], a['row_exact'][rs], equal_nan=True) and
                np.array_equal(b['row_lethal'], a['row_lethal'][rs])):
            st['fail_raw'] += 1; ok = False
        if not all(np.array_equal(b[f'opt_v_{m}'], a[f'opt_v_{m}'][sl]) for m in range(nm)):
            st['fail_opt'] += 1; ok = False
        if not all(np.array_equal(b['opt_' + f], a['opt_' + f][sl]) for f in ('legacy', 'scoring_ok', 'lethal', 'static_lethal', 'safe', 'agent', 'choosable')):
            st['fail_masks'] += 1; ok = False
        if not np.array_equal(featurize(g, d.player), a['X_state'][i]):
            st['fail_state'] += 1; ok = False
        if str(a['dec_source'][i]) == 'onpolicy':
            pv = a['opt_play'][sl]; sel = np.flatnonzero(~np.isnan(pv))
            if len(sel):
                st['play_checked'] += 1
                diff = float(np.abs(pv[sel] - a['opt_v_0'][sl][sel]).max())
                st['play_diff_max'] = max(st['play_diff_max'], diff); st['play_exact'] += int(diff == 0.0)
                cpool = np.where(a['opt_choosable'][sl] & ~np.isnan(pv), pv, -np.inf)  # the agent's argmax pool
                st['play_argmax_ok'] += int(pv[int(a['dec_chosen'][i])] >= cpool.max() - 1e-9)
                st['play_masked_top'] = st.get('play_masked_top', 0) + int(np.nanmax(pv) > cpool.max() + 1e-12)
        st['checked'] += 1
        if not ok:
            st['fails'].append((sg, step))
    return st


def check_positions(job):
    path, frac, seed = job
    z = np.load(path); X, y, M = z['X'], z['y'], z['meta']
    games = {}
    for l in open(path.replace('.pos.npz', '.games.jsonl').replace('.npz', '.games.jsonl')):
        r = json.loads(l); games[r['seed']] = r['history']
    rng = random.Random(seed)
    pick = [i for i in range(len(y)) if rng.random() < frac]
    by_game = {}
    for i in pick:
        by_game.setdefault(int(M[i, 0]), []).append(i)
    st = dict(checked=0, fail_X=0, fail_y=0, fail_meta=0, dims=int(X.shape[1]), dtype=str(X.dtype), fails=[])
    for sg, rows in by_game.items():
        hist = games[sg]
        rows.sort(key=lambda i: M[i, 1])
        g = Game(seed=sg); at = 0
        for i in rows:
            step = int(M[i, 1])
            while at < step:
                g.step(hist[at]); at += 1
            side = Side.USA if M[i, 3] else Side.USSR
            if not np.array_equal(featurize(g, side), X[i]):
                st['fail_X'] += 1; st['fails'].append((sg, step))
            term = g.decision is None
            to_move = -1 if term else int(g.decision.player is Side.USA)
            if int(M[i, 2]) != g.state.turn or int(M[i, 4]) != to_move or int(M[i, 7]) != int(term):
                st['fail_meta'] += 1
            st['checked'] += 1
        # label: play to the end
        while at < len(hist):
            g.step(hist[at]); at += 1
        for i in rows:
            if y[i] != va.outcome(g.state, Side.USA if M[i, 3] else Side.USSR):
                st['fail_y'] += 1
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['decisions', 'positions'])
    ap.add_argument('--dir', required=True)
    ap.add_argument('--frac', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    import tsenv2
    prov = tsenv2.require()
    if args.kind == 'decisions':
        run = json.load(open(Path(args.dir) / 'run.json'))['args']
        cfg = dict(mode=run['mode'], values=run['value'], play_value=run.get('play_value') or run['value'][0],
                   prune=run['prune'] or None, k=run['k'], salt=run['salt'], completer=run['completer'],
                   scorer=run['scorer'], mask_opponent=run['mask_opponent'])
        files = sorted(f for f in glob.glob(os.path.join(args.dir, 'job_*[0-9].npz')))
        fn = check_decisions
    else:
        cfg = {}
        files = sorted(glob.glob(os.path.join(args.dir, 'pos_*[0-9].npz')) + glob.glob(os.path.join(args.dir, 'job_*.pos.npz')))
        fn = check_positions
    jobs = [(f, args.frac, i) for i, f in enumerate(files)]
    t0 = time.perf_counter(); tot = None
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        for st in pool.imap_unordered(fn, jobs):
            if tot is None:
                tot = st; continue
            for k, v in st.items():
                if k.endswith('_max'):
                    tot[k] = max(tot[k], v)
                elif k in ('dims', 'dtype'):
                    pass
                else:
                    tot[k] += v
    tot['fails'] = tot['fails'][:50]
    tot['files'] = len(files); tot['minutes'] = round((time.perf_counter() - t0) / 60, 1)
    tot['engine'] = prov['engine_commit']
    json.dump(tot, open(args.out, 'w'), indent=1)
    print(json.dumps(tot))


if __name__ == '__main__':
    main()
