"""Question A ground truth: playout values of every choice-pool candidate at the 20,000 replayed decision points.

Source decision points = the final-player replay ($APPML_DATA/final_scale/replay/chunk_*.pkl, record order);
only decisions with a choice pool of >= 2 candidates. For each candidate in the pool, playouts r = r0 .. r0+n-1
(rollout_lib.playout: mover's information set redealt, game RNG reseeded, both sides continued by --policy;
seeds independent of the candidate = common random numbers). One job = one decision (all its candidates).

    TS_ENV_DIR=<repo>/third_party/ts-env python run_truth.py --out <dir> --r0 0 --n 32 --workers 90
    (--vp NET: value-player continuation (final player, NET both sides) instead, for --dec-list decisions only)
Output <out>/part_<r0>_<i>.pkl: list of {'idx', 'key', 'cand' (pool indices), 'keys', 'y' [n_cand, n] float32
(nan = aborted), 'turn' [n_cand, n] int8, 'sec'}.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse, glob, json, pickle, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPLAY = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'replay'
_A = {}


def _init(a):
    _A.update(a)
    import torch
    torch.set_num_threads(1)


def one(job):
    import rollout_lib as RL
    from twilight import Side
    idx, grp, seed, side, step, hist, keys, cand = job
    t0 = time.perf_counter()
    g = RL.base_game(seed, hist, step)
    me = Side.from_label(side)
    n, r0 = _A['n'], _A['r0']
    y = np.full((len(cand), n), np.nan, np.float32); tu = np.zeros((len(cand), n), np.int8)
    for ci, pi in enumerate(cand):
        for j in range(n):
            if _A['vp']:
                o = RL.playout_vp(g, keys[pi], me, seed, step, r0 + j, net=_A['vp'])
            else:
                o = RL.playout(g, keys[pi], me, seed, step, r0 + j, policy=_A['policy'])
            if o is not None:
                y[ci, j] = o[0]; tu[ci, j] = o[1]
    return {'idx': idx, 'key': (grp, seed, side, step), 'cand': list(cand), 'keys': keys, 'y': y, 'turn': tu,
            'sec': time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--r0', type=int, default=0)
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--workers', type=int, default=90)
    ap.add_argument('--policy', default='safe_greedy_static')
    ap.add_argument('--vp', default='', help='value-player continuation with this net (both sides)')
    ap.add_argument('--dec-list', default='', help='json {"idx": [...], "cand": {idx: [pool positions]}}')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=500)
    a = ap.parse_args()
    import rollout_lib as RL
    import tsenv2
    prov = tsenv2.require()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = []
    for f in sorted(glob.glob(str(REPLAY / 'chunk_*.pkl'))):
        for d in pickle.load(open(f, 'rb')):
            recs.append((d['group'], d['seed'], d['side'], d['step'], list(d['keys']), [int(x) for x in d['pool']]))
    sel = None; candsel = {}
    if a.dec_list:
        dl = json.load(open(a.dec_list)); sel = set(dl['idx']); candsel = {int(k): v for k, v in dl.get('cand', {}).items()}
    jobs_meta = []
    for i, (grp, seed, side, step, keys, pool) in enumerate(recs):
        if len(pool) < 2 or (sel is not None and i not in sel):
            continue
        cand = candsel.get(i, pool)
        jobs_meta.append((i, grp, seed, side, step, keys, cand))
    if a.limit:
        jobs_meta = jobs_meta[:a.limit]
    H = RL.load_hists({(j[1], j[2], j[3]) for j in jobs_meta})
    jobs = [(i, grp, seed, side, step, H[(grp, seed, side)], keys, cand) for i, grp, seed, side, step, keys, cand in jobs_meta]
    json.dump({'argv': sys.argv, 'n_jobs': len(jobs), 'r0': a.r0, 'n': a.n, 'policy': a.policy, 'vp': a.vp,
               'provenance': prov, 'start': time.strftime('%F %T'),
               'rollout_lib_sha256': tsenv2.sha256(Path(__file__).resolve().parent / 'rollout_lib.py'),
               'script_sha256': tsenv2.sha256(Path(__file__))}, open(out / f'run_{a.r0}.json', 'w'), indent=1)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(dict(n=a.n, r0=a.r0, policy=a.policy, vp=a.vp),)) as pool:
        buf, ci, done = [], 0, 0
        for res in pool.imap_unordered(one, jobs, chunksize=1):
            buf.append(res); done += 1
            if len(buf) >= a.chunk:
                pickle.dump(buf, open(out / f'part_{a.r0}_{ci:03d}.pkl', 'wb')); ci += 1; buf = []
                print(f'{done}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
        if buf:
            pickle.dump(buf, open(out / f'part_{a.r0}_{ci:03d}.pkl', 'wb'))
    print(f'done {done} in {time.time() - t0:.0f}s', flush=True)
    (out / f'DONE_{a.r0}').write_text(time.strftime('%F %T'))


if __name__ == '__main__':
    main()
