"""Feature rows (recorded samples only, j = 0..k-1) of the 20,000 final-player decision points, so that NEW value nets
can be scored as the evaluated model (their choice = argmax over the pool of their samples 0-3 means).

one() = analysis/final_scale/replay_final.one with the extra samples 4..23 dropped and no model scoring: the same
DefconSafeAgent(trap='soft', settled=True) pipeline, the same eval_plan_trap / tiered pool. Saves per chunk
<out>/feat_<ci>.npy (float32 [rows, 3081]) and <out>/meta_<ci>.pkl (per decision: idx, keys, pool, owner, samp, exact,
row offset). check: the pool / keys equal the stored replay record and r1_N_s0 on these rows equals the stored raw
(verify in score_new.py).

    TS_ENV_DIR=<repo>/third_party/ts-env python replay_features.py --out <dir> --workers 16
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, glob, json, pickle, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP / 'agent'))
import tsenv2  # noqa: E402

from twilight import Game, Side  # noqa: E402
from value_agent_defcon import DefconSafeAgent  # noqa: E402

REPLAY = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'replay'
DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))


def _dummy(F):
    return np.full(len(F), 0.5, np.float32)


def one(job):
    idx, group, model, seed, side, step, hist = job
    me = Side.from_label(side)
    g = Game(seed=seed)
    for k in hist[:step]:
        g.step(k)
    d = g.decision
    # the value net only enters the choice (not the rows): any callable works for the rows
    agent = DefconSafeAgent(_dummy, seed=seed, trap='soft', settled=True, completer='safe_greedy_static',
                            scorer='safe_greedy_static', rules='safe', prune=10, k=4, salt='a',
                            mask_opponent='safe_greedy_static')
    agent._traps = {}
    allowed, ranked, static = agent.prepare(g, d)
    parts = []

    def lethal_of(batch):
        r = agent.evaluate(g, d, batch, safety=True, keep_rows=True)
        parts.append((batch, r))
        return r['lethal']
    ev_opts, leth = agent.eval_plan_trap(ranked, static, lethal_of)
    F, exact, owner, samp = [], [], [], []
    off = 0
    for batch, r in parts:
        cnt = {}
        for o in r['owner']:
            j = cnt.get(int(o), 0); cnt[int(o)] = j + 1
            owner.append(off + int(o)); samp.append(j)
        F.append(r['F']); exact.append(r['row_exact'])
        off += len(batch)
    return {'idx': idx, 'keys': [o.key for o in ev_opts], 'F': np.concatenate(F).astype(np.float32),
            'exact': np.concatenate(exact).astype(np.float32), 'owner': np.asarray(owner, np.int16),
            'samp': np.asarray(samp, np.int8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    prov = tsenv2.require()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = []
    for f in sorted(glob.glob(str(REPLAY / 'chunk_*.pkl'))):
        for d in pickle.load(open(f, 'rb')):
            recs.append((d['group'], d['model'], d['seed'], d['side'], d['step']))
    if a.limit:
        recs = recs[:a.limit]
    need = {(r[0], r[2], r[3]) for r in recs}; H = {}
    for grp in sorted({k[0] for k in need}):
        for l in open(DATA / 'games_r2' / f'{grp}.log.jsonl'):
            r = json.loads(l)
            k = (grp, r.get('seed'), r.get('side'))
            if k in need and 'error' not in r:
                H[k] = r['history']
    jobs = [(i, g_, m_, s_, sd, st, H[(g_, s_, sd)]) for i, (g_, m_, s_, sd, st) in enumerate(recs)]
    json.dump({'argv': sys.argv, 'n': len(jobs), 'provenance': prov, 'start': time.strftime('%F %T'),
               'script_sha256': tsenv2.sha256(Path(__file__))}, open(out / 'run.json', 'w'), indent=1)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        buf, ci, done = [], 0, 0

        def flush():
            nonlocal buf, ci
            Fs = [b.pop('F') for b in buf]
            offs = np.cumsum([0] + [len(x) for x in Fs])
            for b, o in zip(buf, offs[:-1]):
                b['row0'] = int(o)
            np.save(out / f'feat_{ci:03d}.npy', np.concatenate(Fs))
            pickle.dump(buf, open(out / f'meta_{ci:03d}.pkl', 'wb'))
            ci += 1; buf = []
        for res in pool.imap(one, jobs, chunksize=4):
            buf.append(res); done += 1
            if len(buf) >= a.chunk:
                flush(); print(f'{done}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
        if buf:
            flush()
    print(f'done {done} in {time.time() - t0:.0f}s', flush=True)
    (out / 'DONE').write_text(time.strftime('%F %T'))


if __name__ == '__main__':
    main()
