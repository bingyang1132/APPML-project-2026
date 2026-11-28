"""Metric-validity study: re-score the SAME 20,000 replayed decision points with more models and more samples.

Reuses analysis/directions/replay_decisions.py unchanged: its `one()` (rebuild from the stored history on the fast
engine, value_agent2 prepare -> eval_plan -> evaluate(keep_rows) -> choice_pool, then extra feature-only samples for
every stochastic candidate) is called as is; only the module globals MODELS (which nets score the rows) and EXTRA
(which extra sample indices are drawn) are replaced in each worker. The jobs are read from the directions run's
sample.json, so the decision set is identical. Samples j = 0..3 are the recorded ones, 4..11 reproduce the directions
run, 12..23 are new (same per-sample seeding rule, blake2b(salt, stream, game seed, step, j)).

    TS_ENV_DIR=<repo>/third_party/ts-env python analysis/metric_validity/replay_extra.py \
        --workers 14 --out <data>/analysis_metric/replay

Output: <out>/chunk_<i>.pkl (same dict layout as the directions run, `raw` [len(MODELS), rows]), <out>/run.json.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, json, pickle, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis' / 'directions'))
import replay_decisions as rd  # noqa: E402  (also puts EXP and EXP/agent on sys.path)
import tsenv2  # noqa: E402

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
SRC = DATA / 'analysis_directions' / 'replay'
SCALE = ['cs_Smatch', 'r2_Nmatch', 'cs_V1fonly', 'r2_V2only', 'r1_S', 'r1_N', 'r2_Nplus', 'r2_V2mixf']
REFS = ['r2_V2mix', 'cap_best']
CAP = ([f'cap_mlp128x2_s{i}' for i in range(3)] + [f'cap_mlp512x2_s{i}' for i in range(3)]
       + [f'cap_mlp2048x2_s{i}' for i in range(3)] + [f'cap_res1024x4_s{i}' for i in range(3)]
       + [f'cap_res512x6_s{i}' for i in range(3)] + ['cap_mlp32x2_s0', 'cap_mlp64x2_s0'])
MODELS = [f'{c}_s{i}' for c in SCALE + REFS for i in range(5)] + CAP
EXTRA = list(range(4, 24))


def _init():
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mv_load
    rd.MODELS = MODELS
    rd.EXTRA = EXTRA
    for m in MODELS:
        rd._M[m] = mv_load.load(rd.CK / m, device='cpu')


def hist_of(jobs):
    need = {(g, s, sd) for g, _, s, sd, _ in jobs}
    hists = {}
    for grp in sorted({k[0] for k in need}):
        for l in open(DATA / 'games_r2' / f'{grp}.log.jsonl'):
            r = json.loads(l)
            k = (grp, r.get('seed'), r.get('side'))
            if k in need and 'error' not in r:
                hists[k] = r['history']
    return hists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--limit', type=int, default=0, help='first N jobs only (timing test)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    prov = tsenv2.require()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [tuple(j) for j in json.load(open(SRC / 'sample.json'))['jobs']]
    if args.limit:
        jobs = jobs[:args.limit]
    hists = hist_of(jobs)
    json.dump({'argv': sys.argv, 'models': MODELS, 'extra_samples': EXTRA, 'source_jobs': str(SRC / 'sample.json'),
               'n_jobs': len(jobs), 'provenance': prov}, open(out / 'run.json', 'w'), indent=1)
    full = [(g_, m_, s_, sd, st, hists[(g_, s_, sd)]) for g_, m_, s_, sd, st in jobs]
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=_init) as pool:
        buf, ci, done = [], 0, 0
        # imap (ordered) so chunk i holds jobs i*chunk .. (i+1)*chunk-1 of sample.json
        for res in pool.imap(rd.one, full, chunksize=2):
            buf.append(res); done += 1
            if len(buf) >= args.chunk:
                pickle.dump(buf, open(out / f'chunk_{ci:03d}.pkl', 'wb')); ci += 1; buf = []
                print(f'{done}/{len(full)} {time.time() - t0:.0f}s', flush=True)
        if buf:
            pickle.dump(buf, open(out / f'chunk_{ci:03d}.pkl', 'wb'))
    print(f'done {done} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
