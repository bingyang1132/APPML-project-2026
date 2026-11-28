"""Settled-reading rescale, question 3: the SAME 20,000 replayed decision points of the metric-validity study, with
the value net read at the settled point (value_agent_settled.SettledValueAgent(settled=True)).

`one()` is analysis/directions/replay_decisions.one line for line, with ONE change: the pipeline agent is
SettledValueAgent(settled=<flag>) instead of ValueGreedyAgent2 -- so prepare -> eval_plan -> evaluate(keep_rows)
-> choice_pool are the agent's own code, the candidate set, the mask and the choice pool are those of the player in
the games, and every feature row (recorded samples j = 0..3 and the extra feature-only samples) is taken at the
settled read point. With settled = False the rows are the original ones (check: --settled 0 reproduces the
metric-validity replay chunks). Extra samples j = 4..23 for every stochastic candidate, as replay_extra.py.
Rows are scored by MODELS (40 common-scale nets, the two independent reference configurations, the capacity models
that play in the rescale games). Output layout = the directions / metric-validity replay (decision_metrics.py
reads it unchanged).

    TS_ENV_DIR=<repo>/third_party/ts-env python analysis/settled_rescale/replay_settled.py \
        --workers 20 --out <data>/settled_rescale/replay [--settled 1] [--limit N] [--jobs-from i:j]
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, json, pickle, random, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP / 'agent'))
sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity'))
import tsenv2  # noqa: E402

from twilight import Game, Side  # noqa: E402
import value_agent2 as va  # noqa: E402
from value_agent_settled import SettledValueAgent  # noqa: E402

CK = Path(os.environ.get('APPML_CKPT', Path(__file__).resolve().parents[3] / 'checkpoints'))
DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
SRC = DATA / 'analysis_directions' / 'replay'
SCALE = ['cs_Smatch', 'r2_Nmatch', 'cs_V1fonly', 'r2_V2only', 'r1_S', 'r1_N', 'r2_Nplus', 'r2_V2mixf']
REFS = ['r2_V2mix', 'cap_best']
CAP = [f'cap_res1024x4_s{i}' for i in range(3)] + ['cap_mlp32x2_s0', 'cap_mlp64x2_s0']
MODELS = [f'{c}_s{i}' for c in SCALE + REFS for i in range(5)] + CAP
EXTRA = list(range(4, 24))
_M: dict = {}
_SETTLED = [True]


def _init(settled):
    import torch
    torch.set_num_threads(1)
    import mv_load
    for m in MODELS:
        _M[m] = mv_load.load(CK / m, device='cpu')
    _SETTLED[0] = bool(settled)


def one(job):
    group, model, seed, side, step, hist = job
    t0 = time.perf_counter()
    me = Side.from_label(side)
    g = Game(seed=seed)
    for k in hist[:step]:
        g.step(k)
    d = g.decision
    assert d is not None and d.player is me, (group, seed, side, step)
    agent = SettledValueAgent(_M['r1_N_s0'] if model not in _M else _M[model], seed=seed, settled=_SETTLED[0],
                              completer='safe_greedy_static', scorer='safe_greedy_static', rules='safe', prune=10,
                              k=4, salt='a', mask_opponent='safe_greedy_static')
    allowed, ranked, static = agent.prepare(g, d)
    parts = []

    def lethal_of(batch):
        r = agent.evaluate(g, d, batch, safety=True, keep_rows=True)
        parts.append((batch, r))
        return r['lethal']
    ev_opts, leth = agent.eval_plan(ranked, static, lethal_of)
    pool = agent.choice_pool(ev_opts, np.array(leth, bool), static, True)
    F, exact, owner, samp, stoch = [], [], [], [], []
    off = 0
    for batch, r in parts:
        cnt = {}
        for o in r['owner']:
            j = cnt.get(int(o), 0); cnt[int(o)] = j + 1
            owner.append(off + int(o)); samp.append(j)
        F.append(r['F']); exact.append(r['row_exact'])
        stoch += [int(n) > 1 for n in r['n_rows']]
        off += len(batch)
    F = np.concatenate(F); exact = np.concatenate(exact)
    cands = va.headline_candidates(g, me)
    if cands is not None:
        perm = list(cands); random.Random(va._h(agent.salt, 'headline', g.seed, len(g.history))).shuffle(perm)
    xF, xe = [], []
    for i, a in enumerate(ev_opts):
        if not stoch[i]:
            continue
        for j in EXTRA:
            r = agent.simulate(g, a, me, j, perm[j % len(perm)] if cands is not None else None, safety=False)
            xF.append(r['f']); xe.append(np.nan if r['exact'] is None else r['exact'])
            owner.append(i); samp.append(j)
    if xF:
        F = np.concatenate([F, np.stack(xF)]); exact = np.concatenate([exact, np.asarray(xe, np.float32)])
    raw = np.stack([_M[m](F) for m in MODELS]).astype(np.float32)  # [M, rows]
    st = g.state
    return {'group': group, 'model': model, 'seed': seed, 'side': side, 'step': step, 'dtype': d.type.value,
            'turn': st.turn, 'defcon': st.defcon, 'ar': st.action_round, 'phase': st.phase.value, 'vp': st.vp,
            'n_legal': len(d.options), 'n_allowed': len(allowed), 'keys': [o.key for o in ev_opts],
            'lethal': np.array(leth, bool), 'static': np.array([static.get(o.key, False) for o in ev_opts], bool),
            'pool': np.asarray(pool), 'stoch': np.array(stoch, bool), 'chosen': hist[step],
            'owner': np.asarray(owner, np.int16), 'samp': np.asarray(samp, np.int8), 'exact': exact.astype(np.float32),
            'raw': raw, 'sec': time.perf_counter() - t0, 'settled_reads': agent.n_settled_reads,
            'reads': agent.n_reads}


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
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--settled', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='first N jobs only (checks / timing)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    prov = tsenv2.require()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [tuple(j) for j in json.load(open(SRC / 'sample.json'))['jobs']]
    if args.limit:
        jobs = jobs[:args.limit]
    hists = hist_of(jobs)
    json.dump({'argv': sys.argv, 'models': MODELS, 'extra_samples': EXTRA, 'settled': bool(args.settled),
               'source_jobs': str(SRC / 'sample.json'), 'n_jobs': len(jobs), 'provenance': prov,
               'script_sha256': tsenv2.sha256(Path(__file__)),
               'value_agent_settled_sha256': tsenv2.sha256(EXP / 'agent' / 'value_agent_settled.py'),
               'start': time.strftime('%F %T')}, open(out / 'run.json', 'w'), indent=1)
    full = [(g_, m_, s_, sd, st, hists[(g_, s_, sd)]) for g_, m_, s_, sd, st in jobs]
    t0 = time.time()
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(args.settled,)) as pool:
        buf, ci, done = [], 0, 0
        for res in pool.imap(one, full, chunksize=2):   # ordered: chunk i = jobs i*chunk ..
            buf.append(res); done += 1
            if len(buf) >= args.chunk:
                pickle.dump(buf, open(out / f'chunk_{ci:03d}.pkl', 'wb')); ci += 1; buf = []
                print(f'{done}/{len(full)} {time.time() - t0:.0f}s', flush=True)
        if buf:
            pickle.dump(buf, open(out / f'chunk_{ci:03d}.pkl', 'wb'))
    print(f'done {done} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
