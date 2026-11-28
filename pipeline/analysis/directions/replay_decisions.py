"""Directions analysis D / E: rebuild recorded decision points and score every candidate with many value nets.

Only single-step evaluations: for a sampled (group, seed, side, step) of a recorded head-to-head game, the position is
rebuilt from the stored history on $TS_ENV_DIR (fast engine 544e59a, step-identical to the recording
engine), then the value player's own act() pipeline is re-run (prepare -> eval_plan -> evaluate with keep_rows ->
choice_pool, unmodified value_agent2 code, the recorded configuration --prune 10 --k 4 --rules safe, salt 'a').
The feature rows (one per candidate and hidden-information sample) do not depend on the value net (completer,
scorer and adversary are SafeGreedy, every seed depends on (salt, game seed, step, sample index)), so the same rows
are scored by every model in MODELS. On top of the recorded samples j = 0..3, 8 extra samples j = 4..11 are drawn for
every stochastic candidate (features only, no safety continuation) to measure sampling noise. No game is played on.

    TS_ENV_DIR=<repo>/third_party/ts-env python analysis/directions/replay_decisions.py \
        --n 8000 --workers 16 --out <data>/analysis_directions/replay

Output: <out>/chunk_<i>.pkl (list of dicts, one per decision), <out>/sample.json, <out>/run.json.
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
import tsenv2  # noqa: E402

from twilight import Game, Side  # noqa: E402
import value_agent2 as va  # noqa: E402

CK = Path(os.environ.get('APPML_CKPT', Path(__file__).resolve().parents[3] / 'checkpoints'))
DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
CONFIGS = ['r1_N', 'r2_Nplus', 'r2_V2mixf', 'r2_V2mix', 'r2_Nmatch', 'cap_best', 'r1_S']
MODELS = [f'{c}_s{i}' for c in CONFIGS for i in range(5)]
GROUPS = [f'h_Nplus_s{i}' for i in range(5)] + [f'h_V2mixf_s{i}' for i in range(5)]
EXTRA = list(range(4, 12))

_M: dict = {}


def _init():
    import torch
    torch.set_num_threads(1)
    import common
    for m in MODELS:
        _M[m] = common.load_model(str(CK / m), device='cpu')


def one(job):
    group, model, seed, side, step, hist = job
    t0 = time.perf_counter()
    me = Side.from_label(side)
    g = Game(seed=seed)
    for k in hist[:step]:
        g.step(k)
    d = g.decision
    assert d is not None and d.player is me, (group, seed, side, step)
    agent = va.ValueGreedyAgent2(_M[model], seed=seed, completer='safe_greedy_static', scorer='safe_greedy_static',
                                 rules='safe', prune=10, k=4, salt='a', mask_opponent='safe_greedy_static')
    allowed, ranked, static = agent.prepare(g, d)
    parts = []

    def lethal_of(batch):
        r = agent.evaluate(g, d, batch, safety=True, keep_rows=True)
        parts.append((batch, r))
        return r['lethal']
    ev_opts, leth = agent.eval_plan(ranked, static, lethal_of)
    pool = agent.choice_pool(ev_opts, np.array(leth, bool), static, True)
    # rows of the recorded samples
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
    # extra samples (features only) for stochastic candidates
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
            'raw': raw, 'sec': time.perf_counter() - t0}


def sample_jobs(n, rng_seed):
    rng = random.Random(rng_seed)
    allp = []
    hists = {}
    for grp in GROUPS:
        cfg = json.load(open(DATA / 'games_r2' / f'{grp}.jsonl.run.json'))['group']
        model = Path(cfg['value']).name
        for l in open(DATA / 'games_r2' / f'{grp}.log.jsonl'):
            r = json.loads(l)
            if 'error' in r or not (7000 <= r['seed'] < 7200):
                continue
            key = (grp, r['seed'], r['side'])
            hists[key] = r['history']
            for dd in r['dec']:
                allp.append((grp, model, r['seed'], r['side'], dd[0]))
    per = n // len(GROUPS)
    jobs = []
    for grp in GROUPS:
        cand = [p for p in allp if p[0] == grp]
        for p in rng.sample(cand, min(per, len(cand))):
            jobs.append(p)
    rng.shuffle(jobs)
    return jobs, hists, len(allp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8000)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=20261126)
    ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    prov = tsenv2.require()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    jobs, hists, ntot = sample_jobs(args.n, args.seed)
    json.dump({'n_decisions_total': ntot, 'jobs': jobs}, open(out / 'sample.json', 'w'))
    json.dump({'argv': sys.argv, 'models': MODELS, 'groups': GROUPS, 'extra_samples': EXTRA, 'provenance': prov},
              open(out / 'run.json', 'w'), indent=1)
    full = [(g_, m_, s_, sd, st, hists[(g_, s_, sd)]) for g_, m_, s_, sd, st in jobs]
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=_init) as pool:
        buf, ci, done = [], 0, 0
        for res in pool.imap_unordered(one, full, chunksize=4):
            buf.append(res); done += 1
            if len(buf) >= args.chunk:
                pickle.dump(buf, open(out / f'chunk_{ci:03d}.pkl', 'wb')); ci += 1; buf = []
                print(f'{done}/{len(full)} {time.time() - t0:.0f}s', flush=True)
        if buf:
            pickle.dump(buf, open(out / f'chunk_{ci:03d}.pkl', 'wb'))
    print(f'done {done} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
