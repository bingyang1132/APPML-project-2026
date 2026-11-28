"""Final-player rescale, question 3: the SAME 20,000 replayed decision points of the metric-validity study, with the
final player's own pipeline (value_agent_defcon.DefconSafeAgent(trap=<mode>, settled=True)).

`one()` is analysis/settled_rescale/replay_settled.one line for line, with the final player's choice steps:
  * the pipeline agent is DefconSafeAgent(trap=<mode>) (the settled reading + the forced-play DEFCON trap mask);
  * the evaluation plan is the agent's eval_plan_trap (further pruned batches while every evaluated option is masked,
    trap tiers counted) and the choice pool is the agent's tiered pool (not lethal / not static / not hard trap / not
    soft trap -> ... -> the parent's pool), exactly as DefconSafeAgent.act builds it.
Feature rows (recorded samples j = 0..3 and the extra feature-only samples j = 4..23) are taken at the settled read
point as in replay_settled.py, so for every option both replays evaluate, the rows are the same; what can differ is
the pool (trap tiers) and, where every first-batch option is trapped, the set of evaluated options. Records also
carry 'hard', 'soft' (per evaluated option) and 'parent_pool'. With --trap off the output equals replay_settled.py
--settled 1 (checked by verify_replay_final.py). Output layout = the settled replay (decision_metrics.py reads it
unchanged).

    TS_ENV_DIR=<repo>/third_party/ts-env python analysis/final_scale/replay_final.py \
        --workers 16 --out <data>/final_scale/replay [--trap soft] [--limit N]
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
sys.path.insert(0, str(EXP / 'analysis' / 'metric_validity')); sys.path.insert(0, str(EXP / 'analysis' / 'settled_rescale'))
import tsenv2  # noqa: E402

from twilight import Game, Side  # noqa: E402
import value_agent2 as va  # noqa: E402
from value_agent_defcon import DefconSafeAgent  # noqa: E402
import replay_settled as RS  # noqa: E402  (same MODELS, sample.json, histories)

MODELS = RS.MODELS
EXTRA = RS.EXTRA
SRC = RS.SRC
_M = RS._M
_TRAP = ['soft']


def _init(trap):
    import torch
    torch.set_num_threads(1)
    import mv_load
    for m in MODELS:
        _M[m] = mv_load.load(RS.CK / m, device='cpu')
    _TRAP[0] = trap


def one(job):
    group, model, seed, side, step, hist = job
    t0 = time.perf_counter()
    me = Side.from_label(side)
    g = Game(seed=seed)
    for k in hist[:step]:
        g.step(k)
    d = g.decision
    assert d is not None and d.player is me, (group, seed, side, step)
    trap = _TRAP[0]
    agent = DefconSafeAgent(_M['r1_N_s0'] if model not in _M else _M[model], seed=seed, trap=trap, settled=True,
                            completer='safe_greedy_static', scorer='safe_greedy_static', rules='safe', prune=10,
                            k=4, salt='a', mask_opponent='safe_greedy_static')
    agent._traps = {}
    allowed, ranked, static = agent.prepare(g, d)
    parts = []

    def lethal_of(batch):
        r = agent.evaluate(g, d, batch, safety=True, keep_rows=True)
        parts.append((batch, r))
        return r['lethal']
    if trap in ('hard', 'soft'):
        ev_opts, leth = agent.eval_plan_trap(ranked, static, lethal_of)
    else:
        ev_opts, leth = agent.eval_plan(ranked, static, lethal_of)
    leth_a = np.array(leth, bool)
    parent_pool = agent.choice_pool(ev_opts, leth_a, static, True)
    pool = parent_pool
    if trap == 'off':
        hard = np.zeros(len(ev_opts), bool); soft = hard.copy()
    else:
        ok, hard, soft = agent._masked_tiers(ev_opts, leth_a, static)
        if trap in ('hard', 'soft'):
            tiers = ([ok & ~hard & ~soft] if trap == 'soft' else []) + [ok & ~hard]
            for t in tiers:
                if t.any():
                    pool = np.flatnonzero(t)
                    break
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
            'lethal': leth_a, 'static': np.array([static.get(o.key, False) for o in ev_opts], bool),
            'pool': np.asarray(pool), 'parent_pool': np.asarray(parent_pool), 'hard': np.asarray(hard, bool),
            'soft': np.asarray(soft, bool), 'stoch': np.array(stoch, bool), 'chosen': hist[step],
            'owner': np.asarray(owner, np.int16), 'samp': np.asarray(samp, np.int8), 'exact': exact.astype(np.float32),
            'raw': raw, 'sec': time.perf_counter() - t0, 'settled_reads': agent.n_settled_reads,
            'reads': agent.n_reads}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--trap', default='soft', choices=['off', 'diag', 'hard', 'soft'])
    ap.add_argument('--limit', type=int, default=0, help='first N jobs only (checks / timing)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    prov = tsenv2.require()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [tuple(j) for j in json.load(open(SRC / 'sample.json'))['jobs']]
    if args.limit:
        jobs = jobs[:args.limit]
    hists = RS.hist_of(jobs)
    json.dump({'argv': sys.argv, 'models': MODELS, 'extra_samples': EXTRA, 'settled': True, 'trap': args.trap,
               'source_jobs': str(SRC / 'sample.json'), 'n_jobs': len(jobs), 'provenance': prov,
               'script_sha256': tsenv2.sha256(Path(__file__)),
               'value_agent_defcon_sha256': tsenv2.sha256(EXP / 'agent' / 'value_agent_defcon.py'),
               'defcon_trap_sha256': tsenv2.sha256(EXP / 'agent' / 'defcon_trap.py'),
               'start': time.strftime('%F %T')}, open(out / 'run.json', 'w'), indent=1)
    full = [(g_, m_, s_, sd, st, hists[(g_, s_, sd)]) for g_, m_, s_, sd, st in jobs]
    t0 = time.time()
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(args.trap,)) as pool:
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
