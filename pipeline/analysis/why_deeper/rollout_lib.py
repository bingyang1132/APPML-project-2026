"""Ground-truth candidate values by playouts (2026-11-28 why-deeper study, question A).

For a replayed decision point (group, model, seed, side, step) and one candidate option key:
  * g = Game(seed); replay hist[:step]  (the real game state at the decision)
  * playout r: c = g.clone(); determinize(c, mover, Random(h('truth','hidden',seed,side,step,r)))  [the mover's
    information set: unseen cards redealt uniformly, as the value player itself samples]; c.state.rng.seed(
    h('truth','dice',seed,side,step,r)); add_pin(c); c.step(candidate); then BOTH sides are played to the end by a
    fixed continuation policy (default safe_greedy_static, fresh agents seeded h('truth','pol',...,r,side)).
  * the seeds do not depend on the candidate: common random numbers across the candidates of a decision.
Result = outcome for the mover (1 / 0.5 / 0), plus the end turn / reason.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import json, random, sys  # noqa: E402
from pathlib import Path  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP / 'agent'))
import tsenv2  # noqa: E402,F401

from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402
import value_agent2 as va  # noqa: E402

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
MAX_STEPS = 4000


def load_hists(keys):
    """keys: iterable of (group, seed, side) -> history list (games_r2 logs, as replay_settled.hist_of)."""
    need = set(keys); hists = {}
    for grp in sorted({k[0] for k in need}):
        for l in open(DATA / 'games_r2' / f'{grp}.log.jsonl'):
            r = json.loads(l)
            k = (grp, r.get('seed'), r.get('side'))
            if k in need and 'error' not in r:
                hists[k] = r['history']
    return hists


def base_game(seed, hist, step):
    g = Game(seed=seed)
    for k in hist[:step]:
        g.step(k)
    return g


def _agent(name, seed):
    a = AGENTS[name](seed=seed & 0xFFFFFFFF)
    if hasattr(a, 'rng'):
        a.rng = random.Random(seed)
    return a


def playout(g, key, me: Side, seed, step, r, policy='safe_greedy_static', policy_opp=None, determ=True):
    c = g.clone()
    if determ:
        va.determinize(c, me, random.Random(va._h('truth', 'hidden', seed, me.label, step, r)))
    c.state.rng.seed(va._h('truth', 'dice', seed, me.label, step, r))
    va.add_pin(c)
    d = c.decision
    opt = next(o for o in d.options if o.key == key)
    c.step(opt)
    pols = {me: _agent(policy, va._h('truth', 'pol', seed, step, r, 0)),
            me.opponent: _agent(policy_opp or policy, va._h('truth', 'pol', seed, step, r, 1))}
    n = 0
    while c.decision is not None and n < MAX_STEPS:
        dd = c.decision
        c.step(va._act(pols[dd.player], c, dd)); n += 1
    if c.decision is not None:
        return None
    return va.outcome(c.state, me), c.state.turn, (c.state.win_reason.value if c.state.win_reason else 'draw')


# ------------------------------------------------------------------ value-player continuation (final player)
_VP_MODELS: dict = {}


def vp_model(name):
    if name not in _VP_MODELS:
        import cap_value
        _VP_MODELS[name] = cap_value.load_value(str(Path(os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints'))) / name))
    return _VP_MODELS[name]


def vp_agent(name, seed, r):
    from value_agent_defcon import DefconSafeAgent
    return DefconSafeAgent(vp_model(name), seed=seed, trap='soft', settled=True, completer='safe_greedy_static',
                           scorer='safe_greedy_static', rules='safe', prune=10, k=4, salt=f'truth/{r}',
                           mask_opponent='safe_greedy_static')


def playout_vp(g, key, me: Side, seed, step, r, net='r2_Nplus_s0', max_seconds=1800):
    import time
    c = g.clone()
    va.determinize(c, me, random.Random(va._h('truth', 'hidden', seed, me.label, step, r)))
    c.state.rng.seed(va._h('truth', 'dice', seed, me.label, step, r))
    va.add_pin(c)
    opt = next(o for o in c.decision.options if o.key == key)
    c.step(opt)
    pols = {me: vp_agent(net, va._h('truth', 'pol', seed, step, r, 0), f'{r}/me'),
            me.opponent: vp_agent(net, va._h('truth', 'pol', seed, step, r, 1), f'{r}/opp')}
    n = 0; t0 = time.perf_counter()
    while c.decision is not None and n < MAX_STEPS and time.perf_counter() - t0 < max_seconds:
        dd = c.decision
        c.step(va._act(pols[dd.player], c, dd)); n += 1
    if c.decision is not None:
        return None
    return va.outcome(c.state, me), c.state.turn, (c.state.win_reason.value if c.state.win_reason else 'draw')
