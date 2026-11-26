"""Scripted players of the APPML v2 opponent pools, registered by name in ts-env's AGENTS (in memory only).

    import tsenv2                    # calls register_all(AGENTS); then
    from twilight.baselines import AGENTS
    AGENTS['eps10'](seed=s)          # any name below, constructor signature (seed=int)

`EpsAgent(base, eps, seed, masked)` generalises ts-eval oracle/label_oracle.py's EpsGreedy (copied logic, same
seeding): with probability eps a decision is answered by SafeRandomAgent(seed + 2), otherwise by base(seed + 1); the
coin is random.Random(seed). With `base=GreedyAgent, masked=False` it is EpsGreedy draw for draw (`eps10`, `eps30`:
the round-1b mixture players).

Names (pool S = the round-1b mixture, unchanged; pool N = the same with every greedy-class seat replaced by its
SafeGreedy counterpart; suffix `_m` = the random part is also restricted by SafeGreedy's safety judgement):

| name           | base        | eps  | random part                          | used in         |
|----------------|-------------|------|--------------------------------------|-----------------|
| greedy         | GreedyAgent | 0    | -                                    | S               |
| eps10 / eps30  | GreedyAgent | 0.1 / 0.3 | SafeRandomAgent, unrestricted   | S               |
| safe_random    | -           | 1    | SafeRandomAgent, unrestricted        | S, N-free       |
| safe_greedy_static | SafeGreedy (static, punish) | 0 | -                          | N-free, N-mask  |
| sg_eps10 / sg_eps30 | safe_greedy_static | 0.1 / 0.3 | SafeRandomAgent, unrestricted | N-free  |
| sg_eps10_m / sg_eps30_m | safe_greedy_static | 0.1 / 0.3 | SafeRandomAgent over SafeGreedy-safe options | N-mask |
| safe_random_m  | -           | 1    | SafeRandomAgent over SafeGreedy-safe options | N-mask   |

Safety judgement (`sg_safe_options`): if the SafeGreedy class offers `safe_options(game, decision)` it is used as is;
otherwise an option is unsafe when SafeGreedy's static score `_value(...)` is <= its LETHAL constant (DEFCON 1 /
coup into the opponent's Cuban Missile Crisis / a losing Wargames, judged from what the mover can see), and, where
SafeGreedy's own clone layer applies (PLAY_CARD / CARD_USE at DEFCON <= clone_defcon), the drawn random option is
also replayed with SafeGreedy's `_loses` and redrawn if it loses (rejection sampling, at most 4 replays).
"""
from __future__ import annotations

import random
import sys
from dataclasses import replace

from twilight.baselines import GreedyAgent, SafeRandomAgent
from twilight.decisions import DecisionType
from twilight.observe import observe


SG_NAME = 'safe_greedy_static'  # 2026-11-25: the static SafeGreedy everywhere (speed); punish on


def _sg_class():
    from twilight.baselines import AGENTS
    return AGENTS[SG_NAME]


def _lethal_threshold(agent) -> float:
    mod = sys.modules.get(type(agent).__module__)
    for cls in type(agent).__mro__:
        m = sys.modules.get(cls.__module__)
        if m is not None and hasattr(m, 'LETHAL'):
            return float(getattr(m, 'LETHAL'))
    return float(getattr(mod, 'LETHAL', -200.0))


def sg_safe_options(sg, game, decision, static_only: bool = False):
    """Options of `decision` that SafeGreedy `sg` does not judge self-losing (static rules). Never empty."""
    if hasattr(sg, 'safe_options'):
        return list(sg.safe_options(game, decision)) or list(decision.options)
    side = decision.player
    obs = observe(game.state, side, decision)
    lethal = _lethal_threshold(sg)
    safe = [a for a in decision.options if sg._value(game, decision, side, a, obs) > lethal]
    return safe or list(decision.options)


def _clone_layer_applies(sg, game, decision) -> bool:
    cd = getattr(sg, 'clone_defcon', 0)
    return bool(cd) and game.state.defcon <= cd and decision.type in (DecisionType.PLAY_CARD, DecisionType.CARD_USE) \
        and (decision.type is DecisionType.PLAY_CARD or 'card' in decision.context) and hasattr(sg, '_loses')


class MaskedSafeRandom:
    """SafeRandomAgent restricted to the options SafeGreedy `judge` considers safe (see module docstring)."""
    name = 'safe_random_m'
    MAX_REPLAYS = 4

    def __init__(self, seed: int = 0, judge=None):
        self.rand = SafeRandomAgent(seed=seed)
        self.rng = self.rand.rng
        self.judge = judge if judge is not None else _sg_class()(seed=seed + 7)

    def act(self, game, decision):
        opts = sg_safe_options(self.judge, game, decision)
        tries = 0
        while True:
            d = replace(decision, options=tuple(opts)) if len(opts) < len(decision.options) else decision
            a = self.rand.act(game, d)
            if len(opts) <= 1 or tries >= self.MAX_REPLAYS or not _clone_layer_applies(self.judge, game, decision) \
                    or not self.judge._loses(game, decision, a):
                return a
            tries += 1
            opts = [o for o in opts if o.key != a.key]


class EpsAgent:
    """eps-mixture of a base agent and SafeRandom; EpsGreedy (ts-eval oracle/label_oracle.py) when base is greedy."""
    name = 'eps'

    def __init__(self, seed: int = 0, eps: float = 0.1, base=GreedyAgent, masked: bool = False):
        self.rng = random.Random(seed)
        self.eps = eps
        self.base = base(seed=seed + 1)
        self.safe = MaskedSafeRandom(seed=seed + 2, judge=self.base if masked else None) if masked \
            else SafeRandomAgent(seed=seed + 2)

    def act(self, game, decision):
        if self.rng.random() < self.eps:
            return self.safe.act(game, decision)
        r = self.base.act(game, decision)
        return r[0] if isinstance(r, tuple) else r


def _eps(eps, base_name=None, masked=False, name='eps'):
    def make(seed: int = 0):
        base = GreedyAgent if base_name is None else (lambda seed: _sg_class()(seed=seed))  # SG_NAME
        a = EpsAgent(seed=seed, eps=eps, base=base, masked=masked)
        a.name = name
        return a
    make.__name__ = name
    return make


def _masked_random(seed: int = 0):
    return MaskedSafeRandom(seed=seed)


def register_all(agents: dict) -> None:
    agents.setdefault('eps10', _eps(0.10, name='eps10'))
    agents.setdefault('eps30', _eps(0.30, name='eps30'))
    agents.setdefault('sg_eps10', _eps(0.10, 'safe_greedy', name='sg_eps10'))
    agents.setdefault('sg_eps30', _eps(0.30, 'safe_greedy', name='sg_eps30'))
    agents.setdefault('sg_eps10_m', _eps(0.10, 'safe_greedy', masked=True, name='sg_eps10_m'))
    agents.setdefault('sg_eps30_m', _eps(0.30, 'safe_greedy', masked=True, name='sg_eps30_m'))
    agents.setdefault('safe_random_m', _masked_random)


#: the two opponent pools of Q3 (seat weights; seats drawn independently, gen_positions.play's draw)
POOLS = {
    'S': {'greedy': 0.40, 'eps10': 0.25, 'eps30': 0.20, 'safe_random': 0.15},
    'N': {'safe_greedy_static': 0.40, 'sg_eps10': 0.25, 'sg_eps30': 0.20, 'safe_random': 0.15},
    'Nm': {'safe_greedy_static': 0.40, 'sg_eps10_m': 0.25, 'sg_eps30_m': 0.20, 'safe_random_m': 0.15},
}
#: seat-policy index stored in meta columns 5 / 6 (S keeps gen_positions.py's POL_INDEX 0-4)
POL_INDEX = {'greedy': 0, 'eps10': 1, 'eps30': 2, 'safe_random': 3, 'value_greedy': 4,
             'safe_greedy': 5, 'sg_eps10': 6, 'sg_eps30': 7, 'sg_eps10_m': 8, 'sg_eps30_m': 9, 'safe_random_m': 10,
             'safe_greedy_static': 11, 'random': 12, 'safe_greedy_nopunish': 13, 'safe_greedy_static_nopunish': 14,
             'v_eps10_m': 15, 'v_eps30_m': 16}  # 15/16: round-2 self-play (datagen/gen_positions2.py --pool selfplay)
