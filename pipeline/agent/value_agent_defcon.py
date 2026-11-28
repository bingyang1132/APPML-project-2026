"""Settled-reading value player + forced-play DEFCON trap mask (2026-11-27, the trap-mask study).

DefconSafeAgent(value, trap=..., settled=True, ...) = value_agent_settled.SettledValueAgent plus one more mask tier.

  trap='off'  : SettledValueAgent unchanged (act() and simulate() are the parent's; checked bit for bit on games).
  trap='diag' : the trap state is computed at every sample's read point and logged, the choice is the parent's
                (same pool, same eval plan); for diagnostics ("would the mask have changed this choice?").
  trap='hard' : options whose read point is in the HARD trap in any sample are masked (defcon_trap.py).
  trap='soft' : as 'hard', and in addition options in the SOFT trap are masked, with lower priority.

The trap state is taken where the settled reading already reads V: the end of the safety continuation, i.e. the
first decision of the next action round after everything the candidate set off has resolved. Choice pool, in order
(the first non-empty one is used):
    not look-ahead lethal, not static lethal, not hard trap, not soft trap      (soft only)
    not look-ahead lethal, not static lethal, not hard trap
    the parent's pool (not masked; else not look-ahead lethal; else all evaluated)
so the mask never chooses an option the parent would have masked, and changes nothing when every option is trapped
(the trap was entered earlier). With --prune, further ranked batches are evaluated while every evaluated option is
masked counting the trap tiers too (as the parent does for its own masks). The trap check is a pure function of the
state: no RNG is consumed, values and lethal flags are those of the parent.
"""
from __future__ import annotations

import random

import numpy as np

import value_agent2 as va
import defcon_trap as dt
from features2 import featurize
from twilight.observe import _opponent_hand_revealed
from value_agent_settled import SettledValueAgent

TRAP_MODES = ('off', 'diag', 'hard', 'soft')


class DefconSafeAgent(SettledValueAgent):
    name = 'value_greedy2_settled_trap'

    def __init__(self, value, seed: int = 0, *, trap: str = 'soft', settled: bool = True, **kw):
        if trap not in TRAP_MODES:
            raise ValueError(f'trap must be one of {TRAP_MODES}')
        if trap != 'off' and not settled:
            raise ValueError('the trap mask reads the state at the settled read point: needs settled=True')
        super().__init__(value, seed=seed, settled=settled, **kw)
        self.trap = trap
        self._traps: dict = {}
        self.n_trap_changed = 0     # decisions where the trap tiers changed the pool's best option
        self.n_trap_decisions = 0   # decisions where some evaluated option was trapped
        self.trap_log: list = []    # (step, decision type, chosen key, parent's choice key, n hard, n soft, n eval)

    # -- simulate: SettledValueAgent.simulate (settled=True) line for line + the trap state at the read point ------
    def simulate(self, game, action, mover, j, headline=None, safety: bool = False) -> dict:
        if self.trap == 'off':
            return super().simulate(game, action, mover, j, headline, safety)
        s = self.seeds(game, j)
        c = game.clone()
        used_hidden = va.hidden_headline(c.state, mover) is not None
        if s['hidden'] is not None and not self._peek_hidden:
            va.determinize(c, mover, random.Random(s['hidden']), headline)
        if s['dice'] is not None and not self._peek_dice:
            c.state.rng.seed(s['dice'])
        if not self.oracle_peek and not self._no_pin:
            va.add_pin(c)
        unseen0 = va._hidden_set(c.state, mover)
        shown0 = _opponent_hand_revealed(c.state, mover) is not None
        comp = self._agent(self.completer, s['completer'])
        rng0 = c.state.rng.getstate()
        seq0, turn0 = c.state.ar_sequence, c.state.turn
        c.step(action)
        n = 0
        while c.decision is not None and c.decision.player is mover and n < self.COMPLETE_STEPS:
            va.check_not_over(c)
            c.step(va._act(comp, c, c.decision)); n += 1
        va.check_not_over(c)
        exact = None if c.decision is not None else va.outcome(c.state, mover)
        used_rng = c.state.rng.getstate() != rng0
        used_hidden = (used_hidden or bool(unseen0 - va._hidden_set(c.state, mover))
                       or (not shown0 and _opponent_hand_revealed(c.state, mover) is not None))
        tie = bool(getattr(comp.rng, 'tie', False)) if hasattr(comp, 'rng') else False
        r = {'f': None, 'exact': exact, 'used_rng': used_rng, 'tie': tie, 'used_hidden': used_hidden,
             'lethal': exact == 0.0, 'cont_steps': 0, 's_rng': False, 's_tie': False, 's_hidden': False}
        self.n_reads += 1
        if c.decision is not None and c.state.ar_sequence == seq0 and c.state.turn == turn0:
            rng1 = c.state.rng.getstate(); unseen1 = va._hidden_set(c.state, mover)
            adv = va.Adversary(self._agent(self.mask_opponent, s['adversary']), mover)
            m = 0
            while (c.decision is not None and c.state.ar_sequence == seq0 and c.state.turn == turn0
                   and m < self.SAFETY_STEPS):
                va.check_not_over(c)
                d = c.decision
                c.step(va._act(comp if d.player is mover else adv, c, d)); m += 1
            r['cont_steps'] = m
            r['lethal'] = c.decision is None and c.state.winner is mover.opponent
            r['s_rng'] = c.state.rng.getstate() != rng1
            r['s_tie'] = bool(getattr(adv.base.rng, 'tie', False)) if hasattr(adv.base, 'rng') else False
            r['s_hidden'] = bool(unseen1 - va._hidden_set(c.state, mover))
            if c.decision is None:
                va_exact = va.outcome(c.state, mover)
            else:
                va.check_not_over(c)
                va_exact = None
            r['exact'] = va_exact
            self.n_settled_reads += 1
        # the trap state at the read point (pure: no RNG, no mutation)
        hard, soft, _ = dt.trap_state(c, mover)
        key = action.key
        h0, s0 = self._traps.get(key, (False, False))
        self._traps[key] = (h0 or hard, s0 or soft)
        r['f'] = featurize(c, mover)
        return r

    # -- choosing ---------------------------------------------------------------------------------------------------
    def _masked_tiers(self, ev_opts, leth, static):
        base_ok = np.array([not l and not static.get(a.key, False) for a, l in zip(ev_opts, leth)], bool)
        hard = np.array([self._traps.get(a.key, (False, False))[0] for a in ev_opts], bool)
        soft = np.array([self._traps.get(a.key, (False, False))[1] for a in ev_opts], bool)
        return base_ok, hard, soft

    def eval_plan_trap(self, ranked, static, lethal_of):
        """eval_plan, counting hard (and, in 'soft' mode, soft) traps as masked when deciding on a further batch."""
        size = self.prune or len(ranked)
        ev, leth, start = [], [], 0
        while start < len(ranked):
            batch = ranked[start:start + size]; start += size
            ev += batch; leth += list(lethal_of(batch))
            if self.rules != 'safe':
                break
            ok, hard, soft = self._masked_tiers(ev, leth, static)
            free = ok & ~hard & (~soft if self.trap == 'soft' else True)
            if free.any():
                break
        return ev, leth

    def act(self, game, decision):
        if self.trap == 'off':
            return super().act(game, decision)
        self.last = None; self.last_info = None
        if len(decision.options) == 1:
            return decision.options[0], None
        self._traps = {}
        allowed, ranked, static = self.prepare(game, decision)
        safety = self.rules == 'safe'
        vals = []

        def lethal_of(batch):
            r = self.evaluate(game, decision, batch, safety=safety)
            vals.extend(r['values'])
            return r['lethal']
        if self.trap == 'diag':
            ev_opts, leth = self.eval_plan(ranked, static, lethal_of)
        else:
            ev_opts, leth = self.eval_plan_trap(ranked, static, lethal_of)
        vals = np.array(vals); leth = np.array(leth, bool)
        parent_pool = self.choice_pool(ev_opts, leth, static, safety)
        pool = parent_pool
        ok, hard, soft = self._masked_tiers(ev_opts, leth, static)
        if safety and self.trap in ('hard', 'soft'):
            tiers = ([ok & ~hard & ~soft] if self.trap == 'soft' else []) + [ok & ~hard]
            for t in tiers:
                if t.any():
                    pool = np.flatnonzero(t)
                    break
        best = float(vals[pool].max())
        tied = [ev_opts[i] for i in pool if vals[i] >= best - 1e-9]
        a = self.rng.choice(tied)
        pbest = float(vals[parent_pool].max())
        ptied = {ev_opts[i].key for i in parent_pool if vals[i] >= pbest - 1e-9}
        if hard.any() or soft.any():
            self.n_trap_decisions += 1
            changed = a.key not in ptied
            self.n_trap_changed += int(changed)
            self.trap_log.append((len(game.history), decision.type.value, a.key, sorted(ptied)[0], int(hard.sum()),
                                  int(soft.sum()), len(ev_opts), bool(changed)))
        self.last = {o.key: float(x) for o, x in zip(ev_opts, vals)}
        self.last_traps = {o.key: self._traps.get(o.key, (False, False)) for o in ev_opts}
        self.last_detail = {'keys': [o.key for o in ev_opts], 'vals': vals.tolist(), 'leth': leth.tolist(),
                            'static': [bool(static.get(o.key, False)) for o in ev_opts], 'hard': hard.tolist(),
                            'soft': soft.tolist(), 'parent_pool': [int(i) for i in parent_pool],
                            'pool': [int(i) for i in pool], 'chosen': a.key}
        n_static = sum(static.get(o.key, False) for o in ev_opts)
        masked = sum(bool(l) or static.get(o.key, False) for o, l in zip(ev_opts, leth)) if safety else 0
        self.last_info = {'n_legal': len(decision.options), 'n_allowed': len(allowed), 'n_eval': len(ev_opts),
                          'n_lethal': int(leth.sum()) if safety else 0, 'n_static': int(n_static),
                          'all_lethal': bool(safety and masked == len(ev_opts))}
        note = f'V={best:.3f}, min {float(vals.min()):.3f}'
        if len(tied) > 1:
            note += f', {len(tied)} tied'
        if safety and (leth.any() or n_static):
            note += f', masked {masked}/{len(ev_opts)} (lookahead {int(leth.sum())}, static {n_static})'
        return a, note
