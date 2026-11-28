"""Value player with the SETTLED reading (2026-11-27, pre-registered in the settled-reading study).

SettledValueAgent(value, settled=True, ...) = value_agent2.ValueGreedyAgent2 except WHERE the value net is read.

  original (settled=False, step for step the parent class): execute the option, the completer answers the mover's
    consecutive decisions, and V is read at the FIRST decision that is not the mover's -- which, inside the mover's
    own action round, can be the opponent's choice in an event the mover has just triggered (an opponent event played
    for operations: The Voice of America's removals, Independent Reds' match, ...), or, at a headline, the
    opponent's headline pick (nothing resolved yet);
  settled (settled=True): when that first non-mover decision is still inside the same action round (same
    `ar_sequence`, same turn: the condition under which the --rules safe look-ahead continues), V is read at the END
    of that continuation instead -- the state at the first decision of the next action round (or of the next turn /
    the end of the game, whichever comes first), after every event of the round has resolved; for a headline: after
    both headline picks and both resolutions. The continuation is exactly the existing safety continuation: the
    mover's decisions by the completer (the same instance, so the same tie stream), the opponent's by
    Adversary(AGENTS[--mask-opponent]) (SafeGreedy that punishes DEFCON 1 the mover is blamed for), same seeds,
    at most SAFETY_STEPS steps. If the game ends in it, the exact outcome (1 / 0.5 / 0) is used. If the original
    read point is already in the next action round (the usual case) nothing changes.

Nothing else changes: pruning, which options are stochastic (k samples), common random numbers, masking (the lethal
verdict is the same continuation's), tie-breaking, notes. The only extra cost is one featurize per sample. The
settled reading needs the continuation, so it is run whenever settled=True even if rules != 'safe' (in the
experiment rules is always 'safe').

    import tsenv2; from value_agent_settled import SettledValueAgent
    ag = SettledValueAgent('/.../r2_Nplus_s0', seed=s, settled=True, rules='safe', prune=10, k=4, salt='a')
    # an ensemble: pass ensemble_player.EnsembleValue([...]) as `value`
"""
from __future__ import annotations

import random

import value_agent2 as va
from features2 import featurize
from twilight.observe import _opponent_hand_revealed


class SettledValueAgent(va.ValueGreedyAgent2):
    name = 'value_greedy2_settled'

    def __init__(self, value, seed: int = 0, *, settled: bool = True, **kw):
        super().__init__(value, seed=seed, **kw)
        self.settled = bool(settled)
        self.n_settled_reads = 0   # samples whose reading moved to the end of the round (diagnostics only)
        self.n_reads = 0

    def simulate(self, game, action, mover, j, headline=None, safety: bool = False) -> dict:
        if not self.settled:
            return super().simulate(game, action, mover, j, headline, safety)
        # == ValueGreedyAgent2.simulate (line for line) with the read moved to the end of the safety continuation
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
            # the settled read
            if c.decision is None:
                va_exact = va.outcome(c.state, mover)
            else:
                va.check_not_over(c)
                va_exact = None
            r['exact'] = va_exact
            self.n_settled_reads += 1
        r['f'] = featurize(c, mover)
        return r
