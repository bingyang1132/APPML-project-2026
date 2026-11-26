"""Hand-written linear position evaluation (independent of V): P(side wins) = sigmoid(z / s(turn)).

Everything is read from `observe(state, side)` (the side's legal view) plus the public engine round count, so the
evaluation uses no hidden information. z is in victory-point equivalents, from `side`'s point of view:

| term | value | weight | why |
|---|---|---|---|
| vp | VP track (signed for side) | 1.0 | the score itself |
| region preview | sum over the 7 scoring regions of net VP if scored now (Europe control = +-15) x w_r | w_r below | what the board is worth when the card comes |
| battlegrounds | my battlegrounds controlled - theirs (6 big regions) | 0.35 | durable: count in every later scoring, coup targets |
| countries | my controlled countries - theirs (6 big regions) | 0.12 | presence / domination thresholds, access |
| milops | -(DEFCON - my milops)+ x f_me + (DEFCON - their milops)+ x f_opp | 1.0 x f | the turn-end VP penalty; f = 1 with no round left, 0.45 otherwise |
| space | my space box - theirs | 0.45 | VP awards already banked + abilities ahead |
| china | +1 (face up 1.5 / face down 1.0) if mine, - if theirs | 1.0 | a 4-ops card (5 in Asia) and the final +1 VP |
| hand ops | my hand's usable ops - opponent hand size x mean ops of unseen non-scoring cards | 0.12 | tempo: more / bigger cards to play |
| enemy events | ops of opponent-event cards in my hand | -0.10 | playing them triggers the opponent's event |
| scoring overload | 1 if I hold more scoring cards than rounds left | -15 | holding one at the turn end loses |

Region weight w_r = card_w + final_w, capped at 1: card_w = 0.7 if the region's scoring card is in my hand (it
will be scored soon), 0.35 if it is unseen and its stage is in the deck, 0.15 if it is in the discard pile or its
stage is not dealt yet (comes back later), 0 if removed (Southeast Asia after use); final_w = 0.05 + 0.055 x
(turn - 1) for the six regions of the final scoring (0.55 on turn 10). Scale s(turn) = 2.5 + 0.7 x (10 - turn):
a lead in VP equivalents is worth more late (fewer swings left); s = 8.8 on turn 1, 2.5 on turn 10.

The weights are set by hand from the rules (scoring tables, penalties) and the VP scale of a typical game; they are
not fitted to game outcomes.
"""
from __future__ import annotations

import math

import numpy as np
from twilight.data import CARDS
from twilight.enums import AUTO_VICTORY, Region, Side, Stage, SCORING_REGIONS
from twilight.observe import observe

BIG6 = (Region.EUROPE, Region.ASIA, Region.MIDDLE_EAST, Region.AFRICA, Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA)
SCORING_CARD = {CARDS[n].scoring_region: n for n in CARDS if CARDS[n].is_scoring}
TERMS = ('vp', 'region', 'bg', 'countries', 'milops', 'space', 'china', 'hand_ops', 'enemy_events', 'overload')
W = np.array([1.0, 1.0, 0.35, 0.12, 1.0, 0.45, 1.0, 0.12, -0.10, -15.0])


def _rounds_left(game, side) -> int:
    import value_agent2 as va
    return va.rounds_after(game, side)


def terms(game, side: Side) -> tuple[np.ndarray, int]:
    st = game.state
    obs = observe(st, side, game.decision)
    turn = obs.turn
    hand = set(obs.hand)
    unseen = set(obs.unseen)
    stages = st.stages_in_deck
    views = {v.region: v for v in obs.regions}
    final_w = 0.05 + 0.055 * max(0, turn - 1)
    region = 0.0
    for r in SCORING_REGIONS:
        v = views.get(r)
        if v is None:
            continue
        net = v.net_vp_for_observer
        if abs(net) >= AUTO_VICTORY // 2:
            net = 15 if net > 0 else -15
        card = SCORING_CARD.get(r)
        if card in hand:
            cw = 0.7
        elif card in unseen:
            cw = 0.35 if CARDS[card].stage in stages else 0.15
        elif card in obs.removed:
            cw = 0.0
        elif CARDS[card].stage not in stages:
            cw = 0.15
        else:  # discard pile (or in play)
            cw = 0.15
        w = cw + (final_w if r in BIG6 else 0.0)
        region += min(1.0, w) * net
    me, op = int(side), int(side.opponent)
    bg = sum(views[r].battlegrounds[me] - views[r].battlegrounds[op] for r in BIG6 if r in views)
    ctry = sum(views[r].countries[me] - views[r].countries[op] for r in BIG6 if r in views)
    left_me, left_op = _rounds_left(game, side), _rounds_left(game, side.opponent)
    req = obs.military_ops_required
    pen_me = max(0, req - obs.military_ops[me]) * (1.0 if left_me == 0 else 0.45)
    pen_op = max(0, req - obs.military_ops[op]) * (1.0 if left_op == 0 else 0.45)
    milops = -pen_me + pen_op
    space = obs.space_race[me] - obs.space_race[op]
    cval = 1.5 if obs.china_card_face_up else 1.0
    china = cval if obs.china_card_owner is side else -cval
    plain = [c for c in obs.hand if c != 'The China Card' and not CARDS[c].is_scoring]
    my_ops = sum(CARDS[c].ops for c in plain)
    pool = [CARDS[c].ops for c in unseen if not CARDS[c].is_scoring]
    mean_ops = (sum(pool) / len(pool)) if pool else 2.3
    hand_ops = my_ops - obs.opponent_hand_size * mean_ops
    enemy = sum(CARDS[c].ops for c in plain if CARDS[c].side is side.opponent)
    n_scoring = sum(1 for c in obs.hand if CARDS[c].is_scoring)
    overload = 1.0 if n_scoring > left_me and st.phase.value == 'action_round' else 0.0
    x = np.array([obs.vp, region, bg, ctry, milops, space, china, hand_ops, enemy, overload], dtype=np.float64)
    return x, turn


def scale(turn: int) -> float:
    return 2.5 + 0.7 * (10 - min(10, max(1, turn)))


class LinearLeaf:
    kind = 'linear'
    name = 'linear'

    def row(self, game, side):
        x, turn = terms(game, side)
        return np.concatenate([x, [turn]])

    def predict(self, rows) -> np.ndarray:
        R = np.stack(rows)
        z = R[:, :-1] @ W
        s = np.array([scale(int(t)) for t in R[:, -1]])
        return 1.0 / (1.0 + np.exp(-z / s))

    def of_game(self, game, side) -> float:
        if game.decision is None:
            w = game.state.winner
            return 0.5 if w is None else (1.0 if w is side else 0.0)
        return float(self.predict([self.row(game, side)])[0])
