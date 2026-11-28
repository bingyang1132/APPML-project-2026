"""The forced-play DEFCON trap (2026-11-27, the trap-mask study): rules-based, card-agnostic.

A player must play a card in every action round while it holds one (it cannot pass). At DEFCON <= 2 a hand card is
POISON for the mover if playing it in any way but the space race loses the game at once: an opponent-event card whose
event fires whatever the operations use and, with the mover as phasing player, takes DEFCON to 1 or otherwise ends
the game (CIA Created / Lone Gunman: the opponent's free coup in a battleground; Duck and Cover / We Will Bury You:
the degrade itself; Five-Year Plan holding such a card: the random discard ...). Whether a card is poison is read
from SafeGreedy's static `event_threat` (the same rule set the static mask already uses), not from a card list.

Outlets for poison: the space race (attempts left this turn, the card's ops >= the next box's requirement), UN
Intervention played with it (the event is cancelled), and keeping it in hand past the turn end (only cards that are
left over once every remaining action round has been filled). With r action rounds still to play this turn, S safe
playable cards (China Card included when face up), P poison cards, u = 1 if UN Intervention can absorb one, and
s = poison cards the space race can still take:

    forced = max(0, min(r - min(|S|, r), |P| - u) - s)

forced > 0 means that, whatever the mover does, it will have to play a poison card later this turn and lose (the
opponent, as the phasing player's victim, takes the free DEFCON 1). Two states:

  HARD: DEFCON <= 2 now and forced > 0 (DEFCON does not improve within a turn).
  SOFT: DEFCON == 3, the opponent still has an action round this turn (in which a battleground coup takes DEFCON
        to 2 on its own round, which is safe for it), and forced > 0 counted at DEFCON 2 -- assuming the opponent
        does so at its first chance; if the mover picks first (USSR after the headlines), that pick may dump one
        poison card at DEFCON 3 first.

Board-agnostic: whether a coup target exists is not looked at (see poison_cards), so the trap depends only on the
hand, DEFCON, the action rounds left and the space race -- not on where influence stands.

Pure functions of the state (no RNG, no engine mutation).
"""
from __future__ import annotations

from twilight import Side
from twilight.data import CARDS
from twilight.enums import Phase
from twilight.decisions import DecisionType

import safe_greedy as sg
import value_agent2 as va

UN = 'UN Intervention'


def _any_target(*_a, **_k) -> bool:
    return True


def poison_cards(game, me: Side, defcon: int) -> list[str]:
    """Hand cards of `me` that it cannot play except to the space race without losing at once at DEFCON `defcon`.

    Board-agnostic for coups: an event that grants the opponent a coup counts as able to degrade DEFCON whether or
    not a battleground target exists right now (sg.degrading_coup_possible is replaced by "True" for the duration of
    the call). Otherwise the trap would depend on where the mover has placed influence, and the mask would reward
    keeping influence out of Africa / Latin America battlegrounds -- the mover will place there later anyway."""
    st = game.state
    out = []
    saved = sg.degrading_coup_possible
    sg.degrading_coup_possible = _any_target
    try:
        for c in st.hands[me]:
            card = CARDS[c]
            if card.is_scoring or card.side is not me.opponent:
                continue  # own / neutral cards can be played for operations without their event
            t = sg.event_threat(game, c, me.opponent, me, me, 0, defcon)
            if sg.lethal_threat(defcon, t) or t >= sg.ALWAYS:
                out.append(c)
    finally:
        sg.degrading_coup_possible = saved
    return out


def _space_ok(game, me: Side, cards) -> int:
    st = game.state
    from twilight import spacerace
    box = spacerace.next_box(st.space_race[me])
    if box is None:
        return 0
    left = spacerace.attempts_allowed(st.space_race, me) - st.space_attempts[me]
    if left <= 0:
        return 0
    n = sum(1 for c in cards if game.effective_ops(c, me) >= box.ops_required)
    return min(left, n)


def forced_count(game, me: Side, defcon: int, dump: int = 0) -> dict:
    """forced (see the module docstring); `dump` = picks the mover still makes before DEFCON can reach `defcon`
    (each assumed to get rid of one poison card safely)."""
    st = game.state
    r = va.rounds_after(game, me)
    if game.decision is not None and game.decision.player is me and game.decision.type in (
            DecisionType.PLAY_CARD, DecisionType.HEADLINE) and st.phase is Phase.ACTION_ROUND:
        r += 1  # the mover is about to pick this round's card itself (rounds_after excludes the current round)
    P = poison_cards(game, me, defcon)
    hand = list(st.playable_hand(me))
    S = [c for c in hand if c not in P and not CARDS[c].is_scoring]
    # scoring cards are safe to play (B1 forces them anyway); count them as safe plays
    S += [c for c in hand if CARDS[c].is_scoring]
    u = 1 if (UN in S and P) else 0
    s = _space_ok(game, me, P)
    d = min(dump, r, len(P))
    r2, p2 = r - d, len(P) - d
    m = r2 - min(len(S), r2)
    forced = max(0, min(m, p2 - u) - s)
    return {'forced': forced, 'r': r, 'P': P, 'n_safe': len(S), 'un': u, 'space': s, 'dump': d}


def _opp_can_coup_down(game, me: Side) -> bool:
    """The opponent still has an action round this turn (to coup a battleground at DEFCON 3, taking it to 2)."""
    st = game.state
    opp = me.opponent
    d = game.decision
    has_round = va.rounds_after(game, opp) > 0 or (
        d is not None and d.player is opp and d.type is DecisionType.PLAY_CARD and st.phase is Phase.ACTION_ROUND)
    return has_round   # board-agnostic, as in poison_cards: a battleground coup at DEFCON 3 is assumed available


def trap_state(game, me: Side) -> tuple[bool, bool, dict | None]:
    """(hard, soft, detail) for `me` at the current state; (False, False, None) when the game is over or the turn
    is ending."""
    st = game.state
    if game.decision is None or st.phase in (Phase.TURN_END, Phase.GAME_OVER) or st.is_over:
        return False, False, None
    if st.defcon <= 2:
        f = forced_count(game, me, st.defcon)
        return f['forced'] > 0, False, f
    if st.defcon == 3:
        d = game.decision
        # the mover to pick next (after the headlines, or with an extra round): it gets one more pick at DEFCON 3
        # before the opponent can take DEFCON to 2, and may use it to dump a poison card
        first = int(d.player is me and d.type is DecisionType.PLAY_CARD and st.phase is Phase.ACTION_ROUND)
        f = forced_count(game, me, 2, dump=first)
        if f['forced'] > 0 and _opp_can_coup_down(game, me):
            return False, True, f
        return False, False, f
    return False, False, None
