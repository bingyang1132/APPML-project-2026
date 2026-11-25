"""SafeGreedy v2: ts-env's GreedyAgent with its self-inflicted losses removed, for the fixed engine.

Written against the ``rules-fix`` engine (ts-env-rules, 2026-11-25). Greedy (twilight/baselines.py)
loses most of its games by ending them itself. This agent keeps greedy's policy everywhere except
where an option can make *the agent itself* lose on the spot. "On the spot" covers:

* DEFCON 1 with the blame on the agent. Under the fixed engine the **phasing player** loses
  (rule 8.1.3), whoever moved the marker: the agent's own coups and events, but also an opponent's
  coup or choice the agent's card play hands them (CIA Created / Lone Gunman / Ortega / Tear Down
  This Wall / Junta played for operations or headlined, Grain Sales, Star Wars, Missile Envy,
  Five-Year Plan, an Olympic boycott, a Summit win, How I Learned set to 1 by the opponent);
* a coup while the opponent's Cuban Missile Crisis stands (any coup, any round);
* Wargames ended while not ahead, or its "give 6 VP and go on" option when that reaches 20;
* the opponent reaching 20 VP during the agent's round because of what the agent played (an
  opponent event fired for operations or headlined, a scoring card, a US war card under Flower
  Power, a US coup under Yuri and Samantha), and Europe Scoring played into the opponent's control;
* a scoring card held at the end of the turn (Ask Not draws, headline planning).

``punish`` (default on): when the *opponent* is the phasing player and hands the agent a move that
drops DEFCON to 1 (a battleground coup at DEFCON 2 from their CIA Created / Lone Gunman / Grain Sales
/ ..., a boycott of their Olympic Games, a Summit degrade, How I Learned to 1, a lethal Star Wars or
Missile Envy pick), the agent takes it. With ``punish=False`` the agent never takes DEFCON to 1 at
all, whoever would be blamed (greedy's own intent).

``milops`` (default on): greedy refuses every coup at DEFCON 2 and so takes the military operations
shortfall every DEFCON 2 turn; the agent instead allows a coup at DEFCON <= 2 into a target that does
not move DEFCON, valued like greedy's coup at DEFCON 3+ (2.5), while it is short of the requirement.

Two layers, as in v1:

1. Static rules (always on, cheap): ``event_threat()`` gives the largest DEFCON drop blamed on the
   phasing player that resolving an event can cause through anything but the phasing player's own
   later choices (those are masked separately), at a given DEFCON, from only what the mover can see;
   9 means "lethal whatever the DEFCON" (an opponent How I Learned / winning Wargames / 20 VP).
2. A clone check (``clone_defcon``, default 2; also when the opponent is within ``vp_margin`` VP of
   20): options that fire an event are replayed on clones to the end of the agent's action round,
   the agent's own later choices by the static agent and the opponent's by a *punishing* static
   SafeGreedy; an option after which the agent has lost is masked. Fair: hidden cards are
   redistributed and the dice reseeded from a hash first.

Use: ``SafeGreedyAgent(seed=0)``; ``act(game, decision) -> (Action, note)`` like greedy.
"""
from __future__ import annotations

import hashlib
import inspect
import random
import re

from twilight import rules
from twilight.baselines import GreedyAgent, degrades_defcon
from twilight.data import CARDS, COUNTRIES, COUNTRY_ORDER, REGION_COUNTRIES
from twilight.decisions import ActionKind, DecisionType
from twilight.enums import AUTO_VICTORY, OpsUse, Phase, Region, Side
from twilight.events.helpers import adjacent_to
from twilight.observe import _opponent_hand_revealed, _unseen_cards, observe
from twilight.state import VP_LIMIT

LETHAL = -200.0  # below greedy's own -100 "discouraged", so a merely discouraged card still beats a lethal one
WIN = 5000.0     # an immediate win handed over by the opponent (punish)
AVOID = -100.0   # nopunish: a DEFCON 1 the opponent would be blamed for, avoided like greedy would
ALWAYS = 9       # event_threat value for "loses whatever the DEFCON"

#: events that lower DEFCON by one whoever resolves them (blame: the phasing player)
DIRECT_DEGRADE = {"Duck and Cover": 1, "We Will Bury You": 1, "Soviets Shoot Down KAL-007": 1}

ALL = tuple(n for n in COUNTRY_ORDER if not COUNTRIES[n].superpower)
LATAM = tuple(REGION_COUNTRIES[Region.CENTRAL_AMERICA]) + tuple(REGION_COUNTRIES[Region.SOUTH_AMERICA])
EUROPE = tuple(REGION_COUNTRIES[Region.EUROPE])
NICARAGUA_ADJ = tuple(adjacent_to("Nicaragua"))

#: events that give their (fixed) owner, or the actor of a neutral one, a coup: (owner or None, pool, free)
COUP_GRANTS = {
    "CIA Created": (Side.USA, ALL, False),
    "Lone Gunman": (Side.USSR, ALL, False),
    "Ortega Elected in Nicaragua": (Side.USSR, NICARAGUA_ADJ, True),
    "Tear Down This Wall": (Side.USA, EUROPE, True),
    "Junta": (None, LATAM, True),
    "UN Intervention": (None, ALL, False),
}

#: VP an event gives its owner (actor for a neutral card), upper bound; see _vp_gain for the variable ones
FIXED_VP = {
    "Kitchen Debates": 2, "Nixon Plays The China Card": 2, "Special Relationship": 2, "Camp David Accords": 1,
    "The Iron Lady": 1, "An Evil Empire": 1, "Defectors": 1, "Soviets Shoot Down KAL-007": 2, "Glasnost": 2,
    "We Will Bury You": 3, "Willy Brandt": 1, "Pershing II Deployed": 1, "U2 Incident": 1,
    "Cultural Revolution": 1, "Korean War": 2, "Arab-Israeli War": 2, "Brush War": 1, "Indo-Pakistani War": 2,
    "Iran-Iraq War": 2, "Arms Race": 3, "Captured Nazi Scientist": 3, "One Small Step...": 3,
}
OPEC_COUNTRIES = ("Egypt", "Iran", "Libya", "Saudi Arabia", "Iraq", "Gulf States", "Venezuela")
WAR_CARDS = ("Arab-Israeli War", "Korean War", "Brush War", "Indo-Pakistani War", "Iran-Iraq War")


def _h(*parts) -> int:
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), "big")


class _TieRng(random.Random):
    tie = False

    def choice(self, seq):
        if len(seq) > 1:
            self.tie = True
        return super().choice(seq)


# --------------------------------------------------------------------------- #
# What the mover can see
# --------------------------------------------------------------------------- #

def possible_hand(state, holder: Side, viewer: Side) -> list[str]:
    """Cards *holder*'s hand may contain, as *viewer* sees it."""
    if holder is viewer:
        return list(state.hands[holder])
    shown = _opponent_hand_revealed(state, viewer)
    if shown is not None:
        return list(shown)
    return list(_unseen_cards(state, viewer))


def blame_of(state, me: Side) -> Side:
    """Who loses if DEFCON reaches 1 now: the phasing player (or headliner), else *me*."""
    return state.phasing_player if state.phasing_player is not None else me


def opponent_crisis(state, me: Side) -> bool:
    """The opponent's Cuban Missile Crisis is in effect: any coup by *me* loses."""
    eff = state.effects.get("Cuban Missile Crisis")
    return eff is not None and eff.owner is me.opponent


def pending_vp(state, side: Side) -> int:
    """VP *side* is about to score whatever is chosen now: We Will Bury You's 3 VP fall due in this US action
    round as soon as the US commits to anything but UN Intervention (or a card that can fetch it)."""
    if side is not Side.USSR or state.phasing_player is not Side.USA or state.phase is not Phase.ACTION_ROUND:
        return 0
    from twilight.events.mid_war import WE_WILL_BURY_YOU
    return 3 if any(t.kind == WE_WILL_BURY_YOU and t.player is Side.USA for t in state.deferred) else 0


def near_win(state, side: Side, gain: int) -> bool:
    return gain > 0 and state.vp_for(side) + pending_vp(state, side) + gain >= VP_LIMIT


# --------------------------------------------------------------------------- #
# Coups the rules allow
# --------------------------------------------------------------------------- #

def coup_allowed(state, coupper: Side, name: str, defcon: int, free: bool) -> bool:
    """rules.can_coup at an arbitrary DEFCON (*free*: an event's coup in a named region ignores geography)."""
    if state.inf(coupper.opponent, name) == 0:
        return False
    if not free and any(r in rules.DEFCON_RESTRICTED[max(1, min(5, defcon))] for r in COUNTRIES[name].regions):
        return False
    return rules._extra_operation_restrictions_allow(state, coupper, name, coup=True)


def coup_degrades(state, coupper: Side, name: str, free: bool) -> bool:
    """A coup in *name* moves DEFCON (battleground, and not a US ops coup under Nuclear Subs)."""
    if not COUNTRIES[name].battleground:
        return False
    return not (coupper is Side.USA and not free and state.in_play("Nuclear Subs", owner=Side.USA))


def degrading_coup_possible(state, coupper: Side, pool, defcon: int, free: bool) -> bool:
    eff = state.effects.get("Cuban Missile Crisis")
    if eff is not None and eff.owner is coupper.opponent:
        return False  # the coup would lose the coupper the game first
    return any(coup_allowed(state, coupper, n, defcon, free) and coup_degrades(state, coupper, n, free)
               for n in pool)


# --------------------------------------------------------------------------- #
# Static threat of an event
# --------------------------------------------------------------------------- #

def wargames_wins(state, actor: Side) -> bool:
    """Whether *actor* ending the game with Wargames (opponent +6 VP) would win it."""
    after = state.vp_for(actor) - 6
    return after > 0


def _event_actor(name: str, default: Side) -> Side:
    side = CARDS[name].side
    return default if side is None else side


def _vp_gain(game, name: str, actor: Side, beneficiary: Side, defcon: int) -> int:
    """Upper bound of the VP *beneficiary* gets from *actor* resolving *name* (not counting chains)."""
    st = game.state
    if name in ("Summit", "Olympic Games"):
        return 2  # whoever wins the roll
    if beneficiary is not actor:
        return 0
    if name in FIXED_VP:
        return FIXED_VP[name]
    if name == "Duck and Cover":
        return 5 - max(1, defcon - 1)
    if name == "Nuclear Test Ban":
        return max(0, defcon - 2)
    if name == "OPEC":
        return sum(rules.controls(st, Side.USSR, n) for n in OPEC_COUNTRIES)
    if name == "Alliance for Progress":
        return sum(rules.controls(st, Side.USA, n) and COUNTRIES[n].battleground for n in LATAM)
    if name == "Reagan Bombs Libya":
        return st.inf(Side.USSR, "Libya") // 2
    return 0


def event_threat(game, name: str, actor: Side, phasing: Side, viewer: Side, depth: int = 0,
                 defcon: int | None = None) -> int:
    """Largest DEFCON drop blamed on *phasing* that resolving *name*'s event (implemented by *actor*)
    can cause at DEFCON *defcon* (default: now), counting everything but *phasing*'s own later choices
    (masked separately). ALWAYS (9) = loses whatever the DEFCON (an opponent's How I Learned, a winning
    Wargames, the opponent reaching 20 VP). Uses only what *viewer* can see."""
    st = game.state
    d = st.defcon if defcon is None else defcon
    if depth > 2 or CARDS[name].is_scoring:
        return 0
    try:
        if not game._event_is_playable(name, actor):
            return 0
    except Exception:  # a playability predicate that needs context we do not have: assume playable
        pass
    opp = phasing.opponent
    if near_win(st, opp, _vp_gain(game, name, actor, opp, d)):
        return ALWAYS
    if name in DIRECT_DEGRADE:
        return DIRECT_DEGRADE[name]
    if name == "Wargames":
        return ALWAYS if (actor is not phasing and d == 2 and wargames_wins(st, actor)) else 0
    if name == "Olympic Games":
        return 1 if actor is phasing else 0  # the boycott is the non-sponsor's choice
    if name == "Summit":
        return 1  # whoever wins may degrade; the phasing player's own choice is masked
    if name == "How I Learned to Stop Worrying":
        return ALWAYS if actor is not phasing else 0
    if name == "Five-Year Plan":
        pool = [c for c in possible_hand(st, Side.USSR, viewer) if c != name]
        return max([event_threat(game, c, Side.USA, phasing, viewer, depth + 1, d)
                    for c in pool if CARDS[c].side is Side.USA] or [0])
    if name == "Missile Envy":
        giver = actor.opponent
        pool = [c for c in possible_hand(st, giver, viewer) if CARDS[c].ops > 0 and c != name]
        if giver is viewer or _opponent_hand_revealed(st, viewer) is not None:
            best = max([game.effective_ops(c, giver) for c in pool] or [0])
            pool = [c for c in pool if game.effective_ops(c, giver) == best]
        t = 0
        for c in pool:
            if CARDS[c].event_belongs_to(actor):
                t = max(t, event_threat(game, c, actor, phasing, viewer, depth + 1, d))
            elif actor is not phasing and degrading_coup_possible(st, actor, ALL, d, False):
                t = max(t, 1)  # the taker spends an opponent card's ops: a coup
        return t
    if name == "Grain Sales to Soviets":
        if actor is phasing:
            return 0  # its own play-or-return choice is masked
        t = 1 if degrading_coup_possible(st, Side.USA, ALL, d, False) else 0  # ops of either card
        for c in possible_hand(st, Side.USSR, viewer):
            if CARDS[c].is_scoring:
                continue
            if CARDS[c].event_belongs_to(Side.USA):
                t = max(t, event_threat(game, c, Side.USA, phasing, viewer, depth + 1, d))
            else:  # a USSR event the US plays for operations fires for the USSR, the US choosing to do it
                t = max(t, event_threat(game, c, Side.USSR, phasing, viewer, depth + 1, d))
        return t
    if name == "Star Wars":
        if actor is phasing:
            return 0  # its own pick is masked
        pool = [c for c in st.discard if not CARDS[c].is_scoring]
        return max([event_threat(game, c, _event_actor(c, actor), phasing, viewer, depth + 1, d)
                    for c in pool] or [0])
    if name in COUP_GRANTS and actor is not phasing:
        _, pool, free = COUP_GRANTS[name]
        return 1 if degrading_coup_possible(st, actor, pool, d, free) else 0
    return 0


def lethal_threat(d: int, threat: int) -> bool:
    return threat > 0 and d - threat <= 1


_RELEVANT_CALLS = re.compile(r"degrade_defcon|change_defcon|_resolve_event|play_card\(|free_coup|operations\(|"
                             r"\.coup\(|finish\(")
_RELEVANT: dict[str, bool] = {}


def defcon_relevant(name: str) -> bool:
    """Whether *name*'s event handler can move DEFCON, grant a coup, set off another card or end the game
    (it, or a helper of its own module that it calls, one level deep, calls one of the functions in
    _RELEVANT_CALLS). Read from the engine source, so it follows the engine."""
    if name not in _RELEVANT:
        from twilight.events import handler_for
        h = handler_for(name)
        if h is None:
            _RELEVANT[name] = False
        else:
            try:
                src = inspect.getsource(h)
                mod = inspect.getmodule(h)
                for fn in set(re.findall(r"\b(_?[a-z]\w*)\(", src)):
                    f = getattr(mod, fn, None)
                    if inspect.isfunction(f) and f is not h and f.__module__ == mod.__name__:
                        src += inspect.getsource(f)
                _RELEVANT[name] = bool(_RELEVANT_CALLS.search(src))
            except (OSError, TypeError):
                _RELEVANT[name] = True
    return _RELEVANT[name]


def determinize(game, observer: Side, rng: random.Random) -> None:
    """Redistribute, in place on a clone, the cards *observer* cannot see between the opponent's
    hand and the draw pile (same idea as ts-eval/oracle/value_agent.py, without the headline part)."""
    st = game.state
    opp = observer.opponent
    hand = st.hands[opp]
    unseen = set(_unseen_cards(st, observer))
    known = _opponent_hand_revealed(st, observer) is not None
    keep = sorted(c for c in hand if known or c not in unseen or c == st.must_play.get(int(opp)))
    deck_known = [(i, c) for i, c in enumerate(st.deck) if c not in unseen]
    free = sorted([c for c in hand if c not in keep] + [c for c in st.deck if c in unseen])
    n_hand = len(hand) - len(keep)
    rng.shuffle(free)
    hand[:] = keep + free[:n_hand]
    deck = free[n_hand:]
    for i, c in deck_known:
        deck.insert(i, c)
    st.deck[:] = deck


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #

class SafeGreedyAgent(GreedyAgent):
    name = "safe_greedy"

    #: atomic steps a clone check may take inside one action round before giving up
    CLONE_CAP = 200

    def __init__(self, seed: int = 0, clone_defcon: int = 2, clone_k: int = 3, max_checks: int = 4,
                 punish: bool = True, milops: bool = True, vp_margin: int = 8) -> None:
        super().__init__(seed=seed)
        self.seed = seed
        self.clone_defcon = clone_defcon  # 0 disables the clone layer
        self.clone_k = max(1, clone_k)
        self.max_checks = max_checks
        self.punish = punish
        self.milops = milops
        self.vp_margin = vp_margin  # clone check also when the opponent is this close to 20 VP (0: off)
        self.stats = {"clone_checks": 0, "clone_rejects": 0, "clones": 0, "punish": 0}
        self._last_use = None  # (history length, card, use) of my last CARD_USE answer

    # -- policy ----------------------------------------------------------- #

    def act(self, game, decision):
        side = decision.player
        obs = observe(game.state, side, decision)
        scored = [(self._value(game, decision, side, a, obs), a) for a in decision.options]
        note_extra = ""
        st = game.state
        if (self.clone_defcon and len(scored) > 1
                and (st.defcon <= self.clone_defcon
                     or (self.vp_margin and st.vp_for(side.opponent) >= VP_LIMIT - self.vp_margin))
                and decision.type in (DecisionType.PLAY_CARD, DecisionType.CARD_USE)
                and (decision.type is DecisionType.PLAY_CARD or "card" in decision.context)
                and blame_of(st, side) is side):
            scored, note_extra = self._clone_mask(game, decision, scored)
        self.last_scores = scored
        best = max(s for s, _ in scored)
        if best >= WIN:
            self.stats["punish"] += 1
        tied = [a for s, a in scored if s == best]
        chosen = self.rng.choice(tied)
        if decision.type is DecisionType.CARD_USE:
            self._last_use = (len(game.history), decision.context.get("card"), chosen.value)
        runners_up = sorted((s for s, _ in scored if s < best), reverse=True)[:1]
        margin = f", next best {runners_up[0]:.1f}" if runners_up else ""
        note = f"scored {best:.1f}{margin}"
        if best <= -50:
            note = f"all options look losing ({best:.1f}); {note}"
        elif len(tied) > 1:
            note += f", {len(tied)} tied so picked at random"
        return chosen, note + note_extra

    # -- clone layer ------------------------------------------------------- #

    def _clone_mask(self, game, decision, scored):
        """Check options best-first on clones; mask the ones that lose the agent the game."""
        order = sorted(range(len(scored)), key=lambda i: -scored[i][0])
        scored = list(scored)
        rejected = []
        safe_score = None
        checked = set()
        replays = 0
        vp_close = bool(self.vp_margin) and game.state.vp_for(decision.player.opponent) >= VP_LIMIT - self.vp_margin
        for i in order:
            s, a = scored[i]
            if s <= LETHAL or (safe_score is not None and s < safe_score):
                break
            fires = self._fires_event(game, decision, a, vp_close)
            if fires and replays >= self.max_checks:
                break
            checked.add(i)
            if not fires:
                if safe_score is None:
                    safe_score = s
                continue
            self.stats["clone_checks"] += 1
            replays += 1
            if self._loses(game, decision, a):
                self.stats["clone_rejects"] += 1
                scored[i] = (LETHAL - 1.0, a)
                rejected.append(a.key)
            elif safe_score is None:
                safe_score = s
        if safe_score is not None:  # unchecked options tied with the best safe one: drop them from the tie
            scored = [(x - 1e-6 if (j not in checked and x == safe_score) else x, a)
                      for j, (x, a) in enumerate(scored)]
        return scored, (f"; clone-masked {rejected}" if rejected else "")

    @staticmethod
    def _fires_event(game, decision, action, vp_close: bool = False) -> bool:
        """Whether a card event that matters can fire in the rest of this action round after *action*.
        Influence, realignment and space never move DEFCON, and coups are covered by the static rules."""
        me = decision.player
        relevant = (lambda n: True) if vp_close else defcon_relevant
        if action.kind is ActionKind.PASS:
            return False
        if decision.type is DecisionType.PLAY_CARD:
            if action.kind is not ActionKind.CARD:
                return False
            c = CARDS[action.value]
            if c.is_scoring:
                return False
            return (c.side is me.opponent and relevant(action.value)
                    and game._event_is_playable(action.value, me.opponent))
        card = decision.context.get("card")
        if card is None or not relevant(card):
            return False
        use = OpsUse(action.value)
        if use is OpsUse.EVENT:
            return True
        if use in (OpsUse.SPACE, OpsUse.DISCARD):
            return False
        c = CARDS[card]
        return c.side is me.opponent and game._event_is_playable(card, me.opponent)

    def _loses(self, game, decision, action) -> bool:
        me = decision.player
        step = len(game.history)
        for j in range(self.clone_k):
            c = game.clone()
            self.stats["clones"] += 1
            unseen0 = set(c.state.hands[me.opponent]) | set(c.state.deck)
            determinize(c, me, random.Random(_h("hidden", game.seed, step, j)))
            c.state.rng.seed(_h("dice", game.seed, step, j))
            mine = SafeGreedyAgent(seed=0, clone_defcon=0, punish=self.punish, milops=self.milops)
            mine.rng = _TieRng(_h("me", game.seed, step, j))
            if decision.type is DecisionType.CARD_USE:
                mine._last_use = (len(c.history), decision.context.get("card"), action.value)
            opp = SafeGreedyAgent(seed=0, clone_defcon=0, punish=True, milops=self.milops)
            opp.rng = _TieRng(_h("opp", game.seed, step, j))
            s0 = c.state.rng.getstate()
            seq0, turn0, phase0 = c.state.ar_sequence, c.state.turn, c.state.phase
            log0 = len(c.state.log)
            c.step(action)
            n = 0
            while (c.decision is not None and n < self.CLONE_CAP and c.state.ar_sequence == seq0
                   and c.state.turn == turn0 and c.state.phase == phase0):
                agent = mine if c.decision.player is me else opp
                c.step(agent.act(c, c.decision)[0])
                n += 1
            st = c.state
            if st.is_over and st.winner is me.opponent:
                # a loss at the end of the turn (military operations, a held scoring card) happens whatever
                # this option is; only an ending inside the action round counts against it
                if not any(e.text.startswith(("military ops", "--- final scoring")) for e in st.log[log0:]):
                    return True
            stochastic = (st.rng.getstate() != s0 or opp.rng.tie
                          or bool(unseen0 - (set(st.hands[me.opponent]) | set(st.deck))))
            if not stochastic:
                break
        return False

    # -- scoring ---------------------------------------------------------- #

    def _drop_value(self, blame: Side, me: Side, base: float) -> float:
        """Value of an option that takes DEFCON to 1 now: lethal if the blame is mine, a win if the
        opponent's (punish) or avoided (nopunish)."""
        if blame is me:
            return LETHAL
        return WIN if self.punish else AVOID

    def _value(self, game, decision, side, action, obs=None):
        st = game.state
        if obs is None:
            obs = observe(st, side, decision)
        t = decision.type
        if action.kind is ActionKind.PASS:
            return -0.5
        if t is DecisionType.HEADLINE:
            return self._value_headline(game, side, action, obs)
        if t is DecisionType.PLAY_CARD:
            return self._value_play(game, side, action, obs)
        if t is DecisionType.CARD_USE:
            v = self._value_use_safe(game, decision, side, action)
            use = OpsUse(action.value)
            card = decision.context.get("card")
            if v > LETHAL and v < WIN:
                if card == "UN Intervention" and use is OpsUse.EVENT and self._wwby_lethal(game, side):
                    return 900.0
                if self._milops_lethal(game, side):
                    if use is OpsUse.COUP:
                        return 60.0
                    if use is OpsUse.EVENT and card is not None and (
                            (card in WAR_CARDS and CARDS[card].event_belongs_to(side))
                            or card == "How I Learned to Stop Worrying"):
                        return 55.0
            if (use is OpsUse.INFLUENCE and -50 < v < 3.0 and blame_of(game.state, side) is side
                    and self._rescue_regions(game, side, obs)):
                return 3.0
            return v
        if action.kind is ActionKind.COUNTRY and (
                t is DecisionType.COUP_TARGET
                or (t is DecisionType.CHOOSE_COUNTRY and "succeeds on" in (action.label or ""))):
            free = t is DecisionType.CHOOSE_COUNTRY or "Che:" in decision.prompt
            v = self._value_coup(game, side, action.value, free)
            if v is not None and (v <= LETHAL or v >= WIN or v == AVOID or t is DecisionType.COUP_TARGET):
                return v
            return super()._value(game, decision, side, action, obs)  # a safe free coup: greedy's weight
        if t is DecisionType.CHOOSE_COUNTRY and decision.prompt.startswith("Shuttle Diplomacy"):
            # the US removes the USSR battleground worth most to the USSR in this scoring
            m = re.search(r"in (.+) scoring$", decision.prompt)
            region = Region(m.group(1)) if m else None
            if region is not None and action.kind is ActionKind.COUNTRY:
                return -float(rules.region_vp(st, region, Side.USSR, shuttle=True, shuttle_choice=action.value)
                              - rules.region_vp(st, region, Side.USA, shuttle=True, shuttle_choice=action.value))
        if t is DecisionType.CHOOSE_OPTION:
            v = self._value_option(game, decision, side, action)
            if v is not None:
                return v
        if t is DecisionType.CONFIRM:
            v = self._value_confirm(game, decision, side, action)
            if v is not None:
                return v
        if t is DecisionType.CHOOSE_CARD and action.kind is ActionKind.CARD:
            v = self._value_choose_card(game, decision, side, action.value)
            if v is not None:
                return v
        if t is DecisionType.PLACE_INFLUENCE and action.kind is ActionKind.COUNTRY \
                and decision.context.get("for_side", side.label) == side.label:
            rescue = self._rescue_regions(game, side, obs)
            if rescue and any(r in COUNTRIES[action.value].regions for r in rescue):
                return 3.0 + 2.0 * super()._value(game, decision, side, action, obs)
        if t is DecisionType.DISCARD_CARD and action.kind is ActionKind.CARD:
            if decision.prompt.startswith("Ask Not"):
                v = self._value_ask_not(game, decision, side, action.value)
                if v is not None:
                    return v
            if decision.prompt.startswith(("Quagmire", "Bear Trap")):
                # a trapped player's discard: get rid of a card that would be dangerous at DEFCON 2 first
                c = CARDS[action.value]
                if c.side is side.opponent and event_threat(game, action.value, side.opponent, side, side,
                                                            defcon=2):
                    return 1.0
                return 0.0
        return super()._value(game, decision, side, action, obs)

    # .. headline ..

    def _scoring_lethal(self, game, me, obs, name) -> bool:
        """Playing scoring card *name* now would lose: the opponent controls Europe, or reaches 20 VP."""
        c = CARDS[name]
        if c.scoring_region is None:
            return False
        net = obs.region(c.scoring_region).net_vp_for_observer
        if net <= -(AUTO_VICTORY // 2):
            return True
        st = game.state
        return st.vp_for(me) - pending_vp(st, me.opponent) + net <= -VP_LIMIT

    def _scoring_doom(self, game, me, obs):
        """Scoring cards in my hand that cost me VP, and whether playing them all (as I must this turn)
        would hand the opponent 20 VP or Europe: then delay them and steer influence into their regions."""
        st = game.state
        neg = {}
        for n in st.hand(me):
            c = CARDS[n]
            if c.is_scoring and c.scoring_region is not None:
                net = obs.region(c.scoring_region).net_vp_for_observer
                if net < 0:
                    neg[n] = net
        europe = any(v <= -(AUTO_VICTORY // 2) for v in neg.values())
        doomed = bool(neg) and (europe or st.vp_for(me) - pending_vp(st, me.opponent)
                                + sum(max(v, -50) for v in neg.values()) <= -VP_LIMIT)
        return neg, doomed

    def _rescue_regions(self, game, me, obs) -> set:
        """Regions of scoring cards in my hand that would lose me the game if played (alone, or all of them
        together, as they must be this turn): steer influence there."""
        neg, doomed = self._scoring_doom(game, me, obs)
        if not doomed:
            return set()
        return {CARDS[n].scoring_region for n in neg}

    def _value_headline(self, game, me, action, obs) -> float:
        if action.kind is not ActionKind.CARD:
            return 0.0
        st = game.state
        name = action.value
        c = CARDS[name]
        if c.is_scoring:
            if self._scoring_lethal(game, me, obs, name):
                return LETHAL - 10.0
            net = obs.region(c.scoring_region).net_vp_for_observer if c.scoring_region is not None else 0
            if net >= AUTO_VICTORY // 2 or st.vp_for(me) + net >= VP_LIMIT:
                return 1000.0
            # more scoring cards than action rounds: one has to go in the headline or be held
            n_scoring = sum(CARDS[n].is_scoring for n in st.hand(me))
            if n_scoring > game._action_rounds_for(me):
                return 500.0 + float(net)
            return 4.0 + float(net)
        actor = me if c.side is None else c.side
        pre = self._headline_predrop(game, me, c.ops)
        d = max(2, st.defcon - pre)
        threat = event_threat(game, name, actor, me, me, defcon=d)
        if lethal_threat(d, threat):
            return LETHAL
        if me is Side.USA and name in WAR_CARDS and st.in_play("Flower Power") and near_win(st, Side.USSR, 2):
            return LETHAL
        if actor is me and name in ("Summit", "Olympic Games") and near_win(st, me.opponent, 2):
            return LETHAL
        bonus = 2.0 if c.side is me else (-2.0 if c.side is not None else 0.0)
        return c.ops + bonus

    @staticmethod
    def _headline_predrop(game, me, my_ops) -> int:
        """How far DEFCON may already have fallen when my headline resolves. The opponent's resolves first
        unless mine has more ops (the US wins ties); it is seen only once revealed (Man in Earth Orbit),
        otherwise any card could be behind it (one step; Cuban Missile Crisis / How I Learned set DEFCON 2)."""
        st = game.state
        if my_ops >= 4 and me is Side.USA:
            return 0
        worst = max(0, st.defcon - 2)
        opp = me.opponent
        opp_hl = st.headline.get(int(opp))
        if opp_hl is None or int(opp) not in st.headline_public:
            unseen = set(possible_hand(st, opp, me))
            setters = {"Cuban Missile Crisis", "How I Learned to Stop Worrying"}
            return worst if unseen & setters else min(1, worst)
        o = CARDS[opp_hl].ops
        if o < my_ops or (o == my_ops and me is Side.USA):
            return 0
        if opp_hl in ("Cuban Missile Crisis", "How I Learned to Stop Worrying"):
            return worst
        if defcon_relevant(opp_hl):
            return min(1, worst)
        return 0

    # .. card play ..

    def _threat_cards(self, game, me) -> dict[str, int]:
        """Opponent cards in my playable hand whose event (fired when I play them) would be dangerous at
        DEFCON 2: the cards the hand has to get rid of before then."""
        out = {}
        for name in game.state.playable_hand(me):
            c = CARDS[name]
            if c.side is me.opponent and not c.is_scoring:
                t = event_threat(game, name, me.opponent, me, me, defcon=2)
                if t:
                    out[name] = t
        return out

    def _value_play(self, game, me, action, obs) -> float:
        base = self._value_card(obs, action)
        st = game.state
        name = action.value
        c = CARDS[name]
        if c.is_scoring:
            if self._scoring_lethal(game, me, obs, name):
                return LETHAL - 10.0
            neg, doomed = self._scoring_doom(game, me, obs)
            if (doomed or self._milops_lethal(game, me)) and name in neg:
                hand = st.playable_hand(me)
                if sum(CARDS[n].is_scoring for n in hand) < game._rounds_left(me):
                    return 1.0 + 0.01 * neg[name]  # not due yet: improve the region first
            return base
        if name == "UN Intervention" and self._wwby_lethal(game, me) and game._event_is_playable(name, me):
            return 900.0  # cancels We Will Bury You's 3 VP, which would end the game
        if (me is Side.USA and name in WAR_CARDS and st.in_play("Flower Power")
                and near_win(st, Side.USSR, 2) and not game._can_space(name, me)):
            return LETHAL  # Flower Power scores the war card whatever its use but the space race
        if c.side is not me.opponent:
            return base
        d = st.defcon
        threat = event_threat(game, name, me.opponent, me, me)
        plan = self._threat_cards(game, me)
        if not threat and name not in plan:
            return base
        # Would the hand force a dangerous card later this turn (fewer safe cards than action rounds left)?
        # Then get rid of one now, ahead even of a scoring card as long as the scoring cards still fit.
        hand = st.playable_hand(me)
        rounds = game._rounds_left(me)
        # one spare: the opponent can still take a card (Grain Sales, discards) or lower DEFCON before then
        need = len(hand) - len(plan) < rounds + 1
        room = sum(CARDS[n].is_scoring for n in hand) < rounds
        boost = 200.0 if (need and room) else 0.0
        if lethal_threat(d, threat):
            if d <= 3 and game._can_space(name, me):
                return 10.0 + c.ops + boost  # into the space race: the event never fires
            return LETHAL
        # With two or more such cards at DEFCON 3, play one for operations now (only possible while DEFCON is
        # 3) and keep the space race (one attempt a turn, fine at DEFCON 2) for the next one.
        if boost and d == 3 and len(plan) >= 2:
            return 220.0 + (0.5 if not game._can_space(name, me) else 0.0) - 0.1 * c.ops
        if d <= 3 and game._can_space(name, me):
            return 10.0 + c.ops + boost
        if need:  # safe now, not later
            return 9.0 + 0.1 * c.ops + boost
        return base  # greedy holds it at DEFCON <= 3 (-100 for its DEFCON-degrading list)

    # .. card use ..

    def _safe_coup_exists(self, game, me, pending_card) -> bool:
        """Whether some legal coup target now does not lose me the game (see _value_coup)."""
        st = game.state
        for n in COUNTRY_ORDER:
            if rules.can_coup(st, me, n) and self._coup_lethal(game, me, n, False, pending_card) is False:
                return True
        return False

    def _pending_card(self, game, me):
        """The opponent card I am playing for operations whose event still has to fire after my coup (I always
        resolve such events after the operations when couping), or None."""
        st = game.state
        card = st.playing_card
        if card is None or blame_of(st, me) is not me:
            return None
        c = CARDS.get(card)
        if c is None or c.side is not me.opponent or c.is_scoring:
            return None
        if not game._event_is_playable(card, me.opponent):
            return None
        return card

    def _coup_lethal(self, game, me, name, free, pending_card) -> bool | None:
        """True: couping *name* now loses me the game; False: safe; None: it wins (blame on the opponent)."""
        st = game.state
        if opponent_crisis(st, me):
            return True
        if me is Side.USA and st.in_play("Yuri and Samantha") and near_win(st, Side.USSR, 1):
            return True
        d = st.defcon
        blame = blame_of(st, me)
        deg = coup_degrades(st, me, name, free)
        if blame is not me:
            return None if (deg and d - 1 <= 1) else False
        after = d - 1 if deg else d
        if after <= 1:
            return True
        if pending_card is not None:
            # a successful coup leaves my influence in the target, which the event may then let the
            # opponent coup back: count it as if it were there already
            st.add_inf(me, name, 1)
            try:
                t = event_threat(game, pending_card, me.opponent, me, me, defcon=after)
            finally:
                st.remove_inf(me, name, 1)
            if lethal_threat(after, t):
                return True
        return False

    def _value_coup(self, game, me, name, free):
        st = game.state
        lethal = self._coup_lethal(game, me, name, free, self._pending_card(game, me))
        if lethal is True:
            return LETHAL
        if lethal is None:
            return WIN if self.punish else AVOID
        # safe: greedy's own value, except that greedy refuses every battleground coup at DEFCON <= 2
        country = COUNTRIES[name]
        weight = self.W_BATTLEGROUND if country.battleground else self.W_CONTROL
        odds = max(0, min(6, 6 - 2 * country.stability + 4)) / 6.0  # greedy's formula
        return weight * odds * 3.0

    def _milops_lethal(self, game, me) -> bool:
        """The military operations shortfall, if left, hands the opponent 20 VP at the end of the turn (with the
        scoring cards I still have to play, and one VP to spare)."""
        st = game.state
        short = st.defcon - st.military_ops[me]
        if short <= 0:
            return False
        owed = 0
        if any(CARDS[n].is_scoring for n in st.hand(me)):
            neg, _ = self._scoring_doom(game, me, observe(st, me))
            owed = -sum(max(v, -50) for v in neg.values())
        return near_win(st, me.opponent, short + owed + 1)

    @staticmethod
    def _wwby_lethal(game, me) -> bool:
        """We Will Bury You's 3 VP are due in this US round and would give the USSR 20."""
        st = game.state
        if me is not Side.USA or blame_of(st, me) is not me:
            return False
        from twilight.events.mid_war import WE_WILL_BURY_YOU
        return (any(t.kind == WE_WILL_BURY_YOU and t.player is me for t in st.deferred)
                and near_win(st, Side.USSR, 3))

    def _milops_short(self, game, me) -> bool:
        st = game.state
        return st.military_ops[me] < st.defcon

    def _value_use_safe(self, game, decision, me, action) -> float:
        st = game.state
        use = OpsUse(action.value)
        d = st.defcon
        blame = blame_of(st, me)
        card = decision.context.get("card")
        greedy = self._value_use(game, me, action)
        if use is OpsUse.COUP:
            if opponent_crisis(st, me) or (me is Side.USA and st.in_play("Yuri and Samantha")
                                           and near_win(st, Side.USSR, 1)):
                return LETHAL
            if blame is not me:
                # the opponent is phasing: a degrading coup at DEFCON 2 wins (punish)
                if d <= 2 and any(rules.can_coup(st, me, n) and coup_degrades(st, me, n, False)
                                  for n in COUNTRY_ORDER):
                    return WIN if self.punish else min(greedy, 0.0)
                return greedy if d > 2 else (2.5 if (self.milops and self._milops_short(game, me)) else greedy)
        if card is None:  # operations granted by an event (free ops): no card event involved
            if use is OpsUse.COUP:
                if not self._safe_coup_exists(game, me, None):
                    return LETHAL
                if d <= 2:
                    return 2.5 if (self.milops and self._milops_short(game, me)) else greedy
            return greedy
        c = CARDS[card]
        opp = me.opponent
        opp_fires = c.side is opp and game._event_is_playable(card, opp)
        if use is OpsUse.EVENT:
            t = event_threat(game, card, me, blame, me)
            if blame is me:
                if lethal_threat(d, t):
                    return LETHAL
                if card in ("Summit", "Olympic Games") and near_win(st, opp, 2):
                    return LETHAL
                if card == "UN Intervention" and me is Side.USA and st.in_play("U2 Incident") \
                        and near_win(st, Side.USSR, 1):
                    return LETHAL
                if me is Side.USA and card in WAR_CARDS and st.in_play("Flower Power") and near_win(st, Side.USSR, 2):
                    return LETHAL
            elif self.punish and lethal_threat(d, event_threat(game, card, me, blame, me)):
                return WIN
            return greedy
        if use is OpsUse.SPACE:
            if opp_fires and event_threat(game, card, opp, blame, me, defcon=2) and d <= 3:
                return 50.0
            return greedy
        if use is OpsUse.DISCARD:
            return greedy
        # influence / realign / coup with this card
        if me is Side.USA and card in WAR_CARDS and st.in_play("Flower Power") and near_win(st, Side.USSR, 2) \
                and blame is me:
            return LETHAL
        t_opp = event_threat(game, card, opp, blame, me) if opp_fires else 0
        if blame is not me:
            if self.punish and opp_fires and lethal_threat(d, t_opp):
                return WIN  # the phasing opponent's own event, fired by my operations with their card
            return greedy
        if lethal_threat(d, t_opp):
            return LETHAL
        if use is OpsUse.COUP:
            if not self._safe_coup_exists(game, me, card if opp_fires else None):
                return LETHAL
            if d <= 2:
                return 2.5 if (self.milops and self._milops_short(game, me)) else greedy
        return greedy

    # .. options, confirms, card choices ..

    def _value_option(self, game, decision, me, action):
        st = game.state
        label = (action.label or "").lower()
        prompt = decision.prompt
        d = st.defcon
        blame = blame_of(st, me)
        if prompt.startswith("Wargames"):
            if label.startswith("do not give"):
                return 0.0
            if "and end the game" in label:
                after = st.vp_for(me) - 6
                return 1000.0 if after > 0 else (LETHAL if after < 0 else -1.0)
            # give 6 VP and go on: never useful, lethal if it hands the opponent 20
            return LETHAL if near_win(st, me.opponent, 6) else -2.0
        if prompt.startswith("Olympic Games"):
            if label.startswith("boycott"):
                if d - 1 <= 1:
                    return self._drop_value(blame, me, 0.0)
                if blame is me:
                    sponsor = me.opponent
                    if degrading_coup_possible(st, sponsor, ALL, d - 1, False) and d - 2 <= 1:
                        return LETHAL  # the sponsor's 4 ops can then coup a battleground
                return None
            if label.startswith("participate") and blame is me and near_win(st, me.opponent, 2):
                return LETHAL + 50.0  # the sponsor may win the 2 VP (dice): worse than nothing, better than lethal
            return None
        if "degrade defcon" in label:  # Summit
            if d - 1 <= 1:
                return self._drop_value(blame, me, 0.0)
            return None
        m = re.match(r"defcon ([1-5])$", label)
        if m and prompt.startswith("How I Learned"):
            level = int(m.group(1))
            if level == 1:
                return LETHAL if blame is me else (WIN if self.punish else AVOID)
            return None
        if "free coup attempt" in label:  # Junta / Tear Down This Wall
            pool = EUROPE if prompt.startswith("Tear Down") else LATAM
            if opponent_crisis(st, me):
                return LETHAL
            if blame is not me and d <= 2 and degrading_coup_possible(st, me, pool, d, True):
                return WIN if self.punish else None
            return None
        return None

    def _value_confirm(self, game, decision, me, action):
        st = game.state
        card = decision.context.get("card")
        yes = action.kind is ActionKind.YES
        if action.kind not in (ActionKind.YES, ActionKind.NO):
            return None
        blame = blame_of(st, me)
        if decision.prompt.startswith("Cuban Missile Crisis is in effect"):
            # punish: buy the crisis off when the coup on offer can then win the game
            if self.punish and blame is not me and st.defcon <= 2:
                pool, free = ALL, False
                pc = st.playing_card
                if pc in COUP_GRANTS and COUP_GRANTS[pc][2]:
                    pool, free = COUP_GRANTS[pc][1], True
                if any(coup_allowed(st, me, n, st.defcon, free) and coup_degrades(st, me, n, free) for n in pool):
                    return 1.0 if yes else 0.0
            return None
        if card is None:
            return None
        if "Resolve the event before your operations?" in decision.prompt:
            # With a coup, operations first: the coup is then checked against the event still to come
            # (_pending_card) and the event cannot first take away the only safe coup target. With influence or
            # realignment, the event first: my placements cannot then hand the event's coup a new target.
            lu = self._last_use
            coup = not (lu is not None and lu[1] == card and lu[0] == len(game.history) - 1
                        and OpsUse(lu[2]) is not OpsUse.COUP)
            return (0.0 if yes else 1.0) if coup else (1.0 if yes else 0.0)
        if decision.prompt.startswith("Grain Sales to Soviets: play"):
            c = CARDS[card]
            if blame is me:
                if c.is_scoring:
                    obs = observe(st, me, decision)
                    if self._scoring_lethal(game, me, obs, card):
                        return LETHAL if yes else 0.0
                    return None
                if c.side is me.opponent:
                    t = event_threat(game, card, me.opponent, me, me)
                    if lethal_threat(st.defcon, t) and not game._can_space(card, me):
                        return LETHAL if yes else 0.0
            return None
        return None

    def _value_choose_card(self, game, decision, me, name):
        st = game.state
        prompt = decision.prompt
        blame = blame_of(st, me)
        d = st.defcon
        if prompt.startswith("Star Wars"):
            actor = _event_actor(name, me)
            if blame is me:
                if lethal_threat(d, event_threat(game, name, actor, me, me)):
                    return LETHAL
                if name == "Wargames" and not wargames_wins(st, me):
                    return None  # the end-or-not choice is masked
                return None
            if lethal_threat(d, event_threat(game, name, actor, blame, me)):
                return WIN if self.punish else None
            return None
        if prompt.startswith("Missile Envy: hand over"):
            taker = me.opponent
            c = CARDS[name]
            fires = c.event_belongs_to(taker) and game._event_is_playable(name, taker)
            if fires:
                t = event_threat(game, name, taker, blame, me)
            else:
                t = 1 if (taker is not blame and degrading_coup_possible(st, taker, ALL, d, False)) else 0
            if lethal_threat(d, t):
                if blame is me:
                    return LETHAL
                return WIN if self.punish else None
            return None
        if prompt.startswith("UN Intervention"):
            # cancel the opponent card whose event could lose us the game, before any other
            threat = event_threat(game, name, me.opponent, me, me, defcon=2)
            if threat:
                return 10.0 * min(threat, 2) + CARDS[name].ops
            return None
        return None

    def _value_ask_not(self, game, decision, me, name):
        """Ask Not (discard any number, then draw as many): do not discard into more scoring cards than the
        action rounds left can play (greedy discards its whole hand, then may be caught holding one)."""
        st = game.state
        m = re.search(r"\((\d+) chosen so far\)", decision.prompt)
        n_draw = (int(m.group(1)) if m else 0) + 1
        pool = list(_unseen_cards(st, me))
        if n_draw > len(st.deck):  # the draw runs into a reshuffle of the discard pile
            pool += list(st.discard)
        unseen_scoring = sum(CARDS[c].is_scoring for c in pool)
        hand_scoring = sum(CARDS[c].is_scoring for c in st.hands[me]) - (1 if CARDS[name].is_scoring else 0)
        rounds = game._action_rounds_for(me)
        if st.phase is Phase.HEADLINE:
            after = rounds
        else:
            after = rounds - st.action_round + (0 if st.phasing_player is me else 1)
        if hand_scoring + min(n_draw, unseen_scoring) > after:
            return -1.0  # below pass (-0.5)
        return None


class SafeGreedyNoPunish(SafeGreedyAgent):
    """Never takes DEFCON to 1, whoever would be blamed (no deliberate punishment)."""
    name = "safe_greedy_nopunish"

    def __init__(self, seed: int = 0, **kw) -> None:
        kw.setdefault("punish", False)
        super().__init__(seed=seed, **kw)


class SafeGreedyStatic(SafeGreedyAgent):
    """Static rules only (no clone check): about greedy's speed, for large runs."""
    name = "safe_greedy_static"

    def __init__(self, seed: int = 0, **kw) -> None:
        kw.setdefault("clone_defcon", 0)
        super().__init__(seed=seed, **kw)


class SafeGreedyStaticNoPunish(SafeGreedyAgent):
    name = "safe_greedy_static_nopunish"

    def __init__(self, seed: int = 0, **kw) -> None:
        kw.setdefault("clone_defcon", 0)
        kw.setdefault("punish", False)
        super().__init__(seed=seed, **kw)


__all__ = ["SafeGreedyAgent", "SafeGreedyNoPunish", "SafeGreedyStatic", "SafeGreedyStaticNoPunish",
           "event_threat", "determinize"]
