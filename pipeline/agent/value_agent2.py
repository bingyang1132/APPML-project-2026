"""Value-greedy player v2 for the rules-fixed ts-env, and a full-game runner.

Ported from ts-eval oracle/value_agent.py (release 6d8d17b, E3 headline fix 638ef53). Library use:

    import sys; sys.path.insert(0, '<repo>/pipeline')
    import tsenv2                                   # engine = $TS_ENV_DIR, registers safe_greedy & co. in AGENTS
    from value_agent2 import ValueGreedyAgent2
    ag = ValueGreedyAgent2('S_s0', seed=0, salt='a')   # common.load_model name / path, or any callable X -> P(win)
    action, note = ag.act(game, game.decision)

Runner (one game per (seed, side); the value agent plays both sides of every seed):

    python agent/value_agent2.py --value M --opponent safe_greedy --games 100 --seed 7000 --workers 12 \
        --rules safe --prune 10 --k 4 --salt a --out games.jsonl --log decisions.jsonl [--resume]

How an option is valued (one "evaluation" = one sample j):
  1. c = game.clone() (replay of seed + history); unless --oracle-peek, determinize(c): every card the mover
     cannot see (the opponent's unknown hand cards, the draw pile, the opponent's not-yet-public headline) is
     redrawn from the mover's unseen pool with seed blake2b(salt, 'hidden', game seed, step, j), and c's game RNG
     (dice, reshuffles, the random card draws of Five-Year Plan / Grain Sales / Terrorism ...) is reseeded with
     blake2b(salt, 'dice', game seed, step, j). Both seeds are the same for every option of the decision (common
     random numbers, paired per sample j); so is the completer seed and, at a hidden opponent headline, the
     stratified headline sample. The determinized state is pinned into c (pinned_clone), so a nested clone taken
     by a completer (SafeGreedy's clone check) reproduces c instead of falling back to the real hidden state.
  2. c.step(option), then the completer (AGENTS[--completer], fresh per evaluation, seed blake2b(salt, 'completer',
     ...)) answers the mover's consecutive decisions (at most COMPLETE_STEPS). If the game ended the value is the
     exact outcome (win 1 / draw 0.5 / loss 0), else V(featurize(c, mover)).
  3. --rules safe only: the same clone continues to the end of the current action round (for a headline: through
     the opponent's pick and both resolutions), mover's decisions by the completer, the opponent's by the
     adversary (AGENTS[--mask-opponent], default safe_greedy_static, which "punishes": it takes a DEFCON 1 / win
     the mover is blamed for; on top of that the Adversary wrapper takes any option that lowers DEFCON while the
     mover is the phasing player at DEFCON <= 2: a battleground coup target, Summit's "degrade", an Olympic
     boycott). The option is LETHAL (look-ahead) in sample j if the game is over there and the mover lost.
  An option whose sample 0 consumed the game RNG, broke a completer tie, or touched an unseen card (moved one into
  view, faced the hidden opponent headline) is evaluated on k samples (j = 0..k-1) and averaged; otherwise once.

Choosing (act): options = legal; --rules legacy: ts-eval's apply_rules (B1 / B2, verbatim); --rules safe: the
corrected scoring-card count (see scoring_rule); rank by the scorer (AGENTS[--scorer]._value, static; default
safe_greedy_static), evaluate the top --prune. --rules safe masks an option that is look-ahead LETHAL in any sample
or that the scorer itself judges self-losing (SafeGreedy static score <= its LETHAL: its event_threat / blame_of
rules, "I play it as phasing player and lose at once, or hand the opponent a lethal action"), evaluating the next
--prune ranked options while every evaluated one is masked; if all are masked: argmax over the ones that are not
look-ahead lethal, else over all. argmax V, ties broken by random.Random(seed).

--oracle-peek (diagnostic upper bound, NOT fair): no determinization, no dice reseed: the look-ahead sees the
opponent's real hand, the real deck order, the opponent's chosen headline and the real future dice. One sample.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, hashlib, json, math, random, re, statistics, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tsenv2  # noqa: E402  (engine first on sys.path, AGENTS registrations)

import numpy as np  # noqa: E402
from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS, degrades_defcon, _defcon_in_label  # noqa: E402
from twilight.data import CARDS, COUNTRIES  # noqa: E402
from twilight.decisions import ActionKind, DecisionType  # noqa: E402
from twilight.enums import OpsUse, Phase  # noqa: E402
from twilight.observe import _opponent_hand_revealed, _unseen_cards, observe  # noqa: E402
from features2 import featurize  # noqa: E402

RULES = ('none', 'legacy', 'safe')


def _h(*parts) -> int:
    """Stable 64-bit seed from repr-able parts (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), 'big')


class _TieRng(random.Random):
    """random.Random that records whether choice() was asked to pick among more than one item."""
    tie = False

    def choice(self, seq):
        if len(seq) > 1:
            self.tie = True
        return super().choice(seq)


def _act(agent, game, decision):
    r = agent.act(game, decision)
    return r[0] if isinstance(r, tuple) else r


def outcome(state, side) -> float:
    w = state.winner
    return 0.5 if w is None else (1.0 if w is side else 0.0)


class PostOverDecision(AssertionError):
    """The engine issued a decision although the game is decided (must not happen on the rules-fixed engine)."""


def check_not_over(game) -> None:
    st = game.state
    if game.decision is not None and (st.is_over or (abs(st.vp) >= 20 and not st.final_scoring)):
        raise PostOverDecision(f'seed {game.seed} step {len(game.history)}: decision {game.decision.type} '
                               f'after the game is decided (vp {st.vp}, over {st.is_over})')


# ------------------------------------------------------------------------------------------------ hidden information
def hidden_headline(state, observer: Side) -> str | None:
    """The opponent's chosen headline while it is not public to `observer` (no Man in Earth Orbit reveal yet)."""
    o = int(observer.opponent)
    name = state.headline.get(o)
    return name if (name is not None and o not in state.headline_public) else None


def _known_with_opponent(state, observer: Side) -> list[str]:
    """Cards `observer` knows to be the opponent's (in hand, or its hidden headline): the card Missile Envy obliges
    it to play (the observer handed it over)."""
    o = int(observer.opponent)
    mp_ = state.must_play.get(o)
    hl = hidden_headline(state, observer)
    return [mp_] if mp_ is not None and (mp_ in state.hands[observer.opponent] or mp_ == hl) else []


def headline_candidates(game, observer: Side) -> list[str] | None:
    """The cards the opponent's hidden headline can be, as `observer` sees it (sorted), or None if there is none.
    Hand revealed (CIA Created & co.): the observer saw the hand the pick came from. Otherwise: every unseen card
    that can headline (the hidden headline is unseen), plus the Missile Envy card it knows the opponent holds."""
    st = game.state
    real = hidden_headline(st, observer)
    if real is None:
        return None
    opp = observer.opponent
    if _opponent_hand_revealed(st, observer) is not None:
        pool = list(st.hands[opp]) + [real]
    else:
        pool = list(_unseen_cards(st, observer)) + _known_with_opponent(st, observer)
    return sorted({c for c in pool if CARDS[c].can_headline}) or [real]


def rounds_after(game, side: Side) -> int:
    """Action rounds `side` still has this turn after the current decision's round (engine count: space race box 8,
    North Sea Oil). Headline phase: all of them."""
    st = game.state
    if st.phase is Phase.TURN_END or st.phase is Phase.GAME_OVER:
        return 0
    total = game._action_rounds_for(side)
    if st.phase is not Phase.ACTION_ROUND:
        return total
    r = st.action_round
    if st.player is side:
        return max(0, total - r)
    # the other side's round r: USSR moves first in a round, so a USSR observer has used round r already
    return max(0, total - r if side is Side.USSR else total - r + 1)


def opponent_rounds_left(game, observer: Side) -> int | None:
    """Action rounds in which the opponent can still play a card this turn; its current round, if it is the
    opponent's, counts as used (its card is already chosen). None: headline / setup."""
    st = game.state
    if st.phase is Phase.TURN_END:
        return 0
    if st.phase is not Phase.ACTION_ROUND:
        return None
    return rounds_after(game, observer.opponent)


def determinize(game, observer: Side, rng: random.Random, headline: str | None = None) -> str | None:
    """Resample in place (on a clone) everything `observer` cannot see, consistently with what it can see.

    Pool = the opponent's hand cards the observer does not know + the draw pile + the opponent's hidden headline
    (all are in `_unseen_cards`). Kept: the whole hand when revealed; the Missile Envy card the opponent must play.
    The pool is sorted before shuffling, so the result depends only on what the observer knows and on `rng`.
    A hidden headline is drawn from headline_candidates() (`headline` forces one), then the rest is dealt: hand
    sizes and deck size unchanged. When the opponent has no action round left this turn, scoring cards go to the
    deck (holding one would already lose it the game). The game RNG is not touched. Returns the sampled headline.
    """
    st = game.state
    opp = observer.opponent; o = int(opp)
    hand = st.hands[opp]
    real_hl = hidden_headline(st, observer)
    unseen = set(_unseen_cards(st, observer))
    revealed = _opponent_hand_revealed(st, observer) is not None
    known = _known_with_opponent(st, observer)
    if revealed:
        keep = sorted(hand)
        free = []
    else:
        keep = sorted(c for c in hand if c in known or c not in unseen)
        free = sorted([c for c in hand if c not in keep])
    deck_known = [(i, c) for i, c in enumerate(st.deck) if c not in unseen]  # none in practice; kept in place
    free += sorted(c for c in st.deck if c in unseen)
    free.sort()
    hl = None
    n_hand = len(hand)
    if real_hl is not None:
        hl = headline or rng.choice(headline_candidates(game, observer))
        if revealed:
            pool = sorted(keep + [real_hl]); pool.remove(hl); keep = pool
        else:
            pool = sorted(free + [real_hl] + [c for c in keep if c in known])
            keep = [c for c in keep if c not in known]
            if hl in pool:
                pool.remove(hl)
            # the known card stays with the opponent: in hand unless it is the sampled headline
            for c in known:
                if c != hl:
                    pool.remove(c); keep.append(c)
            keep.sort(); free = pool
        st.headline[o] = hl
    n_free_hand = n_hand - len(keep)
    rng.shuffle(free)
    left = opponent_rounds_left(game, observer)
    if left is not None and left <= 0:
        plain = [c for c in free if not CARDS[c].is_scoring]
        if len(plain) >= n_free_hand:
            to_hand = plain[:n_free_hand]
            rest = plain[n_free_hand:] + [c for c in free if CARDS[c].is_scoring]
            rng.shuffle(rest)
            free = to_hand + rest
    hand[:] = keep + free[:n_free_hand]
    deck = free[n_free_hand:]
    for i, c in deck_known:
        deck.insert(i, c)
    st.deck[:] = deck
    return hl


def _hidden_set(state, observer: Side) -> set[str]:
    return set(state.hands[observer.opponent]) | set(state.deck)


# ------------------------------------------------------------------------------------------------ pinned clones
def pin_snapshot(game) -> tuple:
    st = game.state
    return ([list(st.hands[0]), list(st.hands[1])], list(st.deck), dict(st.headline), st.rng.getstate())


def apply_pin(game, snap) -> None:
    st = game.state
    hands, deck, headline, rng_state = snap
    st.hands[0][:] = hands[0]; st.hands[1][:] = hands[1]
    st.deck[:] = deck
    st.headline.clear(); st.headline.update(headline)
    st.rng.setstate(rng_state)


def pinned_clone(game) -> Game:
    """game.clone() that re-applies the hidden-state pins recorded on `game` (add_pin) at their history positions.
    A plain Game has no pins: the result equals Game.clone()."""
    pins = sorted(getattr(game, '_pins', ()), key=lambda p: p[0])
    twin = Game(game.seed, optional_cards=game.optional_cards, handicap=game.handicap, strict_events=game.strict_events)
    pi = 0
    for n, key in enumerate(game.history):
        while pi < len(pins) and pins[pi][0] == n:
            apply_pin(twin, pins[pi][1]); pi += 1
        if twin.decision is None:
            break
        twin.step(key)
    while pi < len(pins) and pins[pi][0] <= len(game.history):
        apply_pin(twin, pins[pi][1]); pi += 1
    if pins:
        twin._pins = list(pins)
        twin.clone = lambda: pinned_clone(twin)
    return twin


def add_pin(game) -> None:
    """Record the current hidden state of `game` so that its clones reproduce it (see pinned_clone)."""
    game._pins = list(getattr(game, '_pins', ())) + [(len(game.history), pin_snapshot(game))]
    game.clone = lambda: pinned_clone(game)


# ------------------------------------------------------------------------------------------------ rules
def apply_rules_legacy(game, decision, options):
    """ts-eval oracle/value_agent.py ValueGreedyAgent.apply_rules, verbatim (B1, B2). Kept for comparison only: on
    the rules-fixed engine B1 under-counts action rounds (space race / North Sea Oil) and forces scoring cards one
    round early, and B2 misses the new phasing-player losses (an opponent event's coup or ops in the mover's round:
    CIA Created, Lone Gunman, Ortega, Tear Down This Wall, Olympic boycott, Summit) -- see the v2 report."""
    state = game.state; me = decision.player
    ars_left = max(0, state.action_rounds_this_turn - state.action_round)
    if decision.type is DecisionType.PLAY_CARD:
        scoring = [a for a in options if a.kind is ActionKind.CARD and CARDS[a.value].is_scoring]
        if scoring and len(scoring) >= ars_left:
            return scoring
        if state.defcon <= 2:
            return [a for a in options if not (a.kind is ActionKind.CARD and CARDS[a.value].side is me.opponent
                                                and degrades_defcon(a.value))]
    if decision.type is DecisionType.HEADLINE and state.defcon <= 2:
        return [a for a in options if not (a.kind is ActionKind.CARD and degrades_defcon(a.value))]
    if decision.type is DecisionType.CARD_USE and state.defcon <= 2:
        card = state.playing_card
        if card is not None and degrades_defcon(card) and CARDS[card].side is not me:
            return [a for a in options if a.value == OpsUse.SPACE.value] or options
    if decision.type is DecisionType.COUP_TARGET and state.defcon <= 2:
        return [a for a in options if a.kind is not ActionKind.COUNTRY or not COUNTRIES[a.value].battleground]
    return options


def scoring_rule(game, decision, options):
    """B1 corrected (--rules safe): at PLAY_CARD / HEADLINE, if the mover holds more scoring cards than it has
    action rounds left after this one (engine count, incl. box 8 / North Sea Oil), only scoring cards are allowed.
    Exact, not conservative: holding one at the turn end loses."""
    if decision.type not in (DecisionType.PLAY_CARD, DecisionType.HEADLINE):
        return options
    scoring = [a for a in options if a.kind is ActionKind.CARD and CARDS[a.value].is_scoring]
    if not scoring:
        return options
    me = decision.player
    held = sum(1 for c in game.state.hands[me] if CARDS[c].is_scoring)
    return scoring if held > rounds_after(game, me) else options


def lowers_defcon_option(action) -> bool:
    """An option of an opponent sub-decision that lowers DEFCON (blamed on the phasing player)."""
    lab = (action.label or '').lower()
    if action.kind is ActionKind.COUNTRY and 'succeeds on' in lab and COUNTRIES[action.value].battleground:
        return True
    if 'degrade defcon' in lab or 'boycott' in lab:
        return True
    return _defcon_in_label(action.label) == 1


class Adversary:
    """The opponent inside the mover's action round for the --rules safe look-ahead: AGENTS[base] except that, while
    the mover is the phasing player and DEFCON <= 2, it takes an option that lowers DEFCON."""

    def __init__(self, base, victim: Side):
        self.base, self.victim = base, victim

    def act(self, game, decision):
        st = game.state
        if st.defcon <= 2 and st.phasing_player is self.victim:
            for a in decision.options:
                if lowers_defcon_option(a):
                    return a
        return _act(self.base, game, decision)


# ------------------------------------------------------------------------------------------------ the agent
def load_value(value):
    if callable(value) and not isinstance(value, (str, Path)):
        return value
    import common
    m = common.load_model(value)
    if getattr(m, 'feat_dim', 3081) != 3081 or getattr(m, 'aux', False):
        raise ValueError(f'{value}: v2 models read the 3,081-dim flat observation without aux')
    return m


class ValueGreedyAgent2:
    name = 'value_greedy2'
    COMPLETE_STEPS = 12   # mover's consecutive decisions finished by the completer before V is read
    SAFETY_STEPS = 300    # atomic steps of the --rules safe continuation (to the end of the round)

    def __init__(self, value, seed: int = 0, *, completer: str = 'safe_greedy_static', scorer: str = 'safe_greedy_static',
                 rules: str = 'safe', prune: int | None = 10, k: int = 4, salt: str = '', oracle_peek: bool = False,
                 mask_opponent: str = 'safe_greedy_static'):
        if rules not in RULES:
            raise ValueError(f'rules must be one of {RULES}')
        for n in (completer, scorer, mask_opponent):
            if n not in AGENTS:
                raise ValueError(f'{n!r} is not in AGENTS ({sorted(AGENTS)})')
        self.value = load_value(value)
        self.rng = random.Random(seed)
        self.completer, self.scorer_name, self.mask_opponent = completer, scorer, mask_opponent
        self.rules, self.prune, self.k, self.salt, self.oracle_peek = rules, (prune or None), max(1, int(k)), salt, oracle_peek
        self._scorer = AGENTS[scorer](seed=0)
        from players import _lethal_threshold
        self._lethal = _lethal_threshold(self._scorer) if hasattr(self._scorer, '_value') else -float('inf')
        self.last: dict | None = None   # key -> value of the options evaluated at the last act()
        self.last_info: dict | None = None
        self.post_over = 0
        #: test-only ablations (tests/test_no_leak.py): skip one protection to show the test detects it
        self._peek_dice = self._peek_hidden = self._no_pin = False

    # -- seeds (common random numbers: no option key in any seed) -------------------------------------------------
    def seeds(self, game, j: int) -> dict:
        step = len(game.history)
        return {'hidden': None if self.oracle_peek else _h(self.salt, 'hidden', game.seed, step, j),
                'dice': None if self.oracle_peek else _h(self.salt, 'dice', game.seed, step, j),
                'completer': _h(self.salt, 'completer', game.seed, step, j),
                'adversary': _h(self.salt, 'adversary', game.seed, step, j)}

    def _agent(self, name, seed):
        a = AGENTS[name](seed=seed & 0xFFFFFFFF)
        if hasattr(a, 'rng'):
            a.rng = _TieRng(seed)
        return a

    def simulate(self, game, action, mover: Side, j: int, headline=None, safety: bool = False) -> dict:
        """One evaluation of `action` (sample j). Returns features, exact outcome, flags and the lethal verdict."""
        s = self.seeds(game, j)
        c = game.clone()
        used_hidden = hidden_headline(c.state, mover) is not None
        if s['hidden'] is not None and not self._peek_hidden:
            determinize(c, mover, random.Random(s['hidden']), headline)
        if s['dice'] is not None and not self._peek_dice:
            c.state.rng.seed(s['dice'])
        if not self.oracle_peek and not self._no_pin:
            add_pin(c)
        unseen0 = _hidden_set(c.state, mover)
        shown0 = _opponent_hand_revealed(c.state, mover) is not None
        comp = self._agent(self.completer, s['completer'])
        rng0 = c.state.rng.getstate()
        seq0, turn0 = c.state.ar_sequence, c.state.turn
        c.step(action)
        n = 0
        while c.decision is not None and c.decision.player is mover and n < self.COMPLETE_STEPS:
            check_not_over(c)
            c.step(_act(comp, c, c.decision)); n += 1
        check_not_over(c)
        exact = None if c.decision is not None else outcome(c.state, mover)
        f = featurize(c, mover)
        used_rng = c.state.rng.getstate() != rng0
        used_hidden = (used_hidden or bool(unseen0 - _hidden_set(c.state, mover))
                       or (not shown0 and _opponent_hand_revealed(c.state, mover) is not None))
        tie = bool(getattr(comp.rng, 'tie', False)) if hasattr(comp, 'rng') else False
        r = {'f': f, 'exact': exact, 'used_rng': used_rng, 'tie': tie, 'used_hidden': used_hidden,
             'lethal': exact == 0.0, 'cont_steps': 0, 's_rng': False, 's_tie': False, 's_hidden': False}
        if safety and c.decision is not None and c.state.ar_sequence == seq0 and c.state.turn == turn0:
            rng1 = c.state.rng.getstate(); unseen1 = _hidden_set(c.state, mover)
            adv = Adversary(self._agent(self.mask_opponent, s['adversary']), mover)
            m = 0
            while (c.decision is not None and c.state.ar_sequence == seq0 and c.state.turn == turn0
                   and m < self.SAFETY_STEPS):
                check_not_over(c)
                d = c.decision
                c.step(_act(comp if d.player is mover else adv, c, d)); m += 1
            r['cont_steps'] = m
            r['lethal'] = c.decision is None and c.state.winner is mover.opponent
            r['s_rng'] = c.state.rng.getstate() != rng1
            r['s_tie'] = bool(getattr(adv.base.rng, 'tie', False)) if hasattr(adv.base, 'rng') else False
            r['s_hidden'] = bool(unseen1 - _hidden_set(c.state, mover))
        return r

    def evaluate(self, game, decision, options, safety: bool = False, keep_rows: bool = False) -> dict:
        """All-option evaluation (common random numbers across options). Returns values (per option), lethal
        (per option: any sample lethal), n_samples, flags and, with keep_rows, the feature rows."""
        mover = decision.player
        cands = None if (self.oracle_peek or self._peek_hidden) else headline_candidates(game, mover)
        if cands is not None:
            perm = list(cands); random.Random(_h(self.salt, 'headline', game.seed, len(game.history))).shuffle(perm)
        hl = (lambda j: perm[j % len(perm)]) if cands is not None else (lambda j: None)
        feats, exact, owner, flags, lethal, sflags = [], {}, [], [], [], []
        for i, a in enumerate(options):
            r = self.simulate(game, a, mover, 0, hl(0), safety)
            samples = [r]
            flags.append((r['used_rng'], r['tie'], r['used_hidden']))
            sflags.append((r['s_rng'], r['s_tie'], r['s_hidden'], r['cont_steps']))
            stochastic = r['used_rng'] or r['tie'] or r['used_hidden'] or (
                safety and (r['s_rng'] or r['s_tie'] or r['s_hidden']))
            if stochastic and not self.oracle_peek:
                for j in range(1, self.k):
                    samples.append(self.simulate(game, a, mover, j, hl(j), safety))
            lethal.append(any(x['lethal'] for x in samples))
            for x in samples:
                if x['exact'] is not None:
                    exact[len(feats)] = x['exact']
                feats.append(x['f']); owner.append(i)
        F = np.stack(feats)
        raw = np.asarray(self.value(F), dtype=np.float32).reshape(-1)
        v = raw.copy()
        row_exact = np.full(len(feats), np.nan, np.float32)
        for rr, x in exact.items():
            v[rr] = x; row_exact[rr] = x
        owner = np.asarray(owner)
        values = np.array([float(v[owner == i].mean()) for i in range(len(options))])
        out = {'values': values, 'lethal': np.array(lethal, bool), 'owner': owner, 'flags': flags, 'sflags': sflags,
               'n_rows': np.bincount(owner, minlength=len(options))}
        if keep_rows:
            out.update(F=F, raw=raw, row_exact=row_exact)
        return out

    # -- choosing ---------------------------------------------------------------------------------------------------
    def allowed(self, game, decision):
        options = list(decision.options)
        if self.rules == 'legacy':
            return apply_rules_legacy(game, decision, options) or options
        if self.rules == 'safe':
            return scoring_rule(game, decision, options) or options
        return options

    def static_scores(self, game, decision, options) -> dict:
        """The scorer's static value of each option (SafeGreedy: <= LETHAL means it judges the option self-losing)."""
        obs = observe(game.state, decision.player, decision)
        sc = self._scorer
        return {a.key: float(sc._value(game, decision, decision.player, a, obs)) for a in options}

    def prepare(self, game, decision):
        """(allowed options, evaluation order, static-lethal flag per allowed key). The order is the scorer ranking
        when --prune applies, else the legal order; static-lethal only with --rules safe."""
        allowed = self.allowed(game, decision)
        prune = bool(self.prune and len(allowed) > self.prune)
        safety = self.rules == 'safe'
        if not (prune or safety):
            return allowed, allowed, {}
        sc = self.static_scores(game, decision, allowed)
        ranked = sorted(allowed, key=lambda a: sc[a.key], reverse=True) if prune else allowed
        static = {k: v <= self._lethal for k, v in sc.items()} if safety else {}
        return allowed, ranked, static

    def ranked(self, game, decision, options):
        if not self.prune or len(options) <= self.prune:
            return options
        sc = self.static_scores(game, decision, options)
        return sorted(options, key=lambda a: sc[a.key], reverse=True)

    def eval_plan(self, ranked, static, lethal_of):
        """Which ranked options act() evaluates: batches of --prune while every evaluated option is masked (look-ahead
        lethal or static lethal; --rules safe only). lethal_of(batch) -> list of look-ahead verdicts."""
        size = self.prune or len(ranked)
        ev, leth, start = [], [], 0
        while start < len(ranked):
            batch = ranked[start:start + size]; start += size
            ev += batch; leth += list(lethal_of(batch))
            if self.rules != 'safe' or not all(l or static.get(a.key, False) for a, l in zip(ev, leth)):
                break
        return ev, leth

    @staticmethod
    def choice_pool(ev_opts, leth, static, safety):
        """Indices act() chooses among: not masked; else not look-ahead lethal; else all evaluated."""
        if not safety:
            return np.arange(len(ev_opts))
        ok = np.array([not l and not static.get(a.key, False) for a, l in zip(ev_opts, leth)], bool)
        if ok.any():
            return np.flatnonzero(ok)
        nl = ~np.array(leth, bool)
        return np.flatnonzero(nl) if nl.any() else np.arange(len(ev_opts))

    def act(self, game, decision):
        self.last = None; self.last_info = None
        if len(decision.options) == 1:
            return decision.options[0], None
        allowed, ranked, static = self.prepare(game, decision)
        safety = self.rules == 'safe'
        vals = []

        def lethal_of(batch):
            r = self.evaluate(game, decision, batch, safety=safety)
            vals.extend(r['values'])
            return r['lethal']
        ev_opts, leth = self.eval_plan(ranked, static, lethal_of)
        vals = np.array(vals); leth = np.array(leth, bool)
        pool = self.choice_pool(ev_opts, leth, static, safety)
        best = float(vals[pool].max())
        tied = [ev_opts[i] for i in pool if vals[i] >= best - 1e-9]
        a = self.rng.choice(tied)
        self.last = {o.key: float(x) for o, x in zip(ev_opts, vals)}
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


# ------------------------------------------------------------------------------------------------ runner
_ARGS = None
_MODEL = None
_VRE = re.compile(r'V=([0-9.]+), min ([0-9.]+)')


def _init(args):
    global _ARGS, _MODEL
    _ARGS = args
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    _MODEL = load_value(args.value)
    if args.opponent.startswith('value:'):
        args._opp_model = load_value(args.opponent[6:])


def make_agent(args, seed, model=None, opponent=False):
    if opponent:
        return ValueGreedyAgent2(args._opp_model, seed=seed, completer=args.completer, scorer=args.scorer,
                                 rules=args.opponent_rules, prune=args.prune, k=args.k, salt=args.salt + '/opp',
                                 mask_opponent=args.mask_opponent)
    return ValueGreedyAgent2(model if model is not None else _MODEL, seed=seed, completer=args.completer,
                             scorer=args.scorer, rules=args.rules, prune=args.prune, k=args.k, salt=args.salt,
                             oracle_peek=args.oracle_peek, mask_opponent=args.mask_opponent)


def one_game(job):
    seed, side_label = job
    a = _ARGS
    me = Side.from_label(side_label)
    agent = make_agent(a, seed)
    opp = make_agent(a, seed + 9999, opponent=True) if a.opponent.startswith('value:') else AGENTS[a.opponent](seed=seed + 9999)
    agents = {me: agent, me.opponent: opp}
    t0 = time.perf_counter()
    game = Game(seed=seed); n = 0
    notes, dec = [], []
    while game.decision is not None and n < a.max_steps and time.perf_counter() - t0 < a.max_seconds:
        check_not_over(game)
        d = game.decision
        r = agents[d.player].act(game, d)
        act, note = (r if isinstance(r, tuple) else (r, None))
        if d.player is me and note:
            m = _VRE.search(note)
            if m:
                notes.append([n, float(m.group(1)), float(m.group(2)), len(d.options)])
            if agent.last_info:
                li = agent.last_info
                dec.append([n, d.type.value, game.state.turn, game.state.defcon, li['n_legal'], li['n_allowed'],
                            li['n_eval'], li['n_lethal'], li['n_static'], int(li['all_lethal'])])
        game.step(act); n += 1
    aborted = game.decision is not None
    w = game.state.winner
    winner = None if aborted else ('draw' if w is None else w.label)
    reason = 'aborted' if aborted else (game.state.win_reason.value if game.state.win_reason else 'draw')
    row = {'seed': seed, 'side': side_label, 'winner': winner, 'win_reason': reason,
           'final_turn': game.state.turn, 'final_vp': game.state.vp, 'final_defcon': game.state.defcon,
           'steps': n, 'won': winner == side_label, 'draw': winner == 'draw', 'aborted': aborted,
           'score': None if aborted else outcome(game.state, me), 'seconds': round(time.perf_counter() - t0, 1)}
    log = {'seed': seed, 'side': side_label, 'history': list(game.history), 'value_notes': notes, 'dec': dec}
    return row, log


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def add_agent_args(ap):
    ap.add_argument('--completer', default='safe_greedy_static', help='AGENTS name: finishes the mover\'s chain in the look-ahead')
    ap.add_argument('--scorer', default='safe_greedy_static', help='AGENTS name whose static _value ranks options for --prune')
    ap.add_argument('--mask-opponent', default='safe_greedy_static', help='AGENTS name: opponent inside the round (--rules safe)')
    ap.add_argument('--rules', default='safe', choices=RULES)
    ap.add_argument('--prune', type=int, default=10, help='evaluate at most this many scorer-ranked options (0 = all)')
    ap.add_argument('--k', type=int, default=4, help='samples for an option whose evaluation is stochastic')
    ap.add_argument('--salt', default='a')
    ap.add_argument('--oracle-peek', action='store_true',
                    help='DIAGNOSTIC, NOT FAIR: look-ahead sees the real hidden cards and the real future dice')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--value', required=True, help='common.load_model name / path')
    ap.add_argument('--opponent', default='safe_greedy_static', help="AGENTS name, or value:<model> (a second ValueGreedyAgent2)")
    ap.add_argument('--opponent-rules', default='safe', choices=RULES, help='with --opponent value:<model>')
    ap.add_argument('--games', type=int, default=100, help='seeds; each seed is played once per side')
    ap.add_argument('--seed', type=int, default=7000)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', required=True)
    ap.add_argument('--log', default=None)
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--max-seconds', type=float, default=3600)
    ap.add_argument('--resume', action='store_true')
    add_agent_args(ap)
    args = ap.parse_args()
    if not args.opponent.startswith('value:') and args.opponent not in AGENTS:
        ap.error(f'--opponent {args.opponent!r} not in AGENTS {sorted(AGENTS)}')
    args.prune = args.prune or None
    prov = tsenv2.require()
    _init(args)  # fail fast in the parent
    meta = {'argv': sys.argv, 'args': {k: v for k, v in vars(args).items() if not k.startswith('_')},
            'provenance': prov, 'start': time.strftime('%F %T')}
    Path(args.out + '.run.json').write_text(json.dumps(meta, indent=1, default=str))
    jobs = [(args.seed + i, s) for i in range(args.games) for s in ('USSR', 'USA')]
    rows = []
    if args.resume and Path(args.out).exists():
        rows = [json.loads(l) for l in open(args.out) if l.strip()]
        done = {(r['seed'], r['side']) for r in rows}
        jobs = [j for j in jobs if j not in done]
        print(f'  resume: {len(rows)} games kept, {len(jobs)} to play', flush=True)
    mode = 'a' if args.resume else 'w'
    t0 = time.perf_counter()
    lg = open(args.log, mode) if args.log else None
    with open(args.out, mode) as out, mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, (r, l) in enumerate(pool.imap_unordered(one_game, jobs), 1):
            rows.append(r)
            out.write(json.dumps(r) + '\n'); out.flush()
            if lg:
                lg.write(json.dumps(l) + '\n'); lg.flush()
            if i % 20 == 0 or i <= 2:
                print(f'  {i}/{len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min, score so far '
                      f'{sum((x["score"] or 0) for x in rows):.1f}', flush=True)
    if lg:
        lg.close()
    print(f"value_greedy2({args.value}, rules={args.rules}, prune={args.prune}, k={args.k}, completer={args.completer}, "
          f"scorer={args.scorer}{', ORACLE-PEEK' if args.oracle_peek else ''}) vs {args.opponent}; "
          f"wall {(time.perf_counter()-t0)/60:.1f} min")
    for side in ('USSR', 'USA', 'both'):
        rs = rows if side == 'both' else [r for r in rows if r['side'] == side]
        if not rs:
            continue
        w = sum(r['won'] for r in rs); n = len(rs); lo, hi = wilson(w, n)
        ends = {}
        for r in rs:
            ends[r['win_reason']] = ends.get(r['win_reason'], 0) + 1
        sc = statistics.fmean([r['score'] for r in rs if r['score'] is not None] or [float('nan')])
        print(f"{side:<5} n={n} wins {w} ({w/n:.1%}, CI {lo:.1%}-{hi:.1%}) draws {sum(r['draw'] for r in rs)} "
              f"score {sc:.3f} aborted {sum(r['aborted'] for r in rs)} | mean end turn "
              f"{statistics.fmean(r['final_turn'] for r in rs):.1f} | {statistics.fmean(r['seconds'] for r in rs):.0f} s/game | {ends}")


if __name__ == '__main__':
    main()
