"""Targeted positions for SafeGreedy v2: the opponent handing over a winning DEFCON move (punish), and the
"as if N ops" / free-coup traps the agent must not walk into.

    cd <repo>/pipeline/safe_greedy && PYTHONPATH=<repo>/third_party/ts-env python -m pytest tests -q

Each test plays a seeded game with greedy to the first action round of the side under test, then edits the
state into the position and asks the static agent (the clone layer replays history and would lose the edits)
for its scores or its choice on a hand-built decision.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twilight import Game, Side  # noqa: E402
from twilight.baselines import GreedyAgent  # noqa: E402
from twilight.data import CARDS, COUNTRIES  # noqa: E402
from twilight.decisions import (  # noqa: E402
    ActionKind, Decision, DecisionType, cards_decision, confirm_decision, countries_decision,
    options_decision, use_action,
)
from twilight.enums import OpsUse, Phase, SCORING_REGIONS  # noqa: E402
from twilight.observe import observe  # noqa: E402

import safe_greedy as sg  # noqa: E402

USSR, USA = Side.USSR, Side.USA


def at_action_round(side: Side, seed: int = 3) -> Game:
    g = Game(seed=seed)
    greedy = GreedyAgent(seed=0)
    while not (g.decision.type is DecisionType.PLAY_CARD and g.state.phase is Phase.ACTION_ROUND
               and g.decision.player is side and g.state.turn == 1):
        g.step(greedy.act(g, g.decision)[0])
    return g


def give(g: Game, side: Side, names) -> None:
    """Set *side*'s hand to *names*, taking the cards from wherever they are."""
    st = g.state
    for n in names:
        for s in Side:
            if n in st.hands[s]:
                st.hands[s].remove(n)
        for pile in (st.deck, st.discard, st.removed):
            while n in pile:
                pile.remove(n)
    st.hands[side][:] = list(names)


def agent(punish=True, **kw):
    return sg.SafeGreedyAgent(seed=0, clone_defcon=0, punish=punish, **kw)


def scores(a, g, d):
    obs = observe(g.state, d.player, d)
    return {o.key: a._value(g, d, d.player, o, obs) for o in d.options}


def play_decision(g, side, names):
    return cards_decision(DecisionType.PLAY_CARD, side, "Choose a card to play", names)


def coup_decision(side, names, dtype=DecisionType.COUP_TARGET, prompt="Coup target (1 ops)"):
    return countries_decision(dtype, side, prompt, names, labels={n: "succeeds on 3/6" for n in names},
                              allow_pass=dtype is DecisionType.CHOOSE_COUNTRY)


def set_phasing(g, side):
    g.state.phasing_player = side


# --------------------------------------------------------------------------- #
# Traps: my card play hands the opponent a DEFCON 1 move (blame: me)
# --------------------------------------------------------------------------- #

def test_ussr_does_not_play_cia_created_at_defcon_2():
    g = at_action_round(USSR)
    st = g.state
    st.defcon = 2
    st.set_inf(USSR, "Angola", 2)  # a battleground the US 1-op coup can reach at DEFCON 2
    give(g, USSR, ["CIA Created", "Fidel", "Nasser"])
    st.space_attempts[USSR] = 9  # no space race outlet
    d = play_decision(g, USSR, st.playable_hand(USSR))
    sc = scores(agent(), g, d)
    assert sc["card:CIA Created"] <= sg.LETHAL
    assert agent().act(g, d)[0].value != "CIA Created"


@pytest.mark.parametrize("card,setup", [
    ("Lone Gunman", lambda st: st.set_inf(USA, "Panama", 2)),
    ("Ortega Elected in Nicaragua", lambda st: st.set_inf(USA, "Cuba", 1)),   # the 6088 self-play loss
])
def test_us_does_not_play_ussr_coup_grants_at_defcon_2(card, setup):
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    setup(st)
    give(g, USA, [card, "Duck and Cover", "Marshall Plan"])
    st.space_attempts[USA] = 9
    d = play_decision(g, USA, st.playable_hand(USA))
    sc = scores(agent(), g, d)
    assert sc["card:" + card] <= sg.LETHAL
    assert agent().act(g, d)[0].value != card


def test_tear_down_this_wall_free_coup_ignores_defcon_geography():
    g = at_action_round(USSR)
    st = g.state
    st.defcon = 2  # Europe closed to ops coups, but not to TDTW's free coup (East Germany holds USSR influence)
    give(g, USSR, ["Tear Down This Wall", "Fidel"])
    st.space_attempts[USSR] = 9
    assert sg.event_threat(g, "Tear Down This Wall", USA, USSR, USSR) == 1
    d = play_decision(g, USSR, st.playable_hand(USSR))
    assert scores(agent(), g, d)["card:Tear Down This Wall"] <= sg.LETHAL


def test_grain_sales_and_five_year_plan_are_lethal_for_the_ussr_at_defcon_2():
    g = at_action_round(USSR)
    st = g.state
    st.defcon = 2
    st.set_inf(USSR, "Angola", 2)
    give(g, USSR, ["Grain Sales to Soviets", "Five-Year Plan", "CIA Created", "Fidel"])
    # Grain Sales: the US gets 2 ops (a battleground coup); Five-Year Plan: the random discard may be CIA Created
    assert sg.lethal_threat(2, sg.event_threat(g, "Grain Sales to Soviets", USA, USSR, USSR))
    assert sg.lethal_threat(2, sg.event_threat(g, "Five-Year Plan", USA, USSR, USSR))


def test_lethal_threat_card_goes_to_the_space_race():
    g = at_action_round(USSR)
    st = g.state
    st.defcon = 2
    st.set_inf(USSR, "Angola", 2)
    give(g, USSR, ["CIA Created", "Fidel"])
    st.space_attempts[USSR] = 0
    st.playing_card = "CIA Created"
    d = Decision(DecisionType.CARD_USE, USSR, "How will you use CIA Created?",
                 (use_action(OpsUse.INFLUENCE), use_action(OpsUse.COUP), use_action(OpsUse.SPACE)),
                 {"card": "CIA Created", "ops": 1})
    sc = scores(agent(), g, d)
    assert sc["use:influence"] <= sg.LETHAL and sc["use:coup"] <= sg.LETHAL and sc["use:space"] > 0


def test_my_battleground_coup_before_a_pending_coup_grant_is_lethal():
    """DEFCON 3, USSR couping with CIA Created's ops (event after): a battleground coup drops DEFCON to 2 and
    leaves USSR influence there for the US coup that follows."""
    g = at_action_round(USSR)
    st = g.state
    st.defcon = 3
    set_phasing(g, USSR)
    st.playing_card = "CIA Created"
    for n in ("Angola", "SE African States"):
        st.set_inf(USA, n, 1)
        st.set_inf(USSR, n, 0)
    d = coup_decision(USSR, ["Angola", "SE African States"])  # battleground, non-battleground
    sc = scores(agent(), g, d)
    assert COUNTRIES["Angola"].battleground and not COUNTRIES["SE African States"].battleground
    assert sc["country:Angola"] <= sg.LETHAL
    assert sc["country:SE African States"] > 0


def test_event_order_coup_operations_first_influence_event_first():
    g = at_action_round(USA)
    st = g.state
    a = agent()
    d = confirm_decision(USA, "Ortega Elected in Nicaragua carries the USSR event, which will occur. "
                              "Resolve the event before your operations?", card="Ortega Elected in Nicaragua")
    a._last_use = (len(g.history) - 1, "Ortega Elected in Nicaragua", OpsUse.INFLUENCE.value)
    assert a.act(g, d)[0].kind is ActionKind.YES   # my placements cannot create a target for Ortega's coup
    a._last_use = (len(g.history) - 1, "Ortega Elected in Nicaragua", OpsUse.COUP.value)
    assert a.act(g, d)[0].kind is ActionKind.NO    # my coup first, checked against the event to come


# --------------------------------------------------------------------------- #
# Coups: blame, Nuclear Subs, Cuban Missile Crisis
# --------------------------------------------------------------------------- #

def test_own_battleground_coup_at_defcon_2_is_lethal_but_nuclear_subs_protects_ops_coups_only():
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    set_phasing(g, USA)
    st.set_inf(USSR, "Panama", 1)
    a = agent()
    assert scores(a, g, coup_decision(USA, ["Panama"]))["country:Panama"] <= sg.LETHAL
    st.add_effect("Nuclear Subs", owner=USA, expires="end_of_turn")
    assert scores(a, g, coup_decision(USA, ["Panama"]))["country:Panama"] > 0
    free = coup_decision(USA, ["Panama"], DecisionType.CHOOSE_COUNTRY, "Junta: free coup attempt")
    assert scores(a, g, free)["country:Panama"] <= sg.LETHAL  # a free coup is not protected


def test_coup_under_opponents_cuban_missile_crisis_is_lethal_even_when_punishing():
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    set_phasing(g, USSR)  # the USSR's round: a battleground coup would otherwise win
    st.set_inf(USSR, "Panama", 1)
    st.add_effect("Cuban Missile Crisis", owner=USSR, expires="end_of_turn")
    assert scores(agent(), g, coup_decision(USA, ["Panama"]))["country:Panama"] <= sg.LETHAL


# --------------------------------------------------------------------------- #
# Punish: the opponent (phasing) hands me DEFCON 1
# --------------------------------------------------------------------------- #

def test_punish_as_if_ops_coup_from_opponents_cia_created():
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    set_phasing(g, USSR)
    st.playing_card = "CIA Created"
    st.set_inf(USSR, "Angola", 2)
    d = Decision(DecisionType.CARD_USE, USA, "Conduct operations as if playing a 1 Op card",
                 (use_action(OpsUse.INFLUENCE), use_action(OpsUse.COUP)), {"ops": 1})
    assert agent().act(g, d)[0].value == OpsUse.COUP.value
    assert agent(punish=False).act(g, d)[0].value == OpsUse.INFLUENCE.value
    t = coup_decision(USA, ["Angola", "SE African States"])
    st.set_inf(USSR, "SE African States", 1)
    assert agent().act(g, t)[0].value == "Angola"
    assert agent(punish=False).act(g, t)[0].value == "SE African States"


def test_punish_free_coup_and_its_option():
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    set_phasing(g, USSR)  # e.g. the USSR played Tear Down This Wall for operations
    opt = options_decision(USA, "Tear Down This Wall:", ["free coup attempt in Europe with 3 ops",
                                                          "3 realignment rolls in Europe", "no coup or realignment"])
    assert agent().act(g, opt)[0].value == 0
    free = coup_decision(USA, ["East Germany"], DecisionType.CHOOSE_COUNTRY, "Tear Down This Wall: free coup")
    assert agent().act(g, free)[0].value == "East Germany"
    assert agent(punish=False).act(g, free)[0].kind is ActionKind.PASS


@pytest.mark.parametrize("phasing,expect", [(USSR, "win"), (USA, "lethal")])
def test_olympic_boycott_at_defcon_2(phasing, expect):
    """Boycotting at DEFCON 2 loses for the phasing player: a win when the sponsor is phasing, a loss when I am
    (Grain Sales drew Olympic Games for the opponent during my round)."""
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    set_phasing(g, phasing)
    d = options_decision(USA, "Olympic Games: USSR sponsors the games",
                         ["participate: both roll, the sponsor adds 2, high roll scores 2 VP",
                          "boycott: degrade DEFCON one level, the sponsor gets 4 ops"])
    v = scores(agent(), g, d)
    boycott = [k for k in v if k.endswith("1")][0]
    assert (v[boycott] >= sg.WIN) if expect == "win" else (v[boycott] <= sg.LETHAL)


def test_olympic_boycott_at_defcon_3_when_the_sponsors_ops_can_then_coup():
    g = at_action_round(USA)
    st = g.state
    st.defcon = 3
    set_phasing(g, USA)
    st.set_inf(USA, "Panama", 1)  # a battleground the USSR's 4 ops can coup at DEFCON 2
    d = options_decision(USA, "Olympic Games: USSR sponsors the games",
                         ["participate: both roll, the sponsor adds 2, high roll scores 2 VP",
                          "boycott: degrade DEFCON one level, the sponsor gets 4 ops"])
    assert agent().act(g, d)[0].value == 0


@pytest.mark.parametrize("phasing", [USSR, USA])
def test_summit_degrade_and_how_i_learned(phasing):
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    set_phasing(g, phasing)
    summit = options_decision(USA, "Summit: the winner may move DEFCON",
                              ["leave DEFCON alone", "degrade DEFCON one level", "improve DEFCON one level"])
    hil = options_decision(USA, "How I Learned to Stop Worrying: set DEFCON to", [f"DEFCON {i}" for i in range(1, 6)])
    a = agent()
    if phasing is USSR:
        assert a.act(g, summit)[0].value == 1 and a.act(g, hil)[0].value == 0
        assert agent(punish=False).act(g, summit)[0].value != 1
    else:
        assert a.act(g, summit)[0].value != 1 and a.act(g, hil)[0].value != 0


def test_punish_missile_envy_handover_and_star_wars_pick():
    g = at_action_round(USSR)
    st = g.state
    st.defcon = 2
    set_phasing(g, USA)  # the US plays Missile Envy at DEFCON 2: hand it Duck and Cover, which fires for the US
    give(g, USSR, ["Duck and Cover", "Socialist Governments"])
    d = cards_decision(DecisionType.CHOOSE_CARD, USSR, "Missile Envy: hand over one of your 3 ops cards",
                       ["Duck and Cover", "Socialist Governments"])
    assert agent().act(g, d)[0].value == "Duck and Cover"
    # Star Wars played by the USSR for operations: the US picks Duck and Cover from the discard
    g2 = at_action_round(USA)
    st2 = g2.state
    st2.defcon = 2
    set_phasing(g2, USSR)
    d2 = cards_decision(DecisionType.CHOOSE_CARD, USA, "Star Wars: choose a non-scoring card from the discard pile",
                        ["Duck and Cover", "Marshall Plan"])
    assert agent().act(g2, d2)[0].value == "Duck and Cover"
    set_phasing(g2, USA)  # my own Star Wars: Duck and Cover would be my loss
    assert agent().act(g2, d2)[0].value == "Marshall Plan"


# --------------------------------------------------------------------------- #
# Other instant losses
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("vp,expect", [(-12, 1), (-3, 0), (6, 0)])
def test_wargames_ends_only_when_it_wins(vp, expect):
    g = at_action_round(USA)
    st = g.state
    st.vp = vp  # negative = US ahead
    d = options_decision(USA, "Wargames (VP +0 to you):", [
        "do not give the 6 VP and do not end the game",
        "give the opponent 6 VP and end the game (no final scoring)",
        "give the opponent 6 VP but do not end the game"])
    assert agent().act(g, d)[0].value == expect


def test_scoring_card_that_hands_the_opponent_20_vp_is_held_back():
    g = at_action_round(USA)
    st = g.state
    obs = observe(st, USA)
    nets = {r: obs.region(r).net_vp_for_observer for r in SCORING_REGIONS}
    region = min(nets, key=nets.get)
    if nets[region] >= 0:
        pytest.skip("no region scores against the US in this position")
    card = [n for n, c in CARDS.items() if c.is_scoring and c.scoring_region is region][0]
    st.vp = 20 + nets[region]  # the USSR reaches exactly 20 if the US scores it
    give(g, USA, [card, "Marshall Plan", "Duck and Cover"])
    d = play_decision(g, USA, st.playable_hand(USA))
    assert agent().act(g, d)[0].value != card


def test_we_will_bury_you_pending_plays_un_intervention():
    from twilight.events.mid_war import WE_WILL_BURY_YOU
    g = at_action_round(USA)
    st = g.state
    set_phasing(g, USA)
    st.vp = 17
    give(g, USA, ["UN Intervention", "Fidel", "Marshall Plan"])
    t = st.defer("We Will Bury You", WE_WILL_BURY_YOU, player=USA, when="end", vp=3)
    t.not_before = st.ar_sequence - 1
    d = play_decision(g, USA, st.playable_hand(USA))
    assert agent().act(g, d)[0].value == "UN Intervention"


def test_lethal_military_ops_shortfall_coups():
    g = at_action_round(USA)
    st = g.state
    st.defcon = 3
    set_phasing(g, USA)
    st.vp = 18
    st.military_ops[USA] = 0
    st.playing_card = "Marshall Plan"
    d = Decision(DecisionType.CARD_USE, USA, "How will you use Marshall Plan?",
                 (use_action(OpsUse.EVENT), use_action(OpsUse.INFLUENCE), use_action(OpsUse.COUP)),
                 {"card": "Marshall Plan", "ops": 4})
    assert agent().act(g, d)[0].value == OpsUse.COUP.value


def test_flower_power_war_card_with_the_ussr_at_18():
    g = at_action_round(USA)
    st = g.state
    st.vp = 18
    st.add_effect("Flower Power", owner=USSR)
    give(g, USA, ["Brush War", "Marshall Plan"])
    st.space_attempts[USA] = 9
    d = play_decision(g, USA, st.playable_hand(USA))
    assert scores(agent(), g, d)["card:Brush War"] <= sg.LETHAL


def test_grain_sales_returns_a_lethal_stolen_card():
    g = at_action_round(USA)
    st = g.state
    st.defcon = 2
    set_phasing(g, USA)  # I played Grain Sales as an event; the stolen We Will Bury You would fire
    st.space_attempts[USA] = 9
    d = confirm_decision(USA, "Grain Sales to Soviets: play We Will Bury You? Declining returns it",
                         card="We Will Bury You")
    assert agent().act(g, d)[0].kind is ActionKind.NO
