"""Acceptance test: the fair value-greedy look-ahead and the 3,081-dim observation use no hidden information.

    PY=python   # numpy + torch; run from <repo>/pipeline
    cd <repo>/pipeline
    TS_ENV_DIR=../third_party/ts-env $PY -m pytest tests/test_no_leak.py -q -s      # full run (>= 300 x 5)
    TS_ENV_DIR=... $PY tests/test_no_leak.py --positions 320 --rerand 5 --workers 12 --out <json>   # same, as a script
    TS_ENV_DIR=... $PY tests/test_no_leak.py --positions 12 --rerand 2 --workers 4 --out <json>     # smoke version
Environment: LEAK_DIR (default <repo>/runs/leak_test), LEAK_VALUE (default r1_N_s0), LEAK_POSITIONS / LEAK_RERAND /
LEAK_WORKERS (pytest mode).

Random streams and hidden information of the engine (rules-fix b04680f+; every random draw goes through the one
`GameState.rng = random.Random(seed)`, no other RNG exists in twilight/):

| # | stream / hidden item | where in the engine | covered by (fair look-ahead) |
|---|---|---|---|
| R1 | coup die | rules.coup (rules.py:544) | dice reseed of the clone (blake2b(salt,'dice',seed,step,j)) |
| R2 | realignment dice (2 per roll) | rules.realign (rules.py:630) | dice reseed |
| R3 | war card die (Korean/Brush/Indo-Pakistani/Iran-Iraq War), Arab-Israeli War | events/helpers.war, early_war | dice reseed |
| R4 | Summit dice, Olympic Games dice | mid_war.summit, special.olympic_games | dice reseed |
| R5 | space race die | engine._space_race_attempt | dice reseed |
| R6 | Bear Trap / Quagmire escape die | engine._resolve_trap | dice reseed |
| R7 | random card picks: Five-Year Plan discard, Grain Sales to Soviets steal, Terrorism discard | early_war:62, mid_war2:212, late_war:322 (state.rng.choice) | dice reseed (+ the hand they pick from is determinized) |
| R8 | reshuffles: discard pile into the deck when it runs out, stage cards at turns 1/4/8, Our Man In Tehran | state.draw_card, state.shuffle_into_deck | dice reseed (the reshuffle order) + determinized deck |
| H1 | draw-pile order (future deals, Ask Not / Our Man In Tehran draws) | state.deck | determinize: deck redrawn from the unseen pool |
| H2 | opponent's hand (unknown part) | state.hands[opp] | determinize: redrawn from the unseen pool; kept when revealed (CIA Created, Cambridge Five, Aldrich Ames) and the Missile Envy card the opponent must play |
| H3 | opponent's chosen headline before it is public (US picks second; none with Man in Earth Orbit) | state.headline, state.headline_public | determinize: stratified draw from headline_candidates(); a Man in Earth Orbit reveal is public and kept |
| H4 | Defectors in the opponent's hand / deck (cancels a headline, Grain Sales draw) | part of H1/H2 | determinize |
| H5 | cards in transit (Grain Sales card, Our Man In Tehran's five, Missile Envy card) | state.transit | visible to the deciding player; never resampled (not in the unseen pool) |
| H6 | nested clones (SafeGreedy completer / adversary clone check inside the look-ahead) | Game.clone replays seed + history | pinned clones: the determinized state is pinned, a nested clone reproduces it |
| H7 | the engine's generator frames (locals of a suspended event) | engine | not resampled; checked empirically by this test |

Property tests (each on >= 300 real positions from games of the scripted pools, stratified: headlines with a hidden
opponent pick, first-pick headlines, DEFCON <= 2, opponent-owned persistent effects, revealed hands, Man in Earth
Orbit, late turns, turn-end discards, pass options, CHOOSE_OPTION, Cuban Missile Crisis; 5 rerandomizations each):
  world W_r = pinned clone of the real position with ALL hidden state of the mover rerandomized (independent code,
  `rerandomize`: unknown opponent hand + deck order shuffled together, hidden opponent headline redrawn, game RNG
  reseeded = future dice), the public state and the mover's hand untouched; a nested clone of W_r reproduces W_r.
  1. fair agent (rules safe, prune 10, k 4, completer / scorer / mask opponent safe_greedy_static = the v2 default):
     the evaluated option set, every option value (bit for bit), the lethal mask and the chosen action are identical
     in W_0 ... W_5; where a decision has <= 12 options, also the all-option evaluate() (what datagen writes). The
     same with completer / scorer / mask opponent = safe_greedy (its clone layer clones the look-ahead clone:
     exercises the pinned clones). Ablations (with safe_greedy): real dice only (peek_dice), real hidden cards only
     (peek_hidden), no pin (no_pin) must be detected / reported.
  2. reverse control: the same with --oracle-peek must differ somewhere (the test has power).
  3. featurize(W_r, observer) == featurize(W_0, observer) bit for bit, for the mover and for the other player
     (rerandomizing that player's hidden state). Sanity: rerandomizing the public Man in Earth Orbit headline /
     a revealed hand as if they were hidden must change the features, where such positions occur.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_QUIET_OLD', '1')

import argparse, json, multiprocessing as mp, random, sys, time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import tsenv2  # noqa: E402

import numpy as np  # noqa: E402
from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402
from twilight.data import CARDS  # noqa: E402
from twilight.decisions import ActionKind, DecisionType  # noqa: E402
from twilight.enums import Phase  # noqa: E402
from twilight.observe import observe  # noqa: E402
from twilight import spacerace  # noqa: E402

import value_agent2 as va  # noqa: E402
from features2 import featurize  # noqa: E402

DATA = Path(os.environ.get('LEAK_DIR', HERE.parents[1] / 'runs' / 'leak_test'))   # positions + result json
POS_FILE = DATA / 'positions.jsonl'
# any fixed function of the 3,081 features works; the 2026-11-25 acceptance run used V3 (old engine, not public),
# the default here is the shipped round-1 checkpoint
VALUE = os.environ.get('LEAK_VALUE', 'r1_N_s0')
N_POS = int(os.environ.get('LEAK_POSITIONS', '320'))
N_RERAND = int(os.environ.get('LEAK_RERAND', '5'))
WORKERS = int(os.environ.get('LEAK_WORKERS', '12'))

QUOTA = {  # category -> wanted positions (priority order)
    'mieo': 12, 'revealed': 20, 'headline_hidden': 50, 'cmc': 10, 'turn_end': 12, 'choose_option': 15,
    'pass': 15, 'defcon2': 60, 'opp_effect': 40, 'headline_first': 20, 'late': 30, 'other': 50,
}
COLLECT_PLAYERS = ['greedy', 'eps30', 'safe_greedy_static', 'sg_eps30', 'safe_random', 'eps10', 'safe_greedy']


# ------------------------------------------------------------------------------------------------ positions
def categories(game) -> list[str]:
    st, d = game.state, game.decision
    me, opp = d.player, d.player.opponent
    out = []
    if d.type is DecisionType.HEADLINE and (spacerace.has_ability(st.space_race, me, spacerace.OPPONENT_HEADLINE_FIRST)
                                           or spacerace.has_ability(st.space_race, opp, spacerace.OPPONENT_HEADLINE_FIRST)):
        out.append('mieo')
    if observe(st, me, d).opponent_hand_revealed is not None:
        out.append('revealed')
    if d.type is DecisionType.HEADLINE:
        out.append('headline_hidden' if va.hidden_headline(st, me) is not None else 'headline_first')
    if 'Cuban Missile Crisis' in (d.prompt or '') or 'Cuban Missile Crisis' in st.effects:
        out.append('cmc')
    if st.phase is Phase.TURN_END:
        out.append('turn_end')
    if d.type is DecisionType.CHOOSE_OPTION:
        out.append('choose_option')
    if any(a.kind is ActionKind.PASS for a in d.options):
        out.append('pass')
    if st.defcon <= 2:
        out.append('defcon2')
    if any(e.owner is opp for e in st.effects.values()):
        out.append('opp_effect')
    if st.turn >= 8:
        out.append('late')
    out.append('other')
    return out


def _game_candidates(seed):
    """One scripted game; per category at most 2 random decision points of it (reservoir), as position dicts."""
    rng = random.Random(seed)
    pa, pb = rng.choice(COLLECT_PLAYERS), rng.choice(COLLECT_PLAYERS)
    agents = {Side.USSR: AGENTS[pa](seed=seed * 7 + 1), Side.USA: AGENTS[pb](seed=seed * 7 + 2)}
    g = Game(seed=seed); seen = Counter(); res: dict[str, list] = {}
    while g.decision is not None and len(g.history) < 3000:
        d = g.decision
        if len(d.options) >= 2:
            for cat in categories(g):
                seen[cat] += 1
                item = (len(g.history), d.type.value, len(d.options), g.state.turn, g.state.defcon)
                lst = res.setdefault(cat, [])
                if len(lst) < 2:
                    lst.append(item)
                else:
                    j = rng.randrange(seen[cat])
                    if j < 2:
                        lst[j] = item
        r = agents[d.player].act(g, d)
        g.step(r[0] if isinstance(r, tuple) else r)
    hist = list(g.history)
    return [{'seed': seed, 'step': s, 'cat': cat, 'players': [pa, pb], 'type': t, 'n_opt': n, 'turn': tu, 'defcon': dc,
             'history': hist[:s]} for cat, lst in res.items() for (s, t, n, tu, dc) in lst]


def collect_positions(n_target=N_POS, seed0=4_100_000, max_games=3000, workers=WORKERS) -> list[dict]:
    """Play scripted games in parallel; fill per-category quotas (scaled to n_target, priority order), one category
    per position, at most one position per (game, category)."""
    scale = n_target / sum(QUOTA.values())
    quota = {k: max(1, round(v * scale)) for k, v in QUOTA.items()}
    got = Counter(); out = []; used = set(); topped = False
    batch = 4 * workers
    with mp.get_context('spawn').Pool(workers) as pool:
        for b0 in range(0, max_games, batch):
            for cands in pool.map(_game_candidates, range(seed0 + b0, seed0 + min(max_games, b0 + batch))):
                random.Random(cands[0]['seed'] if cands else 0).shuffle(cands)
                for cat in QUOTA:
                    for c in cands:
                        if c['cat'] == cat and got[cat] < quota[cat] and (c['seed'], cat) not in used \
                                and (c['seed'], c['step']) not in used:
                            out.append(c); got[cat] += 1; used.add((c['seed'], cat)); used.add((c['seed'], c['step']))
                            break
            if all(got[c] >= quota[c] for c in quota):
                break
            rare_done = b0 + batch >= max_games // 3
            if len(out) >= n_target and rare_done:
                break
            if not topped and rare_done and all(got[c] >= quota[c] for c in quota
                                                if c not in ('mieo', 'revealed', 'cmc', 'turn_end')):
                # top up with 'other' so the total is reached, rare categories keep what was found
                quota['other'] += max(0, n_target - sum(min(got[c], quota[c]) for c in quota)); topped = True
    print(f'collected {len(out)} positions: {dict(got)}', flush=True)
    return out


def rebuild(pos) -> Game:
    g = Game(seed=pos['seed'])
    for k in pos['history'][:pos['step']]:
        g.step(k)
    return g


# ------------------------------------------------------------------------------------------------ rerandomization
def rerandomize(game, observer: Side, rng: random.Random, include_public: bool = False) -> None:
    """In place: redraw every piece of state `observer` cannot see. Written independently of value_agent2's
    determinize (no use of its helpers): opponent hand (unknown part) + draw pile shuffled together and re-dealt at
    the same sizes, the opponent's not-yet-public headline redrawn (any headline-capable card of the pool), the game
    RNG reseeded. Cards the observer knows stay: a revealed hand (but its hidden headline may swap with it), the
    Missile Envy card the opponent must play. include_public=True (sanity check only) also redraws a public
    headline / a revealed hand as if they were hidden."""
    st = game.state
    opp = observer.opponent; o = int(opp)
    hand = st.hands[opp]
    hl = st.headline.get(o)
    hidden_hl = hl is not None and (o not in st.headline_public or include_public)
    revealed = observe(st, observer).opponent_hand_revealed is not None and not include_public
    mp_ = st.must_play.get(o)
    if revealed:
        if hidden_hl:
            prior = list(hand) + [hl]
            new = rng.choice(sorted(c for c in prior if CARDS[c].can_headline))
            prior.remove(new); hand[:] = prior; st.headline[o] = new
        deck = list(st.deck); rng.shuffle(deck); st.deck[:] = deck
    else:
        fixed = [mp_] if (mp_ is not None and (mp_ in hand or mp_ == hl) and not include_public) else []
        pool = [c for c in hand if c not in fixed] + list(st.deck) + ([hl] if hidden_hl and hl not in fixed else [])
        if hidden_hl:
            new = rng.choice(sorted(c for c in pool + fixed if CARDS[c].can_headline))
            if new in fixed:
                fixed.remove(new)
            else:
                pool.remove(new)
            st.headline[o] = new
        rng.shuffle(pool)
        n = len(hand) - len(fixed)
        hand[:] = fixed + pool[:n]
        st.deck[:] = pool[n:]
    st.rng.seed(rng.getrandbits(64))


def make_world(game, observer, rng, include_public=False) -> Game:
    w = va.pinned_clone(game)
    rerandomize(w, observer, rng, include_public)
    va.add_pin(w)
    return w


# ------------------------------------------------------------------------------------------------ checks
_MODEL = None


def _init():
    global _MODEL
    import torch
    torch.set_num_threads(1)
    _MODEL = va.load_value(VALUE)


ABLATIONS = ('peek_dice', 'peek_hidden', 'no_pin')


def agent_run(game, peek: bool, full: bool, ablation: str | None = None, sg: str = 'safe_greedy_static'):
    ag = va.ValueGreedyAgent2(_MODEL, seed=12345, rules='safe', prune=10, k=4, salt='leak', oracle_peek=peek,
                              completer=sg, scorer=sg, mask_opponent=sg)
    if ablation:
        setattr(ag, '_' + ablation, True)
        try:
            a, note = ag.act(game, game.decision)
        except Exception as e:  # e.g. a nested clone that replays look-ahead keys in the real world
            return {'error': type(e).__name__}
    else:
        a, note = ag.act(game, game.decision)
    res = {'chosen': a.key, 'values': {k: float(v).hex() for k, v in (ag.last or {}).items()}}
    ev = None
    if full and len(game.decision.options) <= 12:
        ev = ag.evaluate(game, game.decision, list(game.decision.options), safety=True)
        res['full_values'] = [float(v).hex() for v in ev['values']]
        res['full_lethal'] = ev['lethal'].tolist()
    return res


def check_position(job):
    pos, n_rerand, peek_control = job
    g0 = rebuild(pos)
    d = g0.decision
    me = d.player
    out = {'seed': pos['seed'], 'step': pos['step'], 'cat': pos['cat'], 'type': pos['type'], 'n_opt': len(d.options),
           'fair_ok': True, 'peek_ok': True, 'feat_ok': True, 'diff': [], 'sanity_changed': None, 'seconds': 0.0,
           **{f'{x}_ok': True for x in ABLATIONS}, 'ablation_errors': []}
    t0 = time.perf_counter()
    base = agent_run(g0, False, True)
    basep = agent_run(g0, True, False) if peek_control else None
    abl0 = {x: agent_run(g0, False, False, x, 'safe_greedy') for x in ABLATIONS} if peek_control else {}
    base_cl = agent_run(g0, False, False, None, 'safe_greedy')  # completer / adversary with SafeGreedy's clone layer
    f0 = {s: featurize(g0, s) for s in Side}
    rng = random.Random(va._h('leak-test', pos['seed'], pos['step']))
    for r in range(n_rerand):
        w = make_world(g0, me, rng)
        assert [a.key for a in w.decision.options] == [a.key for a in d.options]
        res = agent_run(w, False, True)
        if res != base:
            out['fair_ok'] = False
            dk = [k for k in base['values'] if base['values'][k] != res['values'].get(k)]
            out['diff'].append({'r': r, 'chosen': (base['chosen'], res['chosen']), 'keys': dk[:6],
                                'set_equal': set(base['values']) == set(res['values']),
                                'full_equal': base.get('full_values') == res.get('full_values')})
        if agent_run(w, False, False, None, 'safe_greedy') != base_cl:
            out['fair_ok'] = False; out['diff'].append({'r': r, 'config': 'safe_greedy (clone layer)'})
        if peek_control:
            if agent_run(w, True, False) != basep:
                out['peek_ok'] = False
            for x in ABLATIONS:
                rx = agent_run(w, False, False, x, 'safe_greedy')
                if 'error' in rx:
                    out['ablation_errors'].append((x, rx['error']))
                if rx != abl0[x]:
                    out[f'{x}_ok'] = False
        for s in Side:  # observation invariance from both seats
            ws = w if s is me else make_world(g0, s, rng)
            if not np.array_equal(featurize(ws, s), f0[s]):
                out['feat_ok'] = False
                out['diff'].append({'r': r, 'feat_side': s.label,
                                    'dims': np.flatnonzero(featurize(ws, s) != f0[s])[:10].tolist()})
    # sanity: a public headline (Man in Earth Orbit) or a revealed hand redrawn as if hidden must show up
    st = g0.state
    for s in Side:
        o = int(s.opponent)
        public_hl = st.headline.get(o) is not None and o in st.headline_public and st.phase is Phase.HEADLINE
        if public_hl or observe(st, s).opponent_hand_revealed is not None:
            changed = any(not np.array_equal(featurize(make_world(g0, s, random.Random(100 + i), True), s), f0[s])
                          for i in range(3))
            out['sanity_changed'] = bool(out['sanity_changed'] or changed) if out['sanity_changed'] is not None else changed
    out['seconds'] = round(time.perf_counter() - t0, 2)
    return out


def run(n_pos=N_POS, n_rerand=N_RERAND, workers=WORKERS, out_path=None, peek_control=True) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    if POS_FILE.exists():
        positions = [json.loads(l) for l in open(POS_FILE)]
    else:
        positions = []
    if len(positions) < n_pos:
        positions = collect_positions(n_pos)
        with open(POS_FILE, 'w') as f:
            for p in positions:
                f.write(json.dumps(p) + '\n')
    positions = positions[:n_pos]
    t0 = time.perf_counter()
    rows = []
    with mp.get_context('spawn').Pool(workers, initializer=_init) as pool:
        for r in pool.imap_unordered(check_position, [(p, n_rerand, peek_control) for p in positions]):
            rows.append(r)
    cats = Counter(r['cat'] for r in rows)
    summary = {
        'positions': len(rows), 'rerand_each': n_rerand, 'value': VALUE, 'categories': dict(cats),
        'fair_fail': sum(not r['fair_ok'] for r in rows), 'feat_fail': sum(not r['feat_ok'] for r in rows),
        'peek_differs': sum(not r['peek_ok'] for r in rows),
        'peek_differs_by_cat': dict(Counter(r['cat'] for r in rows if not r['peek_ok'])),
        **{f'{x}_differs': sum(not r[f'{x}_ok'] for r in rows) for x in ABLATIONS},
        'ablation_errors': dict(Counter(e[0] + ':' + e[1] for r in rows for e in r['ablation_errors'])),
        'sanity_positions': sum(r['sanity_changed'] is not None for r in rows),
        'sanity_detected': sum(bool(r['sanity_changed']) for r in rows),
        'full_eval_positions': sum(r['n_opt'] <= 12 for r in rows),
        'minutes': round((time.perf_counter() - t0) / 60, 1),
        'engine': tsenv2.provenance()['engine_commit'], 'sg_dir': str(tsenv2.SG_DIR),
        'failures': [r for r in rows if not (r['fair_ok'] and r['feat_ok'])][:30],
    }
    if out_path:
        Path(out_path).write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1))
    return summary


# ------------------------------------------------------------------------------------------------ pytest
_SUMMARY = None


def _summary():
    global _SUMMARY
    if _SUMMARY is None:
        _SUMMARY = run(out_path=str(DATA / 'leak_test_result.json'))
        print(json.dumps({k: v for k, v in _SUMMARY.items() if k != 'failures'}, indent=1))
    return _SUMMARY


def test_enough_positions():
    s = _summary()
    assert s['positions'] >= 300 and s['rerand_each'] >= 5


def test_fair_agent_is_invariant():
    s = _summary()
    assert s['fair_fail'] == 0, s['failures']


def test_observation_is_invariant():
    s = _summary()
    assert s['feat_fail'] == 0, s['failures']


def test_oracle_peek_is_detected():
    s = _summary()
    assert s['peek_differs'] > 0


def test_each_stream_is_detected_alone():
    """Ablations: real future dice only / real hidden cards only must each be detected somewhere."""
    s = _summary()
    assert s['peek_dice_differs'] > 0 and s['peek_hidden_differs'] > 0


def test_sanity_public_info_is_detected():
    s = _summary()
    if s['sanity_positions']:
        assert s['sanity_detected'] > 0


def test_pinned_clone_reproduces_world():
    g = rebuild({'seed': 4_000_123, 'step': 0, 'history': []})
    agents = {Side.USSR: AGENTS['greedy'](seed=1), Side.USA: AGENTS['greedy'](seed=2)}
    for _ in range(150):
        g.step(agents[g.decision.player].act(g, g.decision)[0])
    w = make_world(g, g.decision.player, random.Random(5))
    c = w.clone()
    for side in Side:
        assert c.state.hands[side] == w.state.hands[side]
    assert c.state.deck == w.state.deck and c.state.rng.getstate() == w.state.rng.getstate()
    a = c.decision.options[0]
    c.step(a); w2 = w.clone(); w2.step(a)
    assert c.clone().state.deck == c.state.deck == w2.state.deck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--positions', type=int, default=N_POS)
    ap.add_argument('--rerand', type=int, default=N_RERAND)
    ap.add_argument('--workers', type=int, default=WORKERS)
    ap.add_argument('--no-peek', action='store_true')
    ap.add_argument('--out', default=str(DATA / 'leak_test_result.json'))
    args = ap.parse_args()
    tsenv2.require()
    s = run(args.positions, args.rerand, args.workers, args.out, not args.no_peek)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
