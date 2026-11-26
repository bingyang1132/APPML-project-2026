"""Unit tests of the search player: legality, reproducibility, same seed -> same game, delegation, leaves.

    cd <repo>/pipeline
    TS_ENV_DIR=../third_party/ts-env python -m pytest search/tests/test_search.py -q

Positions: the leak test's stored positions ($LEAK_DIR/positions.jsonl, default <repo>/runs/leak_test; written by
tests/test_no_leak.py, e.g. README quick-start step 5).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / 'tests'))
import search_agent as sa  # noqa: E402
import value_agent2 as va  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from twilight import Game, Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402

POS_FILE = Path(os.environ.get('LEAK_DIR', HERE.parents[2] / 'runs' / 'leak_test')) / 'positions.jsonl'
SMALL = dict(n_me=3, m_opp=2, k=2, depth=2)


@pytest.fixture(scope='module')
def vleaf():
    import torch
    torch.set_num_threads(1)
    return sa.make_leaf('r1_N_s0')


def rebuild(p):
    g = Game(seed=p['seed'])
    for k in p['history'][:p['step']]:
        g.step(k)
    return g


def positions(types, n_each=2):
    P = [json.loads(l) for l in open(POS_FILE)]
    out = []
    for t in types:
        out += [p for p in P if p['type'] == t][:n_each]
    return out


@pytest.mark.parametrize('leaf_name,sub', [('v', 'base'), ('linear', 'own')])
def test_legal_and_reproducible(vleaf, leaf_name, sub):
    leaf = vleaf if leaf_name == 'v' else sa.make_leaf('linear')
    for p in positions(('play_card', 'card_use', 'headline', 'place_influence', 'choose_option')):
        g = rebuild(p)
        keys = {a.key for a in g.decision.options}
        res = []
        for _ in range(2):
            ag = sa.SearchAgent(leaf, seed=11, salt='t', sub=sub, search_types=('play_card', 'card_use'), **SMALL)
            a, _ = ag.act(g, g.decision)
            assert a.key in keys
            res.append((a.key, ag.last))
        assert res[0] == res[1], (p['type'], res)
        assert len(g.history) == p['step']  # the real game is untouched


def _play(leaf, seed, turns=2):
    g = Game(seed=seed)
    agents = {Side.USSR: sa.SearchAgent(leaf, seed=seed, salt='t', **SMALL),
              Side.USA: AGENTS['safe_greedy_static'](seed=seed + 9999)}
    while g.decision is not None and g.state.turn <= turns:
        r = agents[g.decision.player].act(g, g.decision)
        g.step(r[0] if isinstance(r, tuple) else r)
    return list(g.history)


def test_same_seed_same_game(vleaf):
    assert _play(vleaf, 7005) == _play(vleaf, 7005)


def test_sub_base_is_the_value_agent(vleaf):
    """A decision outside search_types is answered exactly as ValueGreedyAgent2 (seed + 1, same salt) does."""
    for p in positions(('card_use', 'place_influence', 'choose_option'), 1):
        g = rebuild(p)
        ag = sa.SearchAgent(vleaf, seed=5, salt='t', **SMALL)
        ref = va.ValueGreedyAgent2(vleaf.model, seed=6, salt='t', k=SMALL['k'])  # k is shared with the inner agent
        a, _ = ag.act(g, g.decision)
        b, _ = ref.act(g, g.decision)
        assert a.key == b.key and ag.last == ref.last


def test_play_card_is_searched(vleaf):
    p = positions(('play_card',), 1)[0]
    g = rebuild(p)
    ag = sa.SearchAgent(vleaf, seed=5, salt='t', **SMALL)
    ag.act(g, g.decision)
    li = ag.last_info
    assert li['mode'] == 'search2' and li['clones'] > li['n_eval'] and li['leaves'] > 0


def test_linear_leaf_range_and_vp():
    L = sa.make_leaf('linear')
    g = rebuild(positions(('play_card',), 1)[0])
    side = g.decision.player
    r = L.row(g, side)
    p0 = L.predict([r])[0]
    assert 0.0 < p0 < 1.0
    r2 = r.copy(); r2[0] += 3
    assert L.predict([r2])[0] > p0
    # both seats see the same public board: the board terms are antisymmetric
    ru, ra = L.row(g, Side.USSR), L.row(g, Side.USA)
    import linear_eval as le
    for t in ('vp', 'bg', 'countries', 'space', 'china'):
        i = le.TERMS.index(t)
        assert ru[i] == -ra[i], t
