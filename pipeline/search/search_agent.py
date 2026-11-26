"""Depth-limited expectimax-style search player (me: max, opponent: min, hidden information / dice: sample mean).

    import sys; sys.path.insert(0, '<repo>/pipeline/search')
    import search_agent as sa                   # imports tsenv2 first (engine = $TS_ENV_DIR)
    ag = sa.SearchAgent(sa.make_leaf('r1_N_s0'), seed=0, salt='a')   # V leaf; sa.make_leaf('linear') = hand-written
    action, note = ag.act(game, game.decision)
    ag.last_info                                 # per-decision stats (mode, clones, leaves, seconds, ...)

Tree (one decision of `me`; nothing of value_agent2.py is changed, its helpers are reused):

  root   my legal options -> allowed (--rules safe: corrected scoring-card rule) -> ranked by the static scorer
         (safe_greedy_static `_value`), the top `n_me` evaluated (next batch while every evaluated one is masked).
  sample j = 0..k-1 (common random numbers: the same seeds for every option): c = clone of the real game,
         determinize(c, me) (opponent's unknown hand + draw pile redrawn from my unseen pool, a hidden opponent
         headline drawn stratified from headline_candidates), game RNG reseeded (future dice), pinned (nested clones
         reproduce the sampled world) -- exactly value_agent2.ValueGreedyAgent2.simulate's first steps.
  my move: c.step(option); the rest of the current action round is played out (my sub-decisions by the completer,
         the opponent's in-round decisions by value_agent2.Adversary = safe_greedy_static that also takes a
         DEFCON-lowering option while I am phasing at DEFCON <= 2). Lethal = the game ended in that round and I lost
         (--rules safe masks an option lethal in any sample, as the value agent does).
  node   at the start of the next action round, if plies remain and the next decision is a PLAY_CARD of side p:
         p's allowed cards (scoring-card rule, statically self-lethal ones dropped while others exist) ranked by the
         static scorer FROM p's VIEW IN THE SAMPLED WORLD (the opponent answers with its sampled hand), the top
         `m_opp` (p = opponent) / `n_me2` (p = me, depth 3) expanded: clone, play the card, play out p's round
         (p's decisions by the completer, the other side's by the Adversary against p), recurse. Aggregation:
         opponent = min (or opp_alpha * min + (1 - opp_alpha) * mean), me = max.
  leaf   game over: exact (1 / 0.5 / 0 for me); else leaf(c, me) -- always from MY seat (`featurize(c, me)` for V),
         so V is never asked for the opponent's view.
  value(option) = mean over samples of the sample's tree value; choose argmax over unmasked options (ties: Random(seed)).

Which decisions are searched: `search_types` (default PLAY_CARD in an action round) at `plies` = depth (2 = my move +
the opponent's reply); a HEADLINE is simultaneous: searched with plies 1 when 'headline' is in search_types (the
leaf is read after both headlines resolved). Every other decision goes to `sub`: 'base' = an inner
ValueGreedyAgent2 with the same V / rules / prune / k / salt (exactly the existing value player; V leaf only), or
'own' = this tree with plies 1 (leaf read at the end of my round), required for the hand-written leaf.

Fairness: the only information used is the real game's public state and my hand (clone + determinize), as in the
value agent; --oracle-peek (DIAGNOSTIC, NOT FAIR) skips determinization and dice reseeding (one sample).
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import random, sys, time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'agent'))
sys.path.insert(0, str(HERE))
import tsenv2  # noqa: E402,F401

import numpy as np  # noqa: E402
from twilight import Side  # noqa: E402
from twilight.baselines import AGENTS  # noqa: E402
from twilight.data import CARDS  # noqa: E402
from twilight.decisions import ActionKind, DecisionType  # noqa: E402
from twilight.enums import Phase  # noqa: E402
from twilight.observe import observe  # noqa: E402

import value_agent2 as va  # noqa: E402
from features2 import featurize  # noqa: E402

DTYPES = {t.value: t for t in DecisionType}


# ------------------------------------------------------------------------------------------------ leaves
class VLeaf:
    """V(featurize(game, side)): the APPML v2 MLP, P(side wins) from side's own observation."""
    kind = 'v'

    def __init__(self, model):
        self.model = va.load_value(model)
        self.name = getattr(self.model, 'name', str(model))

    def row(self, game, side):
        return featurize(game, side)

    def predict(self, rows) -> np.ndarray:
        return np.asarray(self.model(np.stack(rows)), dtype=np.float64).reshape(-1)


def make_leaf(spec):
    """'linear' (hand-written, search/linear_eval.py) or any common.load_model name / path / callable."""
    if isinstance(spec, str) and spec.startswith('linear'):
        from linear_eval import LinearLeaf
        return LinearLeaf()
    if hasattr(spec, 'row') and hasattr(spec, 'predict'):
        return spec
    return VLeaf(spec)


# ------------------------------------------------------------------------------------------------ the agent
class SearchAgent:
    name = 'search'
    ROUND_STEPS = 300   # atomic steps of one round's play-out

    def __init__(self, leaf, seed: int = 0, *, n_me: int = 6, m_opp: int = 4, k: int = 4, depth: int = 2,
                 n_me2: int = 3, search_types=('play_card',), sub: str = 'base', rules: str = 'safe',
                 prune: int | None = 10, opp_alpha: float = 1.0, salt: str = '', oracle_peek: bool = False,
                 completer: str = 'safe_greedy_static', scorer: str = 'safe_greedy_static',
                 mask_opponent: str = 'safe_greedy_static'):
        self.leaf = make_leaf(leaf)
        if sub == 'base' and not isinstance(self.leaf, VLeaf):
            raise ValueError("sub='base' (the value agent) needs a V leaf; use sub='own'")
        if sub not in ('base', 'own'):
            raise ValueError("sub must be 'base' or 'own'")
        self.n_me, self.m_opp, self.k, self.depth, self.n_me2 = int(n_me), int(m_opp), max(1, int(k)), int(depth), int(n_me2)
        self.search_types = {DTYPES[t] if isinstance(t, str) else t for t in search_types}
        self.sub, self.rules, self.opp_alpha, self.salt, self.oracle_peek = sub, rules, float(opp_alpha), salt, oracle_peek
        self.rng = random.Random(seed)
        value = self.leaf.model if isinstance(self.leaf, VLeaf) else (lambda X: np.full(len(X), 0.5, np.float32))
        # inner value agent: sub-decisions (sub='base') and the shared machinery (seeds, static scorer, agents)
        self.base = va.ValueGreedyAgent2(value, seed=seed + 1, completer=completer, scorer=scorer, rules=rules,
                                         prune=prune, k=k, salt=salt, oracle_peek=oracle_peek,
                                         mask_opponent=mask_opponent)
        self.completer, self.mask_opponent = completer, mask_opponent
        self.last: dict | None = None
        self.last_info: dict | None = None
        self._peek_dice = self._peek_hidden = False   # test-only ablations

    # -- helpers ------------------------------------------------------------------------------------------------
    def _seed(self, game, j, *path):
        return va._h(self.salt, 'search', game.seed, len(game.history), j, *path)

    def _scores(self, game, decision, side, options):
        obs = observe(game.state, side, decision)
        sc = self.base._scorer
        return [float(sc._value(game, decision, side, a, obs)) for a in options]

    def _allowed(self, game, decision):
        opts = list(decision.options)
        if self.rules == 'safe':
            return va.scoring_rule(game, decision, opts) or opts
        return opts

    def _play_round(self, c, mover, comp, adv) -> None:
        """Play out the current action round of `c` (mover's decisions by comp, the other side's by adv)."""
        seq0, turn0 = c.state.ar_sequence, c.state.turn
        m = 0
        while c.decision is not None and c.state.ar_sequence == seq0 and c.state.turn == turn0 and m < self.ROUND_STEPS:
            va.check_not_over(c)
            d = c.decision
            c.step(va._act(comp if d.player is mover else adv, c, d)); m += 1
        self._steps += m

    def _is_branch(self, c) -> bool:
        d = c.decision
        return (d is not None and d.type is DecisionType.PLAY_CARD and c.state.phase is Phase.ACTION_ROUND
                and len(d.options) > 1)

    # -- tree -----------------------------------------------------------------------------------------------------
    def _node(self, c, me, plies, game, j, path):
        """Tree of `c` (a sampled world at a round boundary): ('x', exact) | ('l', leaf row index) |
        ('min'/'max', [children])."""
        if c.decision is None:
            return ('x', va.outcome(c.state, me))
        if plies <= 0 or not self._is_branch(c):
            self._rows.append(self.leaf.row(c, me))
            return ('l', len(self._rows) - 1)
        d = c.decision; p = d.player
        opts = self._allowed(c, d)
        sc = self._scores(c, d, p, opts)
        order = sorted(range(len(opts)), key=lambda i: -sc[i])
        lethal = self.base._lethal
        safe_order = [i for i in order if sc[i] > lethal] or order
        width = self.m_opp if p is not me else self.n_me2
        pick = [opts[i] for i in safe_order[:max(1, width)]]
        children = []
        for bi, b in enumerate(pick):
            cb = c if bi == len(pick) - 1 else c.clone()
            if cb is not c:
                self._clones += 1
            comp = self.base._agent(self.completer, self._seed(game, j, *path, bi, 'c'))
            adv = va.Adversary(self.base._agent(self.mask_opponent, self._seed(game, j, *path, bi, 'a')), p)
            cb.step(b)
            self._play_round(cb, p, comp, adv)
            children.append(self._node(cb, me, plies - 1, game, j, path + (bi,)))
        return ('max' if p is me else 'min', children)

    def _reduce(self, t, vals):
        kind, x = t
        if kind == 'x':
            return float(x)
        if kind == 'l':
            return float(vals[x])
        v = [self._reduce(ch, vals) for ch in x]
        if kind == 'max':
            return max(v)
        lo = min(v)
        return lo if self.opp_alpha >= 1.0 else self.opp_alpha * lo + (1.0 - self.opp_alpha) * float(np.mean(v))

    def _sample(self, game, action, me, j, hl, plies):
        """One sample of one root option: (tree, lethal, stochastic)."""
        s = self.base.seeds(game, j)
        c = game.clone(); self._clones += 1
        used_hidden = va.hidden_headline(c.state, me) is not None
        if s['hidden'] is not None and not self._peek_hidden:
            va.determinize(c, me, random.Random(s['hidden']), hl)
        if s['dice'] is not None and not self._peek_dice:
            c.state.rng.seed(s['dice'])
        if not self.oracle_peek:
            va.add_pin(c)
        unseen0 = va._hidden_set(c.state, me)
        rng0 = c.state.rng.getstate()
        comp = self.base._agent(self.completer, s['completer'])
        adv = va.Adversary(self.base._agent(self.mask_opponent, s['adversary']), me)
        c.step(action)
        self._play_round(c, me, comp, adv)
        lethal = c.decision is None and c.state.winner is me.opponent
        branch = plies > 1 and self._is_branch(c)
        tree = self._node(c, me, plies - 1, game, j, ())
        tie = any(bool(getattr(getattr(a, 'rng', None), 'tie', False)) for a in (comp, adv.base))
        stochastic = (used_hidden or branch or tie or c.state.rng.getstate() != rng0
                      or bool(unseen0 - va._hidden_set(c.state, me)))
        return tree, lethal, stochastic

    def search(self, game, decision, plies):
        me = decision.player
        allowed = self._allowed(game, decision)
        safety = self.rules == 'safe'
        sc = self._scores(game, decision, me, allowed)
        ranked = [allowed[i] for i in sorted(range(len(allowed)), key=lambda i: -sc[i])]
        static = {a.key: s <= self.base._lethal for a, s in zip(allowed, sc)} if safety else {}
        cands = None if (self.oracle_peek or self._peek_hidden) else va.headline_candidates(game, me)
        if cands is not None:
            perm = list(cands); random.Random(va._h(self.salt, 'headline', game.seed, len(game.history))).shuffle(perm)
        hl = (lambda j: perm[j % len(perm)]) if cands is not None else (lambda j: None)
        self._rows, self._clones, self._steps = [], 0, 0
        ev, trees, leth, nsamp = [], [], [], []
        start = 0
        while start < len(ranked):
            batch = ranked[start:start + self.n_me]; start += self.n_me
            for a in batch:
                t0, l0, st0 = self._sample(game, a, me, 0, hl(0), plies)
                ts, ls = [t0], [l0]
                if st0 and not self.oracle_peek:
                    for j in range(1, self.k):
                        t, l, _ = self._sample(game, a, me, j, hl(j), plies)
                        ts.append(t); ls.append(l)
                ev.append(a); trees.append(ts); leth.append(any(ls)); nsamp.append(len(ts))
            if not safety or not all(l or static.get(a.key, False) for a, l in zip(ev, leth)):
                break
        vals = self.leaf.predict(self._rows) if self._rows else np.zeros(0)
        values = np.array([float(np.mean([self._reduce(t, vals) for t in ts])) for ts in trees])
        leth = np.array(leth, bool)
        pool = va.ValueGreedyAgent2.choice_pool(ev, leth, static, safety)
        best = float(values[pool].max())
        tied = [ev[i] for i in pool if values[i] >= best - 1e-9]
        a = self.rng.choice(tied)
        self.last = {o.key: float(x) for o, x in zip(ev, values)}
        masked = sum(bool(l) or static.get(o.key, False) for o, l in zip(ev, leth)) if safety else 0
        return a, best, float(values.min()), {'n_allowed': len(allowed), 'n_eval': len(ev), 'n_lethal': int(leth.sum()),
                                              'masked': int(masked), 'samples': int(sum(nsamp)), 'tied': len(tied)}

    # -- choosing ---------------------------------------------------------------------------------------------------
    def act(self, game, decision):
        self.last = None; self.last_info = None
        if len(decision.options) == 1:
            return decision.options[0], None
        t0 = time.perf_counter()
        st = game.state
        if decision.type in self.search_types and (decision.type is not DecisionType.PLAY_CARD
                                                   or st.phase is Phase.ACTION_ROUND):
            plies = 1 if decision.type is DecisionType.HEADLINE else self.depth
            mode = f'search{plies}'
        elif self.sub == 'own':
            plies, mode = 1, 'own1'
        else:
            a, note = self.base.act(game, decision)
            li = dict(self.base.last_info or {})
            self.last = self.base.last
            self.last_info = {'mode': 'base', 'n_legal': len(decision.options), 'n_allowed': li.get('n_allowed'),
                              'n_eval': li.get('n_eval'), 'n_lethal': li.get('n_lethal', 0),
                              'clones': None, 'leaves': None, 'seconds': time.perf_counter() - t0}
            return a, note
        a, best, worst, info = self.search(game, decision, plies)
        self.last_info = {'mode': mode, 'n_legal': len(decision.options), **info, 'clones': self._clones,
                          'leaves': len(self._rows), 'steps': self._steps, 'seconds': time.perf_counter() - t0}
        note = f'V={best:.3f}, min {worst:.3f}, {mode}'
        if info['masked']:
            note += f", masked {info['masked']}/{info['n_eval']}"
        return a, note


# ------------------------------------------------------------------------------------------------ registry
def factory(leaf_spec='r1_N_s0', **kw):
    """AGENTS-style constructor (seed=int) for a fixed configuration; the leaf is loaded once per process."""
    cache = {}

    def make(seed: int = 0):
        if 'leaf' not in cache:
            cache['leaf'] = make_leaf(leaf_spec)
        return SearchAgent(cache['leaf'], seed=seed, **kw)
    return make


def register(agents=AGENTS) -> None:
    """Adds `search:<model>` names (default budget) without touching existing names (setdefault)."""
    agents.setdefault('search:r1_N_s0', factory('r1_N_s0'))
    agents.setdefault('search:linear', factory('linear', sub='own'))
