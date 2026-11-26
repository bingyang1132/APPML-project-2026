"""Fairness test of the search player (reduced version of tests/test_no_leak.py, same worlds and positions).

    PY=python   # numpy + torch
    cd <repo>/pipeline
    TS_ENV_DIR=../third_party/ts-env $PY search/tests/test_search_leak.py --workers 16 --out <json>
    TS_ENV_DIR=... LEAK_WORKERS=16 $PY -m pytest search/tests/test_search_leak.py -q -s

Positions: tests/test_no_leak.py's stored positions ($LEAK_DIR/positions.jsonl; 320 in the acceptance run). For each, world
W_0 = the real position, W_1..W_R = pinned clones with ALL of the mover's hidden state rerandomized (unknown
opponent hand + deck reshuffled together, a hidden opponent headline redrawn, game RNG reseeded) by
test_no_leak.rerandomize (code independent of the agent's determinize).
Fair: the chosen action and every option value (bit for bit) must be identical in W_0..W_R.
Control: the same agent with --oracle-peek must differ somewhere (otherwise the test has no power).

Configs:
  A  V leaf (r1_N_s0), the 2-ply search on PLAY_CARD, CARD_USE and HEADLINE roots (so the tree, not the inner
     value agent, makes these decisions), n_me 6, m_opp 4, k 4 -- every play_card, 20 card_use and 15 headline
     positions (10 with a hidden opponent pick).
  B  hand-written linear leaf, sub='own' (every decision type through the tree), n_me 4, m_opp 3, k 3, on 40
     positions of all types.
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
sys.path.insert(0, str(HERE.parents[1] / 'tests'))
import search_agent as sa  # noqa: E402
import test_no_leak as tnl  # noqa: E402
import value_agent2 as va  # noqa: E402

WORKERS = int(os.environ.get('LEAK_WORKERS', '16'))
N_RERAND = int(os.environ.get('LEAK_RERAND', '2'))
CONFIGS = {
    'A': dict(leaf='r1_N_s0', n_me=6, m_opp=4, k=4, depth=2, search_types=('play_card', 'card_use', 'headline'),
              sub='base'),
    'B': dict(leaf='linear', n_me=4, m_opp=3, k=3, depth=2, search_types=('play_card',), sub='own'),
}
_LEAVES = {}


def _init():
    import torch
    torch.set_num_threads(1)


def agent(cfg, peek=False):
    c = dict(CONFIGS[cfg]); leaf = c.pop('leaf')
    if leaf not in _LEAVES:
        _LEAVES[leaf] = sa.make_leaf(leaf)
    return sa.SearchAgent(_LEAVES[leaf], seed=4242, salt='leak', oracle_peek=peek, **c)


def run_one(game, cfg, peek=False):
    ag = agent(cfg, peek)
    a, _ = ag.act(game, game.decision)
    return {'chosen': a.key, 'values': {k: float(v).hex() for k, v in (ag.last or {}).items()},
            'mode': (ag.last_info or {}).get('mode')}


def select_positions():
    P = [json.loads(l) for l in open(tnl.POS_FILE)]
    a = [p for p in P if p['type'] == 'play_card']
    a += [p for p in P if p['type'] == 'card_use'][:20]
    a += [p for p in P if p['type'] == 'headline' and p['cat'] == 'headline_hidden'][:10]
    a += [p for p in P if p['type'] == 'headline' and p['cat'] != 'headline_hidden'][:5]
    rng = random.Random(7)
    rest = list(P); rng.shuffle(rest)
    b = []
    for t in ('play_card', 'card_use', 'headline', 'place_influence', 'realign_target', 'choose_option',
              'remove_influence', 'confirm', 'choose_country', 'coup_target', 'discard_card', 'choose_card'):
        b += [p for p in rest if p['type'] == t][:4]
    return [(p, 'A') for p in a] + [(p, 'B') for p in b[:40]]


def check(job):
    pos, cfg, n_rerand = job
    t0 = time.perf_counter()
    g0 = tnl.rebuild(pos)
    me = g0.decision.player
    base = run_one(g0, cfg)
    basep = run_one(g0, cfg, peek=True)
    out = {'seed': pos['seed'], 'step': pos['step'], 'type': pos['type'], 'cat': pos['cat'], 'cfg': cfg,
           'mode': base['mode'], 'n_opt': len(g0.decision.options), 'fair_ok': True, 'peek_ok': True, 'diff': []}
    rng = random.Random(va._h('search-leak', pos['seed'], pos['step']))
    for r in range(n_rerand):
        w = tnl.make_world(g0, me, rng)
        res = run_one(w, cfg)
        if res != base:
            out['fair_ok'] = False
            out['diff'].append({'r': r, 'chosen': (base['chosen'], res['chosen']),
                                'keys': [k for k in base['values'] if base['values'][k] != res['values'].get(k)][:6]})
        if run_one(w, cfg, peek=True) != basep:
            out['peek_ok'] = False
    out['seconds'] = round(time.perf_counter() - t0, 1)
    return out


def run(workers=WORKERS, n_rerand=N_RERAND, out_path=None):
    jobs = [(p, c, n_rerand) for p, c in select_positions()]
    t0 = time.perf_counter()
    with mp.get_context('spawn').Pool(workers, initializer=_init) as pool:
        rows = list(pool.imap_unordered(check, jobs))
    s = {'positions': len(rows), 'rerand_each': n_rerand, 'by_cfg': dict(Counter(r['cfg'] for r in rows)),
         'by_mode': dict(Counter(f"{r['cfg']}:{r['mode']}" for r in rows)),
         'fair_fail': sum(not r['fair_ok'] for r in rows),
         'peek_differs': sum(not r['peek_ok'] for r in rows),
         'peek_differs_by_cfg': dict(Counter(r['cfg'] for r in rows if not r['peek_ok'])),
         'minutes': round((time.perf_counter() - t0) / 60, 1), 'engine': sa.tsenv2.provenance()['engine_commit'],
         'failures': [r for r in rows if not r['fair_ok']][:20]}
    if out_path:
        Path(out_path).write_text(json.dumps({'summary': s, 'rows': rows}, indent=1))
    return s


_S = None


def _summary():
    global _S
    if _S is None:
        out = tnl.DATA / 'leak_test_search.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        _S = run(out_path=str(out))
        print(json.dumps({k: v for k, v in _S.items() if k != 'failures'}, indent=1))
    return _S


def test_enough_positions():
    assert _summary()['positions'] >= 60


def test_search_is_invariant():
    s = _summary()
    assert s['fair_fail'] == 0, s['failures']


def test_oracle_peek_is_detected():
    s = _summary()
    assert s['peek_differs'] > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=WORKERS)
    ap.add_argument('--rerand', type=int, default=N_RERAND)
    ap.add_argument('--out', default=str(tnl.DATA / 'leak_test_search.json'))
    a = ap.parse_args()
    sa.tsenv2.require()
    s = run(a.workers, a.rerand, a.out)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
