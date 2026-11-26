"""Step-by-step comparison of re-played games with the recorded ones (cross-machine consistency check).

    python remote/compare_games.py --ref <dir with reference <group>.log.jsonl / .jsonl> [--ref ...] --new <dir> [--new <dir> ...]
                                   [--json out.json]

A game is (group, seed, side). For every game in --new that also exists in --ref: the action histories are compared
step by step (first differing step = first divergent decision; its mover and decision type are recovered by
replaying the reference history on the engine), and the result rows (winner, win_reason, final_turn, final_vp,
final_defcon, steps) are compared. Per-decision rate = first divergences / decisions compared (a game's decisions
are counted up to and including its first divergence; after it the two games are different games).
"""
from __future__ import annotations

import argparse, json, sys
from collections import defaultdict
from pathlib import Path

RESULT = ('winner', 'win_reason', 'final_turn', 'final_vp', 'final_defcon', 'steps')


def load(d: Path, groups=None):
    logs, rows = {}, {}
    for f in sorted(d.glob('*.log.jsonl')):
        g = f.name[:-len('.log.jsonl')]
        if groups and g not in groups:
            continue
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            logs[(r['group'], r['seed'], r['side'])] = r
        rf = d / f'{g}.jsonl'
        if rf.exists():
            for l in open(rf):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if 'error' not in r:
                    rows[(r['group'], r['seed'], r['side'])] = r
    return logs, rows


def decision_at(seed, history, step):
    """(mover label, decision type, n options, recorded action) at `step` of the reference history."""
    try:
        from twilight import Game
        g = Game(seed=seed)
        for a in history[:step]:
            g.step(next(o for o in g.decision.options if o.key == a))
        d = g.decision
        return d.player.label, d.type.value, len(d.options)
    except Exception as e:  # noqa: BLE001
        return None, f'replay failed: {e}', None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', action='append', required=True)
    ap.add_argument('--new', action='append', required=True)
    ap.add_argument('--json')
    ap.add_argument('--no-replay', action='store_true', help='do not replay to name the divergent decision')
    a = ap.parse_args()
    if not a.no_replay:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import tsenv2  # noqa: F401
    report = {}
    for nd in a.new:
        new_logs, new_rows = load(Path(nd))
        ref_logs, ref_rows = {}, {}
        for rd in a.ref:
            l_, r_ = load(Path(rd), {k[0] for k in new_logs}); ref_logs.update(l_); ref_rows.update(r_)
        per = defaultdict(lambda: {'games': 0, 'identical': 0, 'result_equal': 0, 'decisions': 0, 'diverged': 0})
        details = []
        for key in sorted(new_logs):
            if key not in ref_logs:
                continue
            h1, h2 = ref_logs[key]['history'], new_logs[key]['history']
            first = next((i for i, (x, y) in enumerate(zip(h1, h2)) if x != y), None)
            if first is None and len(h1) != len(h2):
                first = min(len(h1), len(h2))
            r1, r2 = ref_rows.get(key, {}), new_rows.get(key, {})
            res_eq = all(r1.get(k) == r2.get(k) for k in RESULT)
            p = per[key[0]]
            p['games'] += 1; p['identical'] += first is None and res_eq; p['result_equal'] += res_eq
            p['decisions'] += len(h1) if first is None else first + 1
            p['diverged'] += first is not None
            if first is not None:
                mover, dtype, nopt = (None, None, None) if a.no_replay else decision_at(key[1], h1, first)
                details.append({'group': key[0], 'seed': key[1], 'side': key[2], 'first_step': first,
                                'len_ref': len(h1), 'len_new': len(h2), 'mover': mover,
                                'mover_is_player': mover == key[2] if mover else None, 'dtype': dtype, 'n_options': nopt,
                                'ref_action': h1[first] if first < len(h1) else None,
                                'new_action': h2[first] if first < len(h2) else None,
                                'ref_result': [r1.get(k) for k in RESULT], 'new_result': [r2.get(k) for k in RESULT],
                                'history_prefix': h1[:first]})
        tot = {k: sum(p[k] for p in per.values()) for k in ('games', 'identical', 'result_equal', 'decisions', 'diverged')}
        print(f'== {nd}  vs  {" + ".join(a.ref)}')
        for g, p in sorted(per.items()):
            print(f"  {g:24s} games {p['games']:3d}  step-identical {p['identical']:3d}  result-equal {p['result_equal']:3d}  "
                  f"diverged {p['diverged']:3d}  ({p['diverged']}/{p['decisions']} decisions)")
        if tot['games']:
            print(f"  TOTAL {tot['games']} games: {tot['identical']} step-identical ({tot['identical']/tot['games']:.1%}), "
                  f"{tot['result_equal']} same result, {tot['diverged']} diverged; per decision "
                  f"{tot['diverged']}/{tot['decisions']} = {tot['diverged']/max(1, tot['decisions']):.2e}")
        for d in details:
            print(f"    DIVERGE {d['group']} {d['seed']} {d['side']} at step {d['first_step']}/{d['len_ref']} "
                  f"({d['mover']} {d['dtype']}, {d['n_options']} options): ref {d['ref_action']!r} new {d['new_action']!r}; "
                  f"result {d['ref_result'][:4]} -> {d['new_result'][:4]}")
        report[nd] = {'per_group': dict(per), 'total': tot, 'divergences': details}
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
