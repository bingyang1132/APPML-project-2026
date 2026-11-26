"""Engine audit: compares rerun games (run_search.py --only, other engine) with the recorded games of the same seeds.

    python search/audit_compare.py --audit-dir <dir with rerun *.jsonl / *.log.jsonl> --plan <main plan or audit plan>
                                   [--ref-dirs sweep final] [--json out.json]

For each rerun (group, seed, side): the reference row and log are looked up in the group's recorded file (the plan's
out_dir, else the first of --ref-dirs that has `<group>.jsonl`). Compared:
  - row: every field except wall/think times (seconds, p_seconds, o_seconds, p_search_s) and `engine`;
  - history: action for action (first divergent step reported);
  - per-decision log `dec`: every entry except the time (index 9); the search values (index 10 = best value,
    index 11 = digest of all evaluated option values) only when both sides logged them.
Also prints paired wall times (reference vs rerun) per group.
"""
from __future__ import annotations

import argparse, json, os
from collections import defaultdict
from pathlib import Path

TIME = {'seconds', 'p_seconds', 'o_seconds', 'p_search_s', 'engine'}


def rows(f):
    return {(r['seed'], r['side']): r for r in (json.loads(l) for l in open(f) if l.strip()) if 'error' not in r}


def logs(f):
    return {(r['seed'], r['side']): r for r in (json.loads(l) for l in open(f) if l.strip())}


def cmp_dec(a, b):
    if len(a) != len(b):
        return f'dec length {len(a)} vs {len(b)}'
    nv = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x[:9] != y[:9]:
            return f'dec[{i}] {x[:9]} vs {y[:9]}'
        if len(x) > 10 and len(y) > 10:
            nv += 1
            if x[10] != y[10] or x[11] != y[11]:
                return f'dec[{i}] values {x[10:12]} vs {y[10:12]}'
    return nv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit-dir', required=True)
    ap.add_argument('--plan', required=True)
    _S = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[2] / 'runs' / 'data')) / 'search'
    ap.add_argument('--ref-dirs', nargs='+', default=[str(_S / 'final'), str(_S / 'sweep')])
    ap.add_argument('--ref-engine', help='only reference rows with this engine tag (missing tag = dd93090)')
    ap.add_argument('--json')
    a = ap.parse_args()
    plan = {g['name']: g for g in json.load(open(a.plan))}
    res, times = [], defaultdict(list)
    for f in sorted(Path(a.audit_dir).glob('*.jsonl')):
        if f.name.endswith('.log.jsonl') or f.name == 'errors.jsonl':
            continue
        name = f.name[:-len('.jsonl')]
        g = plan.get(name, {})
        dirs = ([g['out_dir']] if g.get('out_dir') else []) + a.ref_dirs
        ref = next((Path(d) / f.name for d in dirs if (Path(d) / f.name).exists()), None)
        R, L = rows(f), logs(f.with_name(name + '.log.jsonl'))
        RR, RL = rows(ref), logs(ref.with_name(name + '.log.jsonl'))
        for k, r in sorted(R.items()):
            out = {'group': name, 'seed': k[0], 'side': k[1]}
            q = RR.get(k)
            if q is None or (a.ref_engine and q.get('engine', 'dd93090') != a.ref_engine):
                out['status'] = 'no reference (yet)'; res.append(out); continue
            diffs = [x for x in sorted(set(r) | set(q)) if x not in TIME and x in r and x in q and r[x] != q[x]]
            h1, h2 = L[k]['history'], RL[k]['history']
            hd = next((i for i, (x, y) in enumerate(zip(h1, h2)) if x != y), None)
            if hd is None and len(h1) != len(h2):
                hd = min(len(h1), len(h2))
            dc = cmp_dec(L[k]['dec'], RL[k]['dec'])
            ok = not diffs and hd is None and isinstance(dc, int)
            out.update(status='identical' if ok else 'DIFFERENT', row_diffs={x: (q[x], r[x]) for x in diffs},
                       history_first_diff=hd, history_len=len(h1), dec=dc, ref_engine=q.get('engine', 'dd93090'),
                       run_engine=r.get('engine'), ref_seconds=q['seconds'], run_seconds=r['seconds'],
                       ref_p_seconds=q['p_seconds'], run_p_seconds=r['p_seconds'], score=r['score'])
            if ok:
                times[name].append((q['seconds'], r['seconds'], q['p_seconds'], r['p_seconds']))
            res.append(out)
    n = defaultdict(int)
    for o in res:
        n[o['status']] += 1
        if o['status'] == 'DIFFERENT':
            print('DIFFERENT', json.dumps(o))
    print(dict(n), 'value-logged decisions compared:', sum(o['dec'] for o in res if isinstance(o.get('dec'), int)))
    for name, t in sorted(times.items()):
        s = [sum(x[i] for x in t) for i in range(4)]
        print(f'{name}: {len(t)} games, wall ref {s[0]/len(t):.0f}s run {s[1]/len(t):.0f}s (x{s[0]/s[1]:.2f}), '
              f'player think ref {s[2]/len(t):.0f}s run {s[3]/len(t):.0f}s')
    if a.json:
        Path(a.json).write_text(json.dumps({'counts': n, 'games': res}, indent=1))


if __name__ == '__main__':
    main()
