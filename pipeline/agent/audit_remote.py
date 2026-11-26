"""Same-node engine audit of the remote round-2 blocks (2026-11-26): the audit tag (reference engine dd93090, groups
`<group>__audit<seed>`, one seed x both sides each, 5 seeds per group fixed in advance by hash) against the main tag
(fast engine 544e59a) of the SAME node, compared with agent/audit_engine.compare (history, result fields, value_notes,
dec). Reads collected copies in remote_in/<host>/<tag>/.

    python agent/audit_remote.py --main remote_in/eda01/r2_main --audit remote_in/eda01/r2_audit --out <json>
"""
import argparse, glob, json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_engine import compare  # noqa: E402


def rows_logs(d, name):
    f = Path(d) / f'{name}.jsonl'
    if not f.exists():
        return {}, {}
    R = {(r['seed'], r['side']): r for r in map(json.loads, filter(str.strip, open(f))) if 'error' not in r}
    L = {}
    lf = Path(d) / f'{name}.log.jsonl'
    if lf.exists():
        for line in open(lf):
            l = json.loads(line)
            if 'history' in l:
                L[(l['seed'], l['side'])] = l
    return R, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main', required=True)
    ap.add_argument('--audit', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res, per = [], defaultdict(lambda: [0, 0, 0])
    for f in sorted(glob.glob(f'{a.audit}/*__audit*.jsonl')):
        if f.endswith('.log.jsonl'):
            continue
        an = Path(f).stem; base = an.split('__audit')[0]
        AR, AL = rows_logs(a.audit, an); MR, ML = rows_logs(a.main, base)
        for key, ar in AR.items():
            if key not in MR:
                per[base][2] += 1; continue   # main game not finished yet
            ar = {**ar, 'group': base}   # the audit group name carries the __audit<seed> suffix
            d = compare('r1', MR[key], ML.get(key, {'history': None}), ar, AL.get(key, {'history': None}))
            res.append({'group': base, 'seed': key[0], 'side': key[1], 'identical': not d, 'diffs': d[:10],
                        'steps': len((AL.get(key) or {}).get('history') or [])})
            per[base][0 if not d else 1] += 1
    out = {'main': a.main, 'audit': a.audit, 'games': len(res), 'identical': sum(r['identical'] for r in res),
           'mismatches': [r for r in res if not r['identical']],
           'per_group': {k: {'identical': v[0], 'different': v[1], 'pending': v[2]} for k, v in sorted(per.items())},
           'rows': res}
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f"{a.main}: {out['identical']}/{out['games']} identical, {len(out['mismatches'])} mismatches, "
          f"pending {sum(v[2] for v in per.values())}")
    for m in out['mismatches'][:5]:
        print('  MISMATCH', m['group'], m['seed'], m['side'], m['diffs'][:3])


if __name__ == '__main__':
    main()
