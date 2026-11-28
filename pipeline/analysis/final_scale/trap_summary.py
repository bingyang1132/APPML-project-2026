"""Final-player rescale, descriptive (post hoc): how often the trap mask changed the plan player's choice.

Rows of final_scale/games carry the plan player's trap_decisions / trap_changed (the value opponent's are not logged).
Per configuration of the plan player and section: games, share of games with >= 1 changed decision, changed decisions
per game, decisions with a trapped option per game, CPU seconds per game; errors / aborted rows.

    python analysis/final_scale/trap_summary.py --out <data>/final_scale/analysis/trap_summary.json
"""
from __future__ import annotations

import os
import argparse, json
from collections import defaultdict
from pathlib import Path

D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    man = json.load(open(D / 'plans/manifest.json'))['entries']
    acc = defaultdict(lambda: [0, 0, 0, 0, 0.0])
    bad = []
    for e in man:
        for r in map(json.loads, open(e['file'])):
            if 'error' in r or r.get('aborted'):
                bad.append([e['file'], r['seed'], r['side'], r.get('error')]); continue
            k = (e['A'], 'SG' if e['B'] == 'SG' else 'V')
            x = acc[k]; x[0] += 1; x[1] += int((r.get('trap_changed') or 0) > 0); x[2] += r.get('trap_changed') or 0
            x[3] += r.get('trap_decisions') or 0; x[4] += r.get('cpu_seconds') or 0
    res = {'bad_rows': bad, 'by': {f'{c}|{col}': dict(games=v[0], share_changed=v[1] / v[0], changed_per_game=v[2] / v[0],
                                                      trapped_per_game=v[3] / v[0], cpu=v[4] / v[0])
                                   for (c, col), v in sorted(acc.items())}}
    tot = [sum(v[i] for v in acc.values()) for i in range(5)]
    res['all'] = dict(games=tot[0], share_changed=tot[1] / tot[0], changed_per_game=tot[2] / tot[0],
                      trapped_per_game=tot[3] / tot[0], cpu=tot[4] / tot[0])
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res['all'], indent=1), len(bad), 'bad rows')
    for k, v in res['by'].items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
