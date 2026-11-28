"""Checks of replay_settled.py (the settled-reading rescale section 0.6).

  off: a --settled 0 run on the first N jobs must reproduce the metric-validity replay (analysis_metric/replay, same
       jobs, same order): keys, pool, owner, sample index, exact outcomes, and the raw value of every common model
       (max abs diff; batch-size float noise only).
  on:  a --settled 1 run: for every decision that the settled offline ranking (settled/ranking/decisions.pkl) also
       has, the option means over samples 0-3 of the 40 scale nets (exact outcomes substituted) must equal its v_set.

    python analysis/settled_rescale/verify_replay_settled.py --off <dir> --on <dir> --out <json>
"""
from __future__ import annotations

import os
import argparse, glob, json, pickle
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))


def chunks(d):
    out = []
    for f in sorted(glob.glob(str(Path(d) / 'chunk_*.pkl'))):
        out += pickle.load(open(f, 'rb'))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--off'); ap.add_argument('--on'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {}
    if a.off:
        new = chunks(a.off); mods_new = json.load(open(Path(a.off) / 'run.json'))['models']
        refd = DATA / 'analysis_metric/replay'
        mods_ref = json.load(open(refd / 'run.json'))['models']
        ref = pickle.load(open(refd / 'chunk_000.pkl', 'rb'))[:len(new)]
        common = [m for m in mods_new if m in mods_ref]
        bad, dmax = [], 0.0
        for x, y in zip(new, ref):
            k = (x['group'], x['seed'], x['side'], x['step'])
            assert k == (y['group'], y['seed'], y['side'], y['step']), (k, y['step'])
            same = (x['keys'] == y['keys'] and np.array_equal(x['pool'], y['pool'])
                    and np.array_equal(x['owner'], y['owner']) and np.array_equal(x['samp'], y['samp'])
                    and np.array_equal(np.isnan(x['exact']), np.isnan(y['exact']))
                    and np.allclose(np.nan_to_num(x['exact']), np.nan_to_num(y['exact'])))
            if not same:
                bad.append(k); continue
            xi = [mods_new.index(m) for m in common]; yi = [mods_ref.index(m) for m in common]
            dmax = max(dmax, float(np.abs(x['raw'][xi] - y['raw'][yi]).max()))
        res['off'] = {'decisions': len(new), 'structure_mismatch': [list(map(str, b)) for b in bad],
                      'common_models': len(common), 'max_abs_raw_diff': dmax}
    if a.on:
        new = chunks(a.on); mods = json.load(open(Path(a.on) / 'run.json'))['models']
        rk = pickle.load(open(DATA / 'settled/ranking/decisions.pkl', 'rb'))
        rmods = json.load(open(DATA / 'settled/ranking/run.json'))['models']
        idx = {(r['group'], r['seed'], r['side'], r['step']): r for r in rk}
        mi = [mods.index(m) for m in rmods]
        n, dmax, keymis, moved_rows, rows = 0, 0.0, 0, 0, 0
        for x in new:
            k = (x['group'], x['seed'], x['side'], x['step'])
            rows += x['reads']; moved_rows += x['settled_reads']
            if k not in idx:
                continue
            r = idx[k]
            if r['keys'] != x['keys']:
                keymis += 1; continue
            raw = x['raw'][mi].astype(np.float64)
            ex = ~np.isnan(x['exact']); raw[:, ex] = x['exact'][ex]
            own = x['owner'].astype(int); smp = x['samp'].astype(int)
            V = np.stack([raw[:, (own == i) & (smp < 4)].mean(1) for i in range(len(x['keys']))], 1)
            dmax = max(dmax, float(np.abs(V - r['v_set']).max())); n += 1
        res['on'] = {'decisions': len(new), 'matched_in_ranking': n, 'key_mismatch': keymis,
                     'max_abs_diff_vs_ranking_v_set': dmax, 'share_samples_moved': moved_rows / max(1, rows)}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
