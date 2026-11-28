"""Checks of replay_final.py against the settled-reading replay (settled_rescale/replay, same jobs, same order).

  --off <dir> : a --trap off run must reproduce the settled replay exactly: keys, pool, owner, sample index, exact
                outcomes, raw values of every model (max abs diff).
  --on <dir>  : a --trap soft run: per decision, the evaluated keys are a superset (same prefix) of the settled
                replay's; on the common prefix owner / sample / exact / raw rows agree; report how often the pool and
                the evaluated set differ, and how many decisions have a trapped option.

    python analysis/final_scale/verify_replay_final.py [--off <dir>] [--on <dir>] --out <json>
"""
from __future__ import annotations

import os
import argparse, glob, json, pickle
from pathlib import Path

import numpy as np

SET = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'settled_rescale' / 'replay'


def chunks(d, n=None):
    out = []
    for f in sorted(glob.glob(str(Path(d) / 'chunk_*.pkl'))):
        out += pickle.load(open(f, 'rb'))
        if n is not None and len(out) >= n:
            break
    return out if n is None else out[:n]


def key(x):
    return (x['group'], x['seed'], x['side'], x['step'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--off'); ap.add_argument('--on'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {}
    mods_ref = json.load(open(SET / 'run.json'))['models']
    for tag, d in (('off', a.off), ('on', a.on)):
        if not d:
            continue
        new = chunks(d); mods = json.load(open(Path(d) / 'run.json'))['models']
        assert mods == mods_ref
        ref = chunks(SET, len(new))
        exact_same, struct_bad, dmax = 0, [], 0.0
        pool_diff, eval_ext, trapped, prefix_bad = 0, 0, 0, 0
        for x, y in zip(new, ref):
            assert key(x) == key(y)
            same = (x['keys'] == y['keys'] and np.array_equal(x['pool'], y['pool'])
                    and np.array_equal(x['owner'], y['owner']) and np.array_equal(x['samp'], y['samp'])
                    and np.array_equal(np.isnan(x['exact']), np.isnan(y['exact']))
                    and np.allclose(np.nan_to_num(x['exact']), np.nan_to_num(y['exact'])))
            if same:
                exact_same += 1
                dmax = max(dmax, float(np.abs(x['raw'] - y['raw']).max()))
            else:
                struct_bad.append(list(map(str, key(x))))
            trapped += int(bool(np.any(x.get('hard', [])) or np.any(x.get('soft', []))))
            if x['keys'] != y['keys']:
                eval_ext += 1
                n0 = len(y['keys'])
                if x['keys'][:n0] != y['keys']:
                    prefix_bad += 1
                    continue
                # rows of the common options (recorded samples first, then extras): compare per (owner, samp)
                rx = {(int(o), int(s)): i for i, (o, s) in enumerate(zip(x['owner'], x['samp'])) if o < n0}
                ry = {(int(o), int(s)): i for i, (o, s) in enumerate(zip(y['owner'], y['samp']))}
                if set(rx) != set(ry):
                    prefix_bad += 1
                    continue
                ix = [rx[k] for k in ry]; iy = list(ry.values())
                dmax = max(dmax, float(np.abs(x['raw'][:, ix] - y['raw'][:, iy]).max()))
            elif not np.array_equal(x['pool'], y['pool']):
                pool_diff += 1
                dmax = max(dmax, float(np.abs(x['raw'] - y['raw']).max()))
        res[tag] = {'decisions': len(new), 'identical_structure': exact_same, 'structure_differs': len(struct_bad),
                    'pool_differs_same_eval_set': pool_diff, 'eval_set_extended': eval_ext,
                    'eval_set_not_a_prefix_or_rows_differ': prefix_bad, 'with_trapped_option': trapped,
                    'max_abs_raw_diff_common_rows': dmax, 'examples': struct_bad[:10]}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
