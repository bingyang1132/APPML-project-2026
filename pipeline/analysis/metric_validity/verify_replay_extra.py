"""Check that the re-scored replay reproduces the directions run: same decision, same evaluated options and pool, and
for every row present in both runs (matched by candidate index and sample index) the 35 old models give bit-identical
values; the exact-outcome substitutions also match.

    python analysis/metric_validity/verify_replay_extra.py <new replay dir> <out json>
"""
from __future__ import annotations

import os
import glob, json, pickle, sys
from pathlib import Path

import numpy as np

OLD = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'analysis_directions' / 'replay'


def main():
    new_dir, out = Path(sys.argv[1]), sys.argv[2]
    old_models = json.load(open(OLD / 'run.json'))['models']
    new_models = json.load(open(new_dir / 'run.json'))['models']
    oi = [new_models.index(m) for m in old_models]
    old = {}
    for f in sorted(glob.glob(str(OLD / 'chunk_*.pkl'))):
        for d in pickle.load(open(f, 'rb')):
            old[(d['group'], d['seed'], d['side'], d['step'])] = d
    n = same_meta = rows_cmp = rows_bad = exact_bad = 0
    maxdiff = 0.0
    for f in sorted(glob.glob(str(new_dir / 'chunk_*.pkl'))):
        for d in pickle.load(open(f, 'rb')):
            o = old[(d['group'], d['seed'], d['side'], d['step'])]
            n += 1
            ok = (d['keys'] == o['keys'] and np.array_equal(d['pool'], o['pool']) and d['chosen'] == o['chosen']
                  and np.array_equal(d['stoch'], o['stoch']) and np.array_equal(d['lethal'], o['lethal']))
            same_meta += ok
            ko = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(o['owner'], o['samp']))}
            kn = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(d['owner'], d['samp']))}
            common = sorted(set(ko) & set(kn))
            io = np.array([ko[k] for k in common]); inn = np.array([kn[k] for k in common])
            if len(set(ko) - set(kn)):
                rows_bad += len(set(ko) - set(kn))
            a = o['raw'][:, io]; b = d['raw'][oi][:, inn]
            rows_cmp += len(common)
            diff = np.abs(a - b).max() if len(common) else 0.0
            maxdiff = max(maxdiff, float(diff))
            ea, eb = o['exact'][io], d['exact'][inn]
            exact_bad += int(np.sum(~((ea == eb) | (np.isnan(ea) & np.isnan(eb)))))
    res = dict(decisions=n, same_options_pool_choice=same_meta, rows_compared=rows_cmp, old_rows_missing=rows_bad,
               max_abs_diff_old_models=maxdiff, exact_mismatch=exact_bad)
    print(res)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
