"""Check that the replayed decisions reproduce the recorded game: best value (value_notes, 3 decimals) and the
recorded action lies in the replayed argmax set, for the group's own model and the recorded samples 0-3."""
import json, sys
import numpy as np
import dec_lib as L
ds = L.load(sys.argv[1])
notes = {}
for g in sorted(set(d['group'] for d in ds)):
    for l in open(L.DATA / 'games_r2' / f'{g}.log.jsonl'):
        r = json.loads(l)
        for n in r['value_notes']:
            notes[(g, r['seed'], r['side'], n[0])] = n
okv = okc = 0
for d in ds:
    v = L.option_values(d, L.MI[d['model']])
    c = L.choice(d, v)
    n = notes[(d['group'], d['seed'], d['side'], d['step'])]
    okv += abs(v[d['pool']].max() - n[1]) < 6e-4
    okc += d['chosen'] in [d['keys'][i] for i in c]
res = {'n': len(ds), 'best_value_match': int(okv), 'chosen_in_argmax': okc,
       'mean_sec': float(np.mean([d['sec'] for d in ds]))}
print(res)
json.dump(res, open(sys.argv[2], 'w'))
