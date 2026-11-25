"""Legacy B1/B2 vs the --rules safe mask on gen_decisions2 shards (every legal option has a lethal verdict).

    $PY datagen/rules_audit.py --dirs <decision shard dir> ... [--out audit.json]

Per decision (>= 2 options): legacy_misses = B1/B2 allow at least one option that the safe look-ahead finds lethal
(while a non-lethal one exists); legacy_over = B1/B2 remove an option the look-ahead finds safe; and the same at the
level of the value argmax (model 0): would the legacy-ruled agent's argmax be lethal / is the safe agent's argmax
removed by legacy. Lethal PLAY_CARD / HEADLINE / CARD_USE options are listed by card.
"""
from __future__ import annotations

import argparse, glob, json, os
from collections import Counter

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', nargs='+', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    files = sorted(sum([glob.glob(os.path.join(d, 'job_*[0-9].npz')) for d in a.dirs], []))
    st = Counter(); by_type = Counter(); lethal_cards = Counter(); miss_cards = Counter(); over_cards = Counter()
    for f in files:
        z = np.load(f)
        for i in range(len(z['dec_seed'])):
            o0, n = int(z['dec_opt_start'][i]), int(z['dec_n_opt'][i]); sl = slice(o0, o0 + n)
            leg, lth, sok = z['opt_legacy'][sl], z['opt_lethal'][sl], z['opt_scoring_ok'][sl]
            stl = z['opt_static_lethal'][sl] if 'opt_static_lethal' in z.files else np.zeros(n, bool)
            st['static_lethal_options'] += int(stl.sum()); st['static_only_options'] += int((stl & ~lth).sum())
            st['lookahead_only_options'] += int((lth & ~stl).sum()); st['both_options'] += int((lth & stl).sum())
            st['decisions_with_static'] += int(stl.any())
            v = z['opt_v_0'][sl]; keys = z['opt_key'][sl]; t = str(z['dec_type'][i])
            st['decisions'] += 1
            if lth.any():
                st['with_lethal'] += 1; by_type[t] += 1
                for k in keys[lth]:
                    if k.startswith('card:') or t == 'card_use':
                        lethal_cards[f'{t} {k}'] += 1
            if lth.all():
                st['all_lethal'] += 1
            if (leg & lth).any() and (~lth).any():
                st['legacy_allows_lethal'] += 1
                for k in keys[leg & lth]:
                    miss_cards[f'{t} {k}'] += 1
            if (~leg & ~lth & sok).any():
                st['legacy_removes_safe'] += 1
                for k in keys[~leg & ~lth & sok]:
                    over_cards[f'{t} {k}'] += 1
            if leg.any():
                lv = np.where(leg, v, -np.inf); la = int(np.argmax(lv))
                st['legacy_argmax_lethal'] += int(lth[la] and (~lth).any())
            safe = sok & ~lth
            if safe.any():
                sv = np.where(safe, v, -np.inf); sa = int(np.argmax(sv))
                st['safe_argmax_removed_by_legacy'] += int(not leg[sa])
            nv = int(np.argmax(v))
            st['plain_argmax_lethal'] += int(lth[nv] and (~lth).any())
            st['legacy_cut'] += int(z['dec_legacy_cut'][i]); st['scoring_cut'] += int(z['dec_scoring_cut'][i])
    out = {'counts': dict(st), 'lethal_by_type': dict(by_type.most_common()),
           'lethal_options_by_card': dict(lethal_cards.most_common(25)),
           'legacy_allowed_lethal_by_card': dict(miss_cards.most_common(25)),
           'legacy_removed_safe_by_card': dict(over_cards.most_common(25))}
    print(json.dumps(out, indent=1))
    if a.out:
        open(a.out, 'w').write(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
