"""Round-2 training subsets (2026-11-25): game-seed lists and counts for S_nosui and N_early.

S_nosui: pool S without the games that ended in an immediate self-inflicted loss, judged from the game record's
`win_reason` (pos_*.games.jsonl): defcon, cuban_missile_crisis, held_scoring_card -- the engine assigns these to the
responsible player (phasing player / holder); the same set as agent/run_games_r1.py SELF. N_early: pool Nm positions of
turn <= 4 (meta column 2), label = final result (train_value2.py --max-turn 4). Counts are non-terminal positions
(what train_value2.py trains on), split by held-out (seed % 10 == 0).

    python datagen/r2_subsets.py --s-dir <positions/S> --n-dir <positions/Nm> --out-dir <positions_r2>
"""
import argparse, glob, json
from collections import Counter
from pathlib import Path

import numpy as np

SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--s-dir', required=True)
    ap.add_argument('--n-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    games = [json.loads(l) for f in sorted(glob.glob(f'{a.s_dir}/pos_*.games.jsonl')) for l in open(f)]
    keep = np.array(sorted(g['seed'] for g in games if not g['aborted'] and g['win_reason'] not in SELF), np.int64)
    np.save(out / 'S_nosui_seeds.npy', keep)
    rep = {'S_nosui': {'rule': f'drop win_reason in {SELF}', 'games_all': len(games), 'games_kept': int(len(keep)),
                       'dropped_by_reason': dict(Counter(g['win_reason'] for g in games if g['win_reason'] in SELF)),
                       'kept_by_reason': dict(Counter(g['win_reason'] for g in games if g['win_reason'] not in SELF))}}
    ks = set(keep.tolist())
    for name, d, filt in (('S_all', a.s_dir, None), ('S_nosui', a.s_dir, 'seeds'), ('Nm_all', a.n_dir, None),
                          ('N_early', a.n_dir, 'turn')):
        c = Counter()
        for f in sorted(glob.glob(f'{d}/pos_*.npz')):
            with np.load(f) as z:
                m = z['meta']
            sel = m[:, 7] == 0
            if filt == 'seeds':
                sel &= np.isin(m[:, 0], keep)
            if filt == 'turn':
                sel &= m[:, 2] <= 4
            h = m[:, 0] % 10 == 0
            c['train_positions'] += int((sel & ~h).sum()); c['heldout_positions'] += int((sel & h).sum())
            c['train_games'] += len(np.unique(m[sel & ~h, 0])); c['heldout_games'] += len(np.unique(m[sel & h, 0]))
        rep.setdefault(name, {}).update(c)
        print(name, dict(c), flush=True)
    json.dump(rep, open(out / 'subsets_r2.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
