"""Pool V1f cut (2026-11-26): V1f = the V1 generator setting with the full value player (--prune 10 --k 4, rules safe,
same Vm seat mixture, p 0.04, games-per-job 5, salt v1) on three machines, each a contiguous seed range
(positions_r2/V1f/<host>/, host.json gives the range). Rule fixed before looking at any result: order all games by
(index inside its range / range length, range order) -- every range is trimmed to the same fraction -- and take the
shortest prefix whose TRAINING positions (non-terminal, seed % 10 != 0) reach the V1 count (579,400). Held-out games
inside the prefix stay held out. Every range must be finished (contiguous) up to its cut.

Writes <out>/V2mixf_seeds.npy (Nm seeds 5,000,000-5,099,999 + the selected V1f seeds), V1f_cut.json (per-host counts,
endings, DEFCON loss per seat, mean end turn on the selected games) and V1f_shards.json (shard -> host).

    python datagen/r2_v1f_cut.py --v1f-dir $APPML_DATA/positions_r2/V1f --target 579400 --out-dir $APPML_DATA/positions_r2
"""
import argparse, glob, json
from collections import Counter
from pathlib import Path

import numpy as np

SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1f-dir', required=True)
    ap.add_argument('--target', type=int, default=579400)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--hosts', nargs='+', default=['eda03', 'eda01', 'eda02'])
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    ranges, metas, games, shard_host = [], [], {}, {}
    for h in a.hosts:
        d = Path(a.v1f_dir) / h
        hj = json.load(open(d / 'host.json')); lo, hi = hj['seed_range']
        ms = []
        for f in sorted(glob.glob(f'{d}/pos_*.done')):
            npz = f[:-5] + '.npz'
            with np.load(npz) as z:
                ms.append(z['meta'])
            shard_host[str(Path(npz).relative_to(Path(a.v1f_dir)))] = h
            for l in open(f[:-5] + '.games.jsonl'):
                g = json.loads(l); g.pop('history', None); g['host'] = h; games[g['seed']] = g
        m = np.concatenate(ms) if ms else np.zeros((0, 8), np.int32)
        done = np.zeros(hi - lo + 1, bool)
        u = np.unique(m[:, 0]); done[u - lo] = True
        contiguous = int(np.argmin(done)) if not done.all() else len(done)
        ranges.append(dict(host=h, lo=lo, n=hi - lo + 1, done=int(done.sum()), contiguous=contiguous))
        metas.append(m)
    m = np.concatenate(metas)
    nt = m[m[:, 7] == 0]; tr = nt[nt[:, 0] % 10 != 0]
    cnt = Counter(tr[:, 0].tolist())
    order = sorted(((s - r['lo']) / r['n'], ri, s) for ri, r in enumerate(ranges) for s in range(r['lo'], r['lo'] + r['n']))
    cum, sel = 0, []
    for frac, ri, s in order:
        if cum >= a.target:
            break
        if s - ranges[ri]['lo'] >= ranges[ri]['contiguous']:
            rep = {'status': 'NOT ENOUGH', 'stopped_at': [ranges[ri]['host'], s], 'train_positions_so_far': cum, 'ranges': ranges}
            print(json.dumps(rep, indent=1))
            return
        sel.append(s); cum += cnt.get(s, 0)
    sel = np.array(sorted(sel), np.int64)
    rep = {'status': 'OK', 'target_train_positions': a.target, 'selected_games': len(sel), 'selected_train_positions': cum,
           'selected_heldout_positions': int(np.isin(nt[:, 0], sel[sel % 10 == 0]).sum()),
           'ranges': ranges, 'per_host_selected': {}}
    for r in ranges:
        k = int(((sel >= r['lo']) & (sel < r['lo'] + r['n'])).sum())
        rep['per_host_selected'][r['host']] = {'games': k, 'seeds': [r['lo'], r['lo'] + k - 1]}
    G = [games[s] for s in sel.tolist()]
    n = len(G)
    ends = Counter(g['win_reason'] for g in G)
    seat_n = Counter(x for g in G for x in g['seats'])
    defl = Counter(g['loser_seat'] for g in G if g['win_reason'] == 'defcon')
    selfl = Counter(g['loser_seat'] for g in G if g['win_reason'] in SELF)
    rep.update({'games': n, 'aborted': sum(bool(g.get('aborted')) for g in G),
                'endings_pct': {k: round(100 * v / n, 2) for k, v in ends.most_common()},
                'seat_count': dict(seat_n), 'defcon_loser_seat': dict(defl), 'self_loser_seat': dict(selfl),
                'defcon_loss_pct_per_seat_game': {k: round(100 * defl.get(k, 0) / v, 2) for k, v in seat_n.items()},
                'self_loss_pct_per_seat_game': {k: round(100 * selfl.get(k, 0) / v, 2) for k, v in seat_n.items()},
                'mean_end_turn': round(float(np.mean([g['final_turn'] for g in G])), 3),
                'ussr_win_pct': round(100 * sum(g['winner'] == 'USSR' for g in G) / n, 2),
                'cpu_seconds_per_game_by_host': {h: round(float(np.mean([g['cpu'] for g in G if g['host'] == h])), 1)
                                                 for h in a.hosts if any(g['host'] == h for g in G)}})
    print(json.dumps({k: v for k, v in rep.items() if k not in ('seat_count',)}, indent=1))
    if a.check_only:
        return
    out = Path(a.out_dir)
    keep = np.concatenate([np.arange(5_000_000, 5_100_000), sel]).astype(np.int64)
    np.save(out / 'V2mixf_seeds.npy', keep)
    json.dump(rep, open(out / 'V1f_cut.json', 'w'), indent=1)
    json.dump(shard_host, open(out / 'V1f_shards.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
