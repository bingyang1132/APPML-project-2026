"""Merge gen_decisions2.py shards; summary statistics of gen_positions2.py pools. Port of
ts-lab/experiments/2026-11-24_appml_data/merge_appml.py (decision merge) plus the pool statistics of the Q3 dry runs.

    PY=python   # numpy + torch; run from <repo>/pipeline
    $PY datagen/merge2.py decisions --name sibling_S --dirs <shard dir> ... --out-dir ../runs/data/decisions [--force-split test]
    $PY datagen/merge2.py pstats --dirs <positions shard dir> [--target-games 100000] [--workers 12] [--out stats.json]

decisions: <name>_X.npy (rows x 3081 float32, np.load(..., mmap_mode='r')), <name>_Xstate.npy (decisions x 3081
float32), <name>.npz (every dec_* / opt_* / row_* array, offsets re-based), <name>_games.jsonl.
Position shards are not merged: train/train_value2.py reads the pos_*.npz shards directly (X float32).
pstats: endings, end turn, positions per game, DEFCON / self-inflicted endings and who lost them, speed (games per
core-second = games / summed per-game CPU seconds) and size, and the extrapolation to --target-games.
"""
from __future__ import annotations

import argparse, glob, json, os
from collections import Counter
from pathlib import Path

import numpy as np

SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')  # the loser ended the game by its own play


def done_stems(dirs, prefix):
    out = []
    for d in dirs:
        out += [f[:-5] for f in sorted(glob.glob(os.path.join(d, f'{prefix}_*.done')))]
    return out


def merge_decisions(name, dirs, out_dir, force_split=None):
    stems = [s for s in done_stems(dirs, 'job') if os.path.exists(s + '.npz')]
    parts = [dict(np.load(s + '.npz')) for s in stems]
    nR = sum(len(p['X']) for p in parts); nD = sum(len(p['dec_seed']) for p in parts)
    os.makedirs(out_dir, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(out_dir, f'{name}_X.npy'), mode='w+', dtype=np.float32, shape=(nR, 3081))
    meta = {}; d0 = o0 = r0 = 0
    for p in parts:
        n_r = len(p['X']); X[r0:r0 + n_r] = p.pop('X')
        p['dec_opt_start'] = p['dec_opt_start'] + o0; p['opt_dec'] = p['opt_dec'] + d0
        p['opt_row_start'] = p['opt_row_start'] + r0; p['row_opt'] = p['row_opt'] + o0
        for k, v in p.items():
            meta.setdefault(k, []).append(v)
        d0 += len(p['dec_seed']); o0 += len(p['opt_key']); r0 += n_r
    X.flush(); del X
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    if force_split:
        meta['dec_split'] = np.full(len(meta['dec_seed']), force_split)
    np.save(os.path.join(out_dir, f'{name}_Xstate.npy'), meta.pop('X_state').astype(np.float32))
    np.savez(os.path.join(out_dir, f'{name}.npz'), **meta)
    with open(os.path.join(out_dir, f'{name}_games.jsonl'), 'w') as f:
        for s in done_stems(dirs, 'job'):
            f.writelines(open(s + '.games.jsonl'))
    print(f'{name}: {nD} decisions, {o0} options, {nR} rows from {len(stems)} jobs')


def pool_stats(dirs, target_games=100_000, workers=12):
    games, n_pos, n_term, nbytes, cpu, wall = [], 0, 0, 0, 0.0, 0.0
    turns = Counter()
    for s in done_stems(dirs, 'pos'):
        games += [json.loads(l) for l in open(s + '.games.jsonl')]
        info = json.loads(open(s + '.done').read())
        nbytes += info['bytes']; wall += info['seconds']
        with np.load(s + '.npz') as z:
            m = z['meta']; n_pos += len(m); n_term += int(m[:, 7].sum())
            turns.update(int(t) for t in m[m[:, 7] == 0, 2])
    ok = [g for g in games if not g['aborted']]
    n = len(games)
    ends = Counter(g['win_reason'] for g in ok)
    selfl = [g for g in ok if g['win_reason'] in SELF]
    cpu = sum(g['cpu'] for g in games)
    gps = n / cpu if cpu else float('nan')
    st = {
        'games': n, 'aborted': n - len(ok),
        'endings': {k: v for k, v in ends.most_common()},
        'endings_pct': {k: round(100 * v / len(ok), 1) for k, v in ends.most_common()},
        'defcon_end_pct': round(100 * ends.get('defcon', 0) / len(ok), 1),
        'self_inflicted_pct': round(100 * len(selfl) / len(ok), 1),
        # suicide = DEFCON 1 / Cuban Missile Crisis caused by the loser (held_scoring_card is often a forced loss:
        # playing the card would have given the opponent 20 VP)
        'suicide_pct': round(100 * sum(g['win_reason'] in ('defcon', 'cuban_missile_crisis') for g in ok) / len(ok), 1),
        'defcon_loser_seat': dict(Counter(g['loser_seat'] for g in ok if g['win_reason'] == 'defcon').most_common()),
        'self_loser_seat': dict(Counter(g['loser_seat'] for g in selfl).most_common()),
        'seat_count': dict(Counter(s for g in games for s in g['seats']).most_common()),
        'ussr_win_pct': round(100 * sum(g['winner'] == 'USSR' for g in ok) / len(ok), 1),
        'draw_pct': round(100 * sum(g['winner'] == 'draw' for g in ok) / len(ok), 1),
        'mean_end_turn': round(float(np.mean([g['final_turn'] for g in ok])), 2),
        'mean_steps': round(float(np.mean([g['steps'] for g in ok])), 1),
        'positions': n_pos, 'terminal_positions': n_term,
        'positions_per_game': round(n_pos / len(ok), 2),
        'nonterminal_positions_per_game_quantiles': dict(zip(('p10', 'p50', 'p90'), [float(x) for x in np.percentile(
            [g.get('positions', 2) - 2 for g in ok], [10, 50, 90])])),
        'end_turn_hist_pct': {t: round(100 * c / len(ok), 1) for t, c in sorted(Counter(g['final_turn'] for g in ok).items())},
        'position_turn_hist_pct': {t: round(100 * c / max(1, sum(turns.values())), 1) for t, c in sorted(turns.items())},
        'position_turn_bands_pct': {b: round(100 * sum(c for t, c in turns.items() if lo <= t <= hi) / max(1, sum(turns.values())), 1)
                                    for b, (lo, hi) in {'t1-3': (1, 3), 't4-7': (4, 7), 't8-10': (8, 10)}.items()},
        'games_per_core_second': round(gps, 3), 'cpu_seconds_per_game': round(cpu / n, 3),
        'bytes_per_position_npz': round(nbytes / max(1, n_pos), 1), 'bytes_per_game': round(nbytes / n, 1),
    }
    st['extrapolation'] = {
        'target_games': target_games,
        'core_hours': round(target_games / gps / 3600, 2),
        f'wall_hours_{workers}_workers': round(target_games / gps / 3600 / workers, 2),
        'disk_gb_npz': round(nbytes / n * target_games / 1e9, 2),
        'positions': int(n_pos / n * target_games),
        'ram_gb_float32_in_training': round(n_pos / n * target_games * 3081 * 4 / 1e9, 1),
    }
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['decisions', 'pstats'])
    ap.add_argument('--name')
    ap.add_argument('--dirs', nargs='+', required=True)
    ap.add_argument('--out-dir')
    ap.add_argument('--force-split', default=None)
    ap.add_argument('--target-games', type=int, default=100_000)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'decisions':
        merge_decisions(a.name, a.dirs, a.out_dir, a.force_split)
    else:
        st = pool_stats(a.dirs, a.target_games, a.workers)
        print(json.dumps(st, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(st, indent=1))


if __name__ == '__main__':
    main()
