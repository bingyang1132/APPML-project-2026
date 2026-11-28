"""Checks before the final-player rescale games (the final-scale pre-registration section 0).

1. switch off = the stored settled-reading rescale games, through the new runner path (agent/run_games_defcon.one_game
   with cap_value.patch(), i.e. what agent/run_games_defcon_cap.py runs), both sides trap='off', settled=True: stored
   cells of settled_rescale/games (scale value vs value incl. turn-2 DEFCON self-losses, scale vs SafeGreedy, small net
   3 epochs vs pool Nm full, residual 1024x4 vs pool Nm full and vs SafeGreedy, MLP 32x2 vs Nm + equal SafeGreedy,
   MLP 64x2 vs pool Nm full). History, value notes, per-decision log and every common result field except wall / CPU
   seconds, group, engine commit and the new trap counters must be identical.
2. smoke, both sides trap='soft' (the final player) on the same cells: no error; trap counters; CPU seconds. The games
   are written to <out>/smoke/<name>.jsonl (+ .log.jsonl) so analysis/defcon_fix/print_game.py can print them.

    TS_ENV_DIR=<repo>/third_party/ts-env python analysis/final_scale/check_final.py --out <data>/final_scale/check
"""
from __future__ import annotations

import os
os.environ.setdefault('APPML_DEVICE', 'cpu')
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse, hashlib, json, sys  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

H = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(H)); sys.path.insert(0, str(H / 'agent'))
import tsenv2  # noqa: E402

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
SR = DATA / 'settled_rescale'
SKIP = {'seconds', 'cpu_seconds', 'group', 'engine_commit', 'trap_decisions', 'trap_changed'}
# stored settled-rescale groups to take one cell from (deterministic pick by hash), + turn-2 DEFCON self-losses
GROUPS = ['r_Sm1__Nmt4', 'r_Np0__Vx1', 'r_Vf2__SG', 'r_Cb0__N1', 'r_Rr1__N3', 'r_Rr2__SG', 'r_M320__Np2',
          'r_M640__N2', 'r_Nmt3__Vf0']
N_LOSS = 3


def _h(*p):
    return int.from_bytes(hashlib.blake2b(repr(p).encode(), digest_size=8).digest(), 'big')


def run_game(job):
    g, seed, side, mode = job
    import run_games_defcon as rd
    import cap_value
    cap_value.patch()
    g = dict(g, trap=mode)
    if g['opponent'].startswith('value:'):
        g['opponent_trap'] = mode
    rd._init(rd.make_cfg([g]))
    row, log = rd.one_game((0, seed, side))
    return g, seed, side, mode, row, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    prov = tsenv2.require()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / 'smoke').mkdir(exist_ok=True)
    plan = {g['name']: g for g in json.load(open(SR / 'plans/rescale.json'))}
    picks = []
    for name in GROUPS:
        rows = [r for r in map(json.loads, open(SR / f'games/{name}.jsonl')) if 'error' not in r]
        rows.sort(key=lambda r: _h(name, r['seed'], r['side']))
        picks.append((name, rows[0]['seed'], rows[0]['side']))
    # turn-2 DEFCON self-losses of the scale value-vs-value games (stored settled reading)
    losses = []
    for name, g in plan.items():
        if '__SG' in name or name.startswith(('r_Cb', 'r_Rr', 'r_M')):
            continue
        for r in map(json.loads, open(SR / f'games/{name}.jsonl')):
            if r.get('self_end') and r['win_reason'] == 'defcon' and r['final_turn'] == 2:
                losses.append((name, r['seed'], r['side']))
    losses.sort(key=lambda x: _h('L', *x))
    picks += losses[:N_LOSS]
    stored = {}
    for name, seed, side in picks:
        row = next(r for r in map(json.loads, open(SR / f'games/{name}.jsonl')) if r['seed'] == seed and r['side'] == side)
        log = next(r for r in map(json.loads, open(SR / f'games/{name}.log.jsonl')) if r['seed'] == seed and r['side'] == side)
        stored[(name, seed, side)] = (row, log)
    jobs = [(plan[n], s, sd, m) for n, s, sd in picks for m in ('off', 'soft')]
    with mp.get_context('spawn').Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        res = list(pool.imap_unordered(run_game, jobs))
    report = []
    for g, seed, side, mode, row, log in sorted(res, key=lambda x: (x[0]['name'], x[1], x[2], x[3])):
        srow, slog = stored[(g['name'], seed, side)]
        ent = {'group': g['name'], 'seed': seed, 'side': side, 'mode': mode, 'error': row.get('error'),
               'steps': row.get('steps'), 'cpu': row.get('cpu_seconds'), 'trap_decisions': row.get('trap_decisions'),
               'trap_changed': row.get('trap_changed'), 'score': row.get('score'), 'stored_score': srow.get('score'),
               'win_reason': row.get('win_reason'), 'stored_win_reason': srow.get('win_reason'),
               'final_turn': row.get('final_turn'), 'stored_final_turn': srow.get('final_turn'),
               'n_value_notes': len(log.get('value_notes') or [])}
        diffs = [k for k in ('history', 'value_notes', 'dec') if log.get(k) != slog.get(k)]
        diffs += ['row.' + k for k in srow if k not in SKIP and row.get(k) != srow[k]]
        ent['identical_to_stored'] = not diffs
        ent['diffs'] = diffs
        if mode == 'off':
            ent['ok'] = not diffs and row.get('error') is None
        else:
            ent['ok'] = row.get('error') is None and not row.get('aborted')
            # first differing step vs the stored settled game
            h1, h0 = log.get('history') or [], slog.get('history') or []
            ent['first_diff_step'] = next((k for k in range(min(len(h1), len(h0))) if h1[k] != h0[k]), None)
            nm = f"{g['name']}__{seed}_{side}"
            row = dict(row, engine_commit=prov['engine_commit'][:7])
            (out / 'smoke' / f'{nm}.jsonl').write_text(json.dumps(row) + '\n')
            (out / 'smoke' / f'{nm}.log.jsonl').write_text(json.dumps(log) + '\n')
            (out / 'smoke' / f'{nm}.stored.jsonl').write_text(json.dumps(srow) + '\n')
            (out / 'smoke' / f'{nm}.stored.log.jsonl').write_text(json.dumps(slog) + '\n')
        report.append(ent)
        print(json.dumps(ent), flush=True)
    summ = {m: f"{sum(e['ok'] for e in report if e['mode'] == m)}/{sum(1 for e in report if e['mode'] == m)}"
            for m in ('off', 'soft')}
    print('summary (off: identical to stored; soft: no error)', summ)
    json.dump({'summary': summ, 'games': report, 'provenance': prov,
               'script_sha256': tsenv2.sha256(Path(__file__))}, open(out / 'check_final.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
