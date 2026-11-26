"""Fast-engine audit (round 2, 2026-11-26): replay a sample of the games played on the fast engine (rows with
'engine_commit' == --fast-commit, written by agent/run_queue.py) on the reference engine ($TS_ENV_DIR, must be the
rules-fix release dd93090), same seeds, and compare step by step.

Run this with TS_ENV_DIR pointing at a ts-env checkout of dd93090 (the reference engine; e.g.
`git -C third_party/ts-env worktree add ../../runs/ts-env-dd93090 dd93090`); the script refuses any other commit. Sample per group: every finished
fast-engine row whose hash u(group, seed, side) < --frac (5%), and at least --min (5) rows per group (the rows with
the smallest u). Deterministic, so the sample is fixed in advance and grows as games finish.

Compared per game: the full history (every action key), the result fields of the row (all fields except wall times
and the engine tag), and the logged value readings: for run_games_r1 groups the log's value_notes (step, best V, second
V, n options) and dec (per-decision legal / allowed / evaluated / lethal counts); for run_search groups the log's dec
without its wall-time column (mode, options evaluated, samples, clones, leaves, best option value and a digest of every
evaluated option's value) and the row's clone / leaf totals.

Output: <out>/audit.jsonl (one line per audited game), MISMATCH lines on stdout (and <out>/MISMATCH_<group> files).
--loop: rescan every --every seconds until <out>/STOP exists and nothing is pending.

    TS_ENV_DIR=<ts-env checkout at dd93090> python agent/audit_engine.py --dirs <games_r2> <games_r2/cross> \
        --out <games_r2/audit> --workers 24 --loop
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, glob, hashlib, json, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED  # noqa: E402
from pathlib import Path  # noqa: E402

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H)); sys.path.insert(0, str(H / 'agent')); sys.path.insert(0, str(H / 'search'))

SKIP = {'seconds', 'p_seconds', 'o_seconds', 'p_search_s', 'engine_commit'}


def u(group, seed, side):
    return int(hashlib.sha256(f'{group}|{seed}|{side}'.encode()).hexdigest()[:12], 16) / 16 ** 12


def _init():
    import torch
    torch.set_num_threads(1)


def replay(job):
    kind, group, seed, side = job
    if kind == 'r1':
        import run_games_r1 as m
        cfg = dict(plan=[group], prune=10, k=4, salt='a', completer='safe_greedy_static', scorer='safe_greedy_static',
                   mask_opponent='safe_greedy_static', max_steps=3000, max_seconds=10 ** 9)
    else:
        import run_search as m
        cfg = dict(plan=[group], max_steps=3000, max_seconds=10 ** 9)
    m._CFG = cfg
    t0 = time.process_time()
    r, l = m.one_game((0, seed, side))
    return job, r, l, time.process_time() - t0


def compare(kind, row, log, r, l):
    diffs = []
    if 'error' in r:
        return [f"reference error {r['error']}"]
    h0, h1 = log['history'], l['history']
    if h0 != h1:
        i = next((i for i, (a, b) in enumerate(zip(h0, h1)) if a != b), min(len(h0), len(h1)))
        diffs.append(f'history differs at step {i} (fast {len(h0)} steps, reference {len(h1)})')
    for k in sorted(set(row) | set(r)):
        if k in SKIP:
            continue
        if row.get(k) != r.get(k):
            diffs.append(f'row.{k}: fast {row.get(k)!r} reference {r.get(k)!r}')
    if kind == 'r1':
        for k in ('value_notes', 'dec'):
            if log.get(k) != l.get(k):
                diffs.append(f'log.{k} differs')
    else:
        # run_search dec = [step, dtype, turn, defcon, mode, n_eval, samples, clones, leaves, seconds(wall),
        #                   (since 2026-11-25 23:14) max option value, digest of every option value]: drop wall time only
        a = [d[:9] + d[10:] for d in log.get('dec', [])]; b = [d[:9] + d[10:] for d in l.get('dec', [])]
        if a != b:
            diffs.append('log.dec (search stats) differs')
    return diffs


def scan(dirs, fast, frac, nmin, done):
    """-> list of (kind, group_dict, seed, side, row, log_line_index) to audit (not yet in done)."""
    todo = []
    for d in dirs:
        for f in sorted(glob.glob(f'{d}/*.jsonl')):
            p = Path(f); name = p.stem
            if f.endswith('.log.jsonl') or name in ('errors', 'audit'):
                continue
            rj = p.with_name(name + '.jsonl.run.json')
            if not rj.exists():
                continue
            run = json.load(open(rj))
            if run.get('runner') != 'agent/run_queue.py':
                continue
            kind = run['per_game_logic'].split(':')[0]
            rows = [json.loads(x) for x in open(f) if x.strip()]
            rows = [x for x in rows if x.get('engine_commit') == fast and 'error' not in x]
            if not rows:
                continue
            rows.sort(key=lambda x: u(name, x['seed'], x['side']))
            pick = [x for x in rows if u(name, x['seed'], x['side']) < frac]
            if len(pick) < nmin:
                pick = rows[:nmin]
            for x in pick:
                if (name, x['seed'], x['side']) not in done:
                    todo.append((kind, run['group'], x['seed'], x['side'], x, f))
    return todo


def find_log(f, seed, side):
    lf = f.replace('.jsonl', '.log.jsonl')
    for line in open(lf):
        if f'"seed": {seed}' in line and f'"side": "{side}"' in line:
            l = json.loads(line)
            if l['seed'] == seed and l['side'] == side and 'history' in l:
                return l
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fast-commit', default='544e59a')
    ap.add_argument('--ref-commit', default='dd93090')
    ap.add_argument('--frac', type=float, default=0.05)
    ap.add_argument('--min', type=int, default=5)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--loop', action='store_true')
    ap.add_argument('--every', type=int, default=300)
    a = ap.parse_args()
    import tsenv2
    prov = tsenv2.require()
    if not prov['engine_commit'].startswith(a.ref_commit):
        raise SystemExit(f"reference engine is {prov['engine_commit'][:7]}, expected {a.ref_commit}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'audit.run.json').write_text(json.dumps({'argv': sys.argv, 'provenance': prov, 'start': time.strftime('%F %T'),
                                                    'audit_sha256': tsenv2.sha256(Path(__file__))}, indent=1, default=str))
    af = out / 'audit.jsonl'
    done = set()
    if af.exists():
        for line in open(af):
            x = json.loads(line); done.add((x['group'], x['seed'], x['side']))
    res = open(af, 'a')
    pending, meta = {}, {}
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn'), initializer=_init, max_tasks_per_child=10) as ex:
        last = -1e18
        while True:
            if time.time() - last >= a.every:
                queued = set(pending.values())
                for kind, g, seed, side, row, f in scan(a.dirs, a.fast_commit, a.frac, a.min, done):
                    key = (g['name'], seed, side)
                    if key in queued:
                        continue
                    fu = ex.submit(replay, (kind, g, seed, side))
                    pending[fu] = key; meta[fu] = (kind, row, f); queued.add(key)
                last = time.time()
                print(f'{time.strftime("%F %T")} audited {len(done)}, pending {len(pending)}', flush=True)
            if not pending:
                if not a.loop or (out / 'STOP').exists():
                    break
                time.sleep(min(a.every, 60)); continue
            fin, _ = wait(list(pending), timeout=60, return_when=FIRST_COMPLETED)
            for fu in fin:
                key = pending.pop(fu); kind, row, f = meta.pop(fu)
                (job, r, l, cpu) = fu.result()
                log = find_log(f, key[1], key[2])
                diffs = ['fast-engine log line not found'] if log is None else compare(kind, row, log, r, l)
                rec = {'group': key[0], 'seed': key[1], 'side': key[2], 'kind': kind, 'identical': not diffs,
                       'diffs': diffs[:20], 'steps': len(l.get('history') or []), 'ref_cpu_s': round(cpu, 1),
                       'n_value_notes': len(l.get('value_notes', [])), 'n_dec': len(l.get('dec', [])),
                       'time': time.strftime('%F %T')}
                res.write(json.dumps(rec) + '\n'); res.flush(); done.add(key)
                if diffs:
                    print(f'MISMATCH {key}: {diffs[:3]}', flush=True)
                    (out / f'MISMATCH_{key[0]}').write_text(json.dumps(rec, indent=1) + '\n')
    print(f'{time.strftime("%F %T")} DONE audited {len(done)}', flush=True)


if __name__ == '__main__':
    main()
