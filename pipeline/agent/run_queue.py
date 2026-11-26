"""Priority queue over several game plans in ONE process pool whose size can change while it runs (round 2,
2026-11-26; run from <repo>/pipeline).

Each --section is `<runner>:<plan.json>:<out_dir>` with runner `r1` (agent/run_games_r1.py plan format and per-game
logic, fair settings p10 k4 salt a) or `search` (search/run_search.py seat-spec plan format and per-game logic). The
per-game function of that runner is called unchanged (`one_game`), with the runner's own cfg, so a game here is the
same game the original runner would play (same seeds, salts, settings, row and log fields). Output files are the
original runners' files: <out_dir>/<group>.jsonl, .log.jsonl, .jsonl.run.json, errors.jsonl.

Queue order: sections in the order given (earlier = higher priority); inside a section, seed-major across groups
(= --interleave of the original runners). --resume skips (seed, side) already finished in a group file and drops its
error rows (retried), as the original runners do.

Every row written here gets 'engine_commit' (short commit of the engine that played it; rows of the original
runners have no such field). The per-game logic is not touched.

Pool size: at most --max-workers processes; the number of games in flight is re-read every 20 s from
--workers-file (one integer) if it exists, else --workers. Raising it takes effect within 20 s; lowering it lets the
running games finish (nothing is killed).

    python agent/run_queue.py --section search:<cross.json>:<dir>/cross --section r1:<h_P3.json>:<dir> \
        --max-workers 110 --workers 32 --workers-file <ctrl> --resume
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import argparse, json, sys, time  # noqa: E402
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED  # noqa: E402
from pathlib import Path  # noqa: E402

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H)); sys.path.insert(0, str(H / 'agent')); sys.path.insert(0, str(H / 'search'))

_SECS: list = []
_MODS: dict = {}


def _module(kind):
    if kind not in _MODS:
        if kind == 'r1':
            import run_games_r1 as m
        elif kind == 'search':
            import run_search as m
        else:
            raise ValueError(kind)
        _MODS[kind] = m
    return _MODS[kind]


def _r1_cfg(plan):  # = run_games_r1.main defaults (the round-1 / round-2 fair settings)
    return dict(plan=plan, prune=10, k=4, salt='a', completer='safe_greedy_static', scorer='safe_greedy_static',
                mask_opponent='safe_greedy_static', max_steps=3000, max_seconds=3600)


def _search_cfg(plan):  # = run_search.main defaults
    return dict(plan=plan, max_steps=3000, max_seconds=4 * 3600)


def _init(secs):
    global _SECS
    _SECS = secs
    import torch
    torch.set_num_threads(1)


def run_job(job):
    si, gi, seed, side = job
    kind, cfg = _SECS[si]
    m = _module(kind)
    m._CFG = cfg
    r, l = m.one_game((gi, seed, side))
    return si, r, l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--section', action='append', required=True, help='<r1|search>:<plan.json>:<out_dir>, priority order')
    ap.add_argument('--max-workers', type=int, default=110)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--workers-file', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--max-tasks-per-child', type=int, default=20)
    args = ap.parse_args()
    import tsenv2
    prov = tsenv2.require()
    secs, outs, jobs, files, logs, errs = [], [], [], {}, {}, []
    for si, spec in enumerate(args.section):
        kind, plan_path, out_dir = spec.split(':', 2)
        m = _module(kind)
        plan = json.load(open(plan_path))
        cfg = _r1_cfg(plan) if kind == 'r1' else _search_cfg(plan)
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        for g in plan:  # fail fast (models / agents exist)
            if kind == 'r1':
                m.va.load_value(g['value'])
                if g['opponent'].startswith('value:'):
                    m.va.load_value(g['opponent'][6:])
                elif g['opponent'] not in m.AGENTS:
                    raise SystemExit(f"unknown opponent {g['opponent']}")
            else:
                for k in ('player', 'opponent'):
                    s = g[k]
                    if s['kind'] in ('search', 'value'):
                        m._leaf(s.get('leaf') or s.get('value'))
                    elif s['name'] not in m.AGENTS:
                        raise SystemExit(f"unknown agent {s['name']}")
        sj = []
        for gi, g in enumerate(plan):
            f = out / f"{g['name']}.jsonl"
            key = (si, g['name'])
            if key in files:
                raise SystemExit(f'duplicate group {g["name"]}')
            done = set()
            if args.resume and f.exists():
                keep = [l for l in open(f) if l.strip() and 'error' not in json.loads(l)]
                f.write_text(''.join(keep))
                done = {(r['seed'], r['side']) for r in map(json.loads, keep)}
            run = {'argv': sys.argv, 'group': g, 'cfg': {k: v for k, v in cfg.items() if k != 'plan'}, 'provenance': prov,
                   'runner': 'agent/run_queue.py', 'per_game_logic': f'{kind}: {Path(m.__file__).name}.one_game',
                   'run_queue_sha256': tsenv2.sha256(Path(__file__)), 'start': time.strftime('%F %T')}
            if kind == 'search':
                run['search_agent_sha256'] = tsenv2.sha256(Path(m.sa.__file__))
            (out / f"{g['name']}.jsonl.run.json").write_text(json.dumps(run, indent=1, default=str))
            files[key] = open(f, 'a' if args.resume else 'w')
            logs[key] = open(out / f"{g['name']}.log.jsonl", 'a' if args.resume else 'w')
            sj += [(si, gi, g['seed'] + i, s) for i in range(g['games']) for s in ('USSR', 'USA')
                   if (g['seed'] + i, s) not in done]
        sj.sort(key=lambda j: (j[2] - plan[j[1]]['seed'], j[1], j[3]))
        jobs += sj
        secs.append((kind, cfg)); outs.append(out)
        errs.append(open(out / 'errors.jsonl', 'a'))
        print(f'section {si} {kind} {plan_path}: {len(plan)} groups, {len(sj)} games to play', flush=True)
    names = {(si, gi): g['name'] for si, (_, c) in enumerate(secs) for gi, g in enumerate(c['plan'])}
    left = {}
    for si, gi, _, _ in jobs:
        left[(si, gi)] = left.get((si, gi), 0) + 1

    def target():
        if args.workers_file and Path(args.workers_file).exists():
            try:
                return max(0, min(args.max_workers, int(Path(args.workers_file).read_text().split()[0])))
            except (ValueError, IndexError):
                pass
        return min(args.workers, args.max_workers)

    t0 = time.perf_counter(); nxt = 0; inflight = set(); n_done = 0; cur = -1
    print(f'{len(jobs)} games in {len(secs)} sections; max {args.max_workers} workers', flush=True)
    with ProcessPoolExecutor(args.max_workers, mp_context=mp.get_context('spawn'), initializer=_init,
                             initargs=(secs,), max_tasks_per_child=args.max_tasks_per_child) as ex:
        while nxt < len(jobs) or inflight:
            tg = target()
            if tg != cur:
                print(f'  {time.strftime("%F %T")} target {tg} games in flight', flush=True); cur = tg
            while nxt < len(jobs) and len(inflight) < tg:
                inflight.add(ex.submit(run_job, jobs[nxt])); nxt += 1
            if not inflight:
                time.sleep(20); continue
            fin, inflight = wait(inflight, timeout=20, return_when=FIRST_COMPLETED)
            for fu in fin:
                si, r, l = fu.result()
                r['engine_commit'] = prov['engine_commit'][:7]   # which engine played this row (fast-engine switch)
                gi = next(i for i, g in enumerate(secs[si][1]['plan']) if g['name'] == r['group'])
                key = (si, r['group'])
                files[key].write(json.dumps(r) + '\n'); files[key].flush()
                if 'error' in r:
                    errs[si].write(json.dumps(l) + '\n'); errs[si].flush()
                    print(f"  ERROR {r['group']} seed {r['seed']} {r['side']}: {r['error']}", flush=True)
                else:
                    logs[key].write(json.dumps(l) + '\n'); logs[key].flush()
                left[(si, gi)] -= 1; n_done += 1
                if left[(si, gi)] == 0:
                    print(f'  GROUP DONE {names[(si, gi)]} at {(time.perf_counter()-t0)/60:.1f} min', flush=True)
                if n_done % 20 == 0:
                    print(f'  {time.strftime("%F %T")} {n_done}/{len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min, '
                          f'{len(inflight)} in flight', flush=True)
    print(f'DONE {n_done} games, {(time.perf_counter()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
