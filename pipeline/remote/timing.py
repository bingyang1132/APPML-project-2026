"""Per-game CPU and wall seconds of collected runs (node_run.py's node.json / node_end.*.json + the result rows).

    python3 remote/timing.py <collected tag dir> [...]

cpu/game = CPU of the whole process tree (runner + spawn workers, getrusage) / games;  wall/game = mean of the rows'
'seconds' (one game's wall time inside its worker);  run wall = runner start to end;  games/h = games / run wall
(includes the tail of the last wave);  steady games/h = workers * 3600 / wall-per-game.
"""
import json, statistics, sys
from pathlib import Path

print(f"{'run':44s} {'host':6s} {'eng':4s} {'wk':>3s} {'games':>5s} {'cpu/game':>9s} {'wall/game':>9s} "
      f"{'run wall':>8s} {'games/h':>8s} {'steady/h':>8s}")
for d in map(Path, sys.argv[1:]):
    try:
        node = json.loads((d / 'node.json').read_text())
        ends = sorted(d.glob('node_end.*.json'))
        end = json.loads(ends[-1].read_text())
    except (OSError, IndexError, ValueError) as e:
        print(f'{d}: {e}'); continue
    rows = [json.loads(l) for f in d.glob('*.jsonl') if not f.name.endswith('.log.jsonl') and f.name != 'errors.jsonl'
            for l in open(f) if l.strip()]
    rows = [r for r in rows if 'error' not in r]
    argv = node['argv']
    wk = int(argv[argv.index('--workers') + 1]) if '--workers' in argv else 0
    eng = 'ref' if 'ts-env-ref' in (node['env'].get('TS_ENV_DIR') or '') else 'pin'   # lab runs: 'perf' / 'main'
    n = len(rows)
    cpu = (end['cpu_children'] + end['cpu_self']) / max(1, n)
    wall = statistics.fmean(r['seconds'] for r in rows) if rows else float('nan')
    print(f"{str(d)[-44:]:44s} {node['host']:6s} {eng:4s} {wk:3d} {n:5d} {cpu:9.1f} {wall:9.1f} "
          f"{end['wall_seconds']:8.0f} {n * 3600 / end['wall_seconds']:8.0f} {wk * 3600 / wall:8.0f}")
