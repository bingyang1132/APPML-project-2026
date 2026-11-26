"""Entry point on a CPU node: run an UNCHANGED runner's main() and record the node's environment.

    source remote/node_env.sh
    python remote/node_run.py --runner r1|search|queue  <the runner's own arguments ...>

  r1     -> agent/run_games_r1.py   (plan format and per-game logic of round 1 / 2)
  search -> search/run_search.py
  queue  -> agent/run_queue.py

The node holds a mirror of this repository (<node>/repo, sync_node.sh), so common.py resolves bare checkpoint names
('r1_N_s0') relative to that mirror exactly as on the main server; nothing is patched. (In the lab layout used for
round 2 this module also re-rooted common.py's absolute path constants; the repository's common.py has none.)
Absolute paths inside plans are rewritten by remote_launch.sh before the plan is copied over. The engine is
$TS_ENV_DIR (node_env.sh).

The imports sit at module top level on purpose: the runners use 'spawn' pools, and a spawn child re-executes the
main module's top level (as __mp_main__), so every worker sees the same sys.path before it unpickles a job.

Also writes <out-dir>/node.json (host, CPU, python / numpy / torch versions, determinism env vars).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for _p in (EXP / 'search', EXP / 'agent', EXP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tsenv2  # noqa: E402,F401  (engine = $TS_ENV_DIR, AGENTS registrations)
import common  # noqa: E402

ROOT = EXP.parent   # the repository mirror on the node

RUNNERS = {'r1': ('agent/run_games_r1.py', 'run_games_r1'), 'search': ('search/run_search.py', 'run_search'),
           'queue': ('agent/run_queue.py', 'run_queue')}
DET_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'ATEN_CPU_CAPABILITY', 'MKL_CBWR',
            'MKL_ENABLE_INSTRUCTIONS', 'DNNL_MAX_CPU_ISA', 'ONEDNN_MAX_CPU_ISA', 'NPY_DISABLE_CPU_FEATURES',
            'TS_ENV_DIR', 'APPML_NODE_DIR', 'APPML_CKPT', 'APPML_DEVICE')


def _node_info(out_dir: str | None, runner: str):
    import json, platform, socket, time
    import numpy, torch
    cpu = ''
    try:
        cpu = next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    except Exception:  # noqa: BLE001
        pass
    info = {'host': socket.gethostname(), 'cpu': cpu, 'nproc': os.cpu_count(), 'python': sys.version.split()[0],
            'executable': sys.executable, 'numpy': numpy.__version__, 'torch': torch.__version__,
            'torch_cpu_capability': torch.backends.cpu.get_cpu_capability(), 'platform': platform.platform(),
            'runner': RUNNERS[runner][0], 'argv': sys.argv, 'env': {k: os.environ.get(k) for k in DET_VARS},
            'nice': os.nice(0), 'repo_root': str(ROOT), 'start': time.strftime('%F %T')}
    print(f"node: {info['host']} ({cpu}), python {info['python']}, numpy {info['numpy']}, torch {info['torch']} "
          f"[{info['torch_cpu_capability']}], repo {ROOT}", file=sys.stderr, flush=True)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / 'node.json').write_text(json.dumps(info, indent=1))


def main():
    if len(sys.argv) < 3 or sys.argv[1] != '--runner' or sys.argv[2] not in RUNNERS:
        raise SystemExit(f'usage: node_run.py --runner {{{",".join(RUNNERS)}}} <runner args>')
    runner = sys.argv[2]
    rel, modname = RUNNERS[runner]
    rest = sys.argv[3:]
    out_dir = rest[rest.index('--out-dir') + 1] if '--out-dir' in rest else None
    _node_info(out_dir, runner)
    import importlib
    mod = importlib.import_module(modname)
    sys.argv = [rel] + rest  # the runner records sys.argv in its .run.json, as on the main server
    os.chdir(EXP)
    import json, resource, time
    t0 = time.time()
    mod.main()
    # CPU of the whole run: this process + every reaped worker (the pools are closed when main() returns)
    rc, rs = resource.getrusage(resource.RUSAGE_CHILDREN), resource.getrusage(resource.RUSAGE_SELF)
    end = {'wall_seconds': round(time.time() - t0, 1), 'cpu_children': round(rc.ru_utime + rc.ru_stime, 1),
           'cpu_self': round(rs.ru_utime + rs.ru_stime, 1), 'end': time.strftime('%F %T')}
    print(f'node_run: {end}', file=sys.stderr, flush=True)
    if out_dir:
        (Path(out_dir) / f'node_end.{time.strftime("%Y%m%d_%H%M%S")}.json').write_text(json.dumps(end, indent=1))


if __name__ == '__main__':
    main()
