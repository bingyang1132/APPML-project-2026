"""agent/run_games_defcon.py with residual capacity checkpoints loadable (2026-11-27, final-player rescale,
the final-scale pre-registration).

Runs run_games_defcon.main() unchanged (same per-game function one_game, same seeds / salts / fields, seed-major
queue, --resume) after replacing value_agent2.load_value by agent/cap_value.load_value in the parent and in every
spawned worker -- exactly what agent/run_games_settled_cap.py does for run_games_settled.py. For every checkpoint that
is not 'resmlp', cap_value.load_value calls the original value_agent2.load_value, so those games are exactly the games
run_games_defcon.py would play. Writes <out_dir>/run_games_defcon_cap.json (argv, sha256 of this file, cap_value.py,
run_games_defcon.py) next to the per-group run.json files.

    python agent/run_games_defcon_cap.py --plan plan.json --out-dir <dir> --workers 110 [--resume]
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('APPML_DEVICE', 'cpu')

import json, sys, time  # noqa: E402
from pathlib import Path  # noqa: E402

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H)); sys.path.insert(0, str(H / 'agent'))


def _init_cap(cfg):
    import run_games_defcon as rd
    import cap_value
    cap_value.patch()
    getattr(rd, '_ORIG_INIT', rd._init)(cfg)   # fresh module in a spawned worker: the original _init


def main():
    import run_games_defcon as rd
    import cap_value
    import tsenv2
    cap_value.patch()
    rd._ORIG_INIT = rd._init
    rd._init = _init_cap            # rd.main() passes initializer=_init (looked up at call time)
    out = Path(sys.argv[sys.argv.index('--out-dir') + 1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'run_games_defcon_cap.json').write_text(json.dumps(
        {'argv': sys.argv, 'start': time.strftime('%F %T'),
         'run_games_defcon_cap_sha256': tsenv2.sha256(Path(__file__)),
         'cap_value_sha256': tsenv2.sha256(Path(cap_value.__file__)),
         'run_games_defcon_sha256': tsenv2.sha256(Path(rd.__file__))}, indent=1))
    rd.main()


if __name__ == '__main__':
    main()
