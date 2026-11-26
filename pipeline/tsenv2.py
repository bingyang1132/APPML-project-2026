"""Engine selection and agent registration for the APPML v2 code (rules-fixed ts-env).

Import this module before anything that imports `twilight`:

    import sys; sys.path.insert(0, '<repo>/pipeline')
    import tsenv2                      # puts $TS_ENV_DIR first on sys.path, registers the extra agents

Engine: `$TS_ENV_DIR` (default `<repo>/third_party/ts-env`). It must be ts-env main with the rules fix merged
(`dd93090` or a descendant; the repository pins `544e59a`, the fast engine, whose games are identical step for step):
`require()` refuses an older engine (set APPML_ALLOW_ANY_ENGINE=1 to override, e.g. for a checkout without .git). The checkout root goes first on sys.path, so its `twilight` wins over any installed copy;
`require()` prints `twilight.__file__` and the commit and refuses to run if `twilight` was imported from anywhere
else.

Agents: everything is looked up by name in ts-env's `twilight.baselines.AGENTS` (the same dict object the engine
exports), after this module adds, in memory only (no ts-env file is touched):
  * `safe_greedy`, `safe_greedy_static`, `*_nopunish` -- SafeGreedy v2 from `$APPML_SG_DIR/register.py`
    (default `pipeline/safe_greedy`). Every v2 component uses `safe_greedy_static`;
  * the eps-mixtures of `agent/players.py` (`eps10`, `eps30`, `sg_eps10`, `sg_eps30`, `sg_eps10_m`, ...).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_ENGINE = str(REPO / 'third_party' / 'ts-env')
REQUIRED_ENGINE = 'dd93090f1ff29630d98bbd9c3ace11ebbf7066d5'  # rules fix merged (2026-11-25); 544e59a (pinned) descends from it
os.environ.setdefault('TS_ENV_DIR', DEFAULT_ENGINE)  # inherited by spawn workers
ENGINE = Path(os.environ['TS_ENV_DIR']).expanduser().resolve()
if not (ENGINE / 'twilight' / '__init__.py').exists():
    raise ImportError(f'TS_ENV_DIR={ENGINE} is not a ts-env checkout')
if 'twilight' in sys.modules and Path(sys.modules['twilight'].__file__).resolve().parents[1] != ENGINE:
    raise ImportError(f'twilight already imported from {sys.modules["twilight"].__file__}; import tsenv2 first')
for _p in (ENGINE / 'examples', ENGINE):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))
for _p in (HERE / 'agent', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(1, str(_p))

SG_DIR = Path(os.environ.get('APPML_SG_DIR') or (HERE / 'safe_greedy')).resolve()
os.environ.setdefault('APPML_SG_DIR', str(SG_DIR))

import twilight  # noqa: E402
if Path(twilight.__file__).resolve().parents[1] != ENGINE:  # e.g. ts-eval's pinned 6791b34 submodule came first
    raise ImportError(f'twilight imported from {twilight.__file__}, expected {ENGINE} (TS_ENV_DIR)')
from twilight.baselines import AGENTS  # noqa: E402

if str(SG_DIR) not in sys.path:
    sys.path.insert(1, str(SG_DIR))
import register as _sg_register  # noqa: E402,F401  (adds safe_greedy / safe_greedy_static to AGENTS)
import players as _players  # noqa: E402

_players.register_all(AGENTS)


def git(repo, *args) -> str:
    try:
        return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ''


def sha256(p) -> str | None:
    p = Path(p)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def engine_root() -> Path:
    return Path(twilight.__file__).resolve().parents[1]


def provenance(**extra) -> dict:
    root = engine_root()
    files = {p.name: sha256(p) for p in sorted(list(HERE.glob('*.py')) + list((HERE / 'agent').glob('*.py'))
                                               + list((HERE / 'datagen').glob('*.py')))}
    return {'twilight_file': twilight.__file__, 'engine_root': str(root), 'engine_commit': git(root, 'rev-parse', 'HEAD'),
            'engine_branch': git(root, 'rev-parse', '--abbrev-ref', 'HEAD'),
            'engine_dirty': bool(git(root, 'status', '--porcelain', '--untracked-files=no', '--', 'twilight')),
            'sg_dir': str(SG_DIR), 'sg_sha256': sha256(SG_DIR / 'safe_greedy.py'), 'code_sha256': files,
            'python': sys.executable, **extra}


def engine_ok(root) -> bool:
    """True if the engine checkout contains the rules-fix merge (REQUIRED_ENGINE is HEAD or an ancestor of it)."""
    try:
        r = subprocess.run(['git', '-C', str(root), 'merge-base', '--is-ancestor', REQUIRED_ENGINE, 'HEAD'],
                           capture_output=True, text=True, timeout=20)
        return r.returncode == 0
    except Exception:
        return False


def require(quiet: bool = False) -> dict:
    root = engine_root()
    if root != ENGINE:
        raise SystemExit(f'twilight imported from {root}, expected TS_ENV_DIR={ENGINE}')
    if not engine_ok(root) and not os.environ.get('APPML_ALLOW_ANY_ENGINE'):
        raise SystemExit(f'TS_ENV_DIR={root} is at commit {git(root, "rev-parse", "--short", "HEAD") or "?"}, which '
                         f'does not contain the rules-fixed engine {REQUIRED_ENGINE[:7]}. Point TS_ENV_DIR at a ts-env '
                         f'checkout of {REQUIRED_ENGINE[:7]} (see README), or set APPML_ALLOW_ANY_ENGINE=1.')
    prov = provenance()
    if not quiet:
        print(f"ts-env engine: {twilight.__file__} (commit {prov['engine_commit'][:7]} {prov['engine_branch']}"
              f"{', DIRTY twilight/' if prov['engine_dirty'] else ''}); SafeGreedy from {SG_DIR}",
              file=sys.stderr, flush=True)
    return prov
