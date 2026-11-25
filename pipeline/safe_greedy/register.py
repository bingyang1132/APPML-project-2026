"""Make the SafeGreedy v2 agents selectable by name wherever ts-env's ``AGENTS`` dict is consulted.

    import register   # after anything that imports `twilight` first (ts-eval's tsenv shim, for instance)

Adds to ``twilight.baselines.AGENTS`` (the same dict ``examples/baselines.py`` re-exports, and what
ts-eval's eval/play_vs_greedy.py and oracle/value_agent.py build their ``--opponent`` from, as
``AGENTS[name](seed=seed)``; inside this pipeline ``tsenv2`` imports it for you):

=============================  ==========================================================================
``safe_greedy``                static rules + clone check, ``punish=True`` (the anchor opponent)
``safe_greedy_nopunish``       same, never takes DEFCON to 1 whoever would be blamed
``safe_greedy_static``         static rules only, ``punish=True``: about greedy's speed, for large runs
``safe_greedy_static_nopunish``  static rules only, ``punish=False``
=============================  ==========================================================================

Spawn workers. ``multiprocessing`` with the ``spawn`` start method starts a fresh interpreter that
re-imports the parent's ``__main__`` file as ``__mp_main__`` and nothing else, so the registration must run
at import time of that file (or of something it imports). The pipeline scripts import ``tsenv2`` (which
imports this module) at top level, which does exactly that; a script of your own should do the same rather
than register inside ``main()`` or ``if __name__ == "__main__":``. The engine the workers see is whatever
``twilight`` the interpreter imports (``tsenv2`` puts $TS_ENV_DIR first; PYTHONPATH is inherited by spawned
workers).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from twilight.baselines import AGENTS  # noqa: E402
from safe_greedy import (  # noqa: E402
    SafeGreedyAgent, SafeGreedyNoPunish, SafeGreedyStatic, SafeGreedyStaticNoPunish,
)

AGENTS.setdefault("safe_greedy", SafeGreedyAgent)
AGENTS.setdefault("safe_greedy_nopunish", SafeGreedyNoPunish)
AGENTS.setdefault("safe_greedy_static", SafeGreedyStatic)
AGENTS.setdefault("safe_greedy_static_nopunish", SafeGreedyStaticNoPunish)
