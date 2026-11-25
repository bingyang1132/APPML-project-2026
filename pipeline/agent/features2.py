"""Value-network input: ts-env's flat observation (3,081 float32), no aux block.

Copied from ts-eval oracle/features.py (release 6d8d17b), `featurize(game, side, aux=False)` only: the aux block
was never used by V2 / V3 and is not carried over. The vector is `flatten(encode(observe(state, side, decision)))`
of whatever engine `tsenv2` put on sys.path, so it depends only on what `side` may see (tests/test_no_leak.py
checks this on the rules-fixed engine).
"""
from __future__ import annotations

import numpy as np

from twilight.encode import encode, flatten
from twilight.observe import observe

DIM = 3081


def featurize(game, side, aux: bool = False) -> np.ndarray:
    if aux:
        raise ValueError('the aux block is not supported in v2 (no v2 model uses it)')
    return flatten(encode(observe(game.state, side, game.decision)))
