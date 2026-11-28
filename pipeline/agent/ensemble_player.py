"""Seed-ensemble value player for the denoise check (2026-11-26, the denoise check).

EnsembleValue(members) is a callable X -> P(win): the MEAN OF THE MEMBERS' PROBABILITIES (not of their logits).
Reasons: the value player averages readings over samples and substitutes exact outcomes (0 / 0.5 / 1) on terminal rows,
both in probability space, so a probability mean keeps the whole estimate a plain average of win-probability
estimates (a mixture of the members' predictive distributions); it is also the ensemble every offline / single-step
number of the directions write-up used (analysis/directions/dec_lib.row_values). On these calibrated members the
two means differ little; the logit mean would only push readings near 0 / 1 further out.

EnsembleValueAgent(values, ...) = value_agent2.ValueGreedyAgent2 with that callable as its value function; nothing
else is changed (same pruning, sampling, masking, tie-breaking, seeds). With ONE member it is step-for-step the
original player: the member's float32 output is cast to float64, averaged over one row and cast back, i.e.
unchanged (checked on stored games by analysis/denoise/check_denoise_reuse.py).

    import tsenv2; from ensemble_player import EnsembleValueAgent
    ag = EnsembleValueAgent([f'{CK}/r2_Nplus_s{i}' for i in range(5)], seed=s, k=8, salt='a')
"""
from __future__ import annotations

import numpy as np

import value_agent2 as va


class EnsembleValue:
    combine = 'prob_mean'

    def __init__(self, members):
        self.members = [va.load_value(m) for m in members]
        self.names = [str(m) for m in members]

    def __call__(self, X):
        ps = np.stack([np.asarray(m(X), dtype=np.float32).reshape(-1) for m in self.members]).astype(np.float64)
        return ps.mean(0).astype(np.float32)


class EnsembleValueAgent(va.ValueGreedyAgent2):
    name = 'value_greedy2_ensemble'

    def __init__(self, values, seed: int = 0, **kw):
        ens = values if isinstance(values, EnsembleValue) else EnsembleValue(values)
        super().__init__(ens, seed=seed, **kw)
