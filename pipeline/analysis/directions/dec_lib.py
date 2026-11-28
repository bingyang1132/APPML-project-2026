"""Shared helpers for the replayed decision points (replay_decisions.py output)."""
from __future__ import annotations

import os
import glob
import json
import pickle
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
CONFIGS = ['r1_N', 'r2_Nplus', 'r2_V2mixf', 'r2_V2mix', 'r2_Nmatch', 'cap_best', 'r1_S']
MODELS = [f'{c}_s{i}' for c in CONFIGS for i in range(5)]
MI = {m: i for i, m in enumerate(MODELS)}


def load(dirpath):
    out = []
    for f in sorted(glob.glob(str(Path(dirpath) / 'chunk_*.pkl'))):
        out += pickle.load(open(f, 'rb'))
    return out


def row_values(d, mi):
    """Per-row value for model index (or list of indices -> mean of probabilities), exact outcomes substituted."""
    if isinstance(mi, (list, tuple, np.ndarray)):
        v = d['raw'][list(mi)].mean(0)
    else:
        v = d['raw'][mi].copy()
    ex = ~np.isnan(d['exact'])
    v = v.astype(np.float64)
    v[ex] = d['exact'][ex]
    return v


def option_values(d, mi, samples=(0, 1, 2, 3)):
    """Option means over the given sample indices (non-stochastic options have only sample 0)."""
    v = row_values(d, mi)
    n = len(d['keys'])
    out = np.zeros(n)
    sset = np.isin(d['samp'], samples)
    for i in range(n):
        m = (d['owner'] == i) & sset
        if not m.any():  # non-stochastic: one row, sample 0
            m = (d['owner'] == i) & (d['samp'] == 0)
        out[i] = v[m].mean()
    return out


def choice(d, vals):
    """argmax inside the agent's choice pool; ties -> set of tied indices."""
    pool = d['pool']
    best = vals[pool].max()
    return [int(i) for i in pool if vals[i] >= best - 1e-9]


def top2_gap(d, vals):
    pool = d['pool']
    if len(pool) < 2:
        return np.nan
    s = np.sort(vals[pool])[::-1]
    return float(s[0] - s[1])
