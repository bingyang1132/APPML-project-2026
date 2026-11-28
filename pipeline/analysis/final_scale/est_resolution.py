"""Design-time resolution estimate for the final-player rescale (the final-scale pre-registration 0.5).

Uses only games that already exist (original scale 48,500 + settled rescale scale part 25,000), never final-player
games. Joint bootstrap (as analyze_rescale.py, configuration level): per draw one c(model) and one w(seed) for both
scales. Variance components of every primary difference and of its change (settled - original):
  full      : both layers (the reported intervals)
  seeds     : game-seed layer only (c = 1): the game-noise part of each side
Projected half-width of the change on the final design = 1.96 * sqrt(var_full_change - v_new_noise * (1 - r)), r =
(settled games / final games) in the pairs that carry the difference, i.e. the new side's game noise scaled by 1/n.

    python analysis/final_scale/est_resolution.py --boot 400 --out <json>
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis')); sys.path.insert(0, str(EXP / 'analysis' / 'settled_rescale'))
import analyze_cs as A  # noqa: E402
import analyze_rescale as R  # noqa: E402

# games per pair, settled design -> final design (scale part); r = n_settled / n_final per section
R_KEY, R_OTHER, R_SG = 1500 / 2500, 500 / 1000, 500 / 2000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--boot', type=int, default=400); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    _, old_s, _, _, _ = A.load(False)
    man = [e for e in json.load(open(R.NEWM))['entries'] if e['section'] in ('key', 'other', 'sg')]
    new, pn, inn = R.read_manifest(man)
    oA, nA = R.Arr(old_s), R.Arr(new)
    comps = A.PRIMARY + A.SECONDARY
    acc = {m: {k: ([], []) for k, *_ in comps} for m in ('full', 'seeds')}
    for b in range(a.boot):
        cm = np.ones(len(R.MODELS))
        for c, k in R.NSEED.items():
            ids = [R.MI[f'{c}{s}'] for s in range(k)]
            cm[ids] = np.bincount(rng.integers(0, k, k), minlength=k)
        ws = np.bincount(rng.integers(0, 250, 250), minlength=250).astype(float)
        for mode in ('full', 'seeds'):
            c_ = cm if mode == 'full' else np.ones(len(R.MODELS))
            eo = R.cfg_fit(oA, ws[oA.SD] * c_[oA.MA] * c_[oA.MB])[0]
            en = R.cfg_fit(nA, ws[nA.SD] * c_[nA.MA] * c_[nA.MB])[0]
            for k, x, y, _ in comps:
                acc[mode][k][0].append(eo[R.CI[x]] - eo[R.CI[y]]); acc[mode][k][1].append(en[R.CI[x]] - en[R.CI[y]])
    out = {}
    for k, x, y, lab in comps:
        fo, fn = map(np.array, acc['full'][k]); so, sn = map(np.array, acc['seeds'][k])
        v_change = np.var(fn - fo, ddof=1); v_new_noise = np.var(sn, ddof=1); v_old_noise = np.var(so, ddof=1)
        r = R_KEY if (x, y) in (('Nmt', 'Sm'), ('Vf', 'Nmt'), ('N', 'S'), ('Vx', 'Np'), ('Vf', 'Sm'), ('Np', 'N'),
                                ('Vx', 'N')) else R_OTHER
        proj_change = 1.96 * np.sqrt(max(v_change - v_new_noise * (1 - r), 0))
        # final - settled: both sides' game noise (settled as measured, final scaled) + an interaction term that we
        # bound above by the settled - original interaction (v_change - v_new_noise - v_old_noise)
        v_int = max(v_change - v_new_noise - v_old_noise, 0)
        proj_fs = 1.96 * np.sqrt(v_int + v_new_noise + v_new_noise * r)
        proj_fs_noint = 1.96 * np.sqrt(v_new_noise + v_new_noise * r)
        out[k] = dict(label=lab, half_new_full_settled=float(1.96 * np.std(fn, ddof=1)),
                      half_old_full=float(1.96 * np.std(fo, ddof=1)),
                      half_change_settled=float(1.96 * np.sqrt(v_change)),
                      half_new_noise_settled=float(1.96 * np.sqrt(v_new_noise)),
                      half_old_noise=float(1.96 * np.sqrt(v_old_noise)),
                      half_interaction=float(1.96 * np.sqrt(v_int)), r=r,
                      proj_half_new_full=float(1.96 * np.sqrt(max(np.var(fn, ddof=1) - v_new_noise * (1 - r), 0))),
                      proj_half_change_final_vs_original=float(proj_change),
                      proj_half_change_final_vs_settled=float(proj_fs),
                      proj_half_change_final_vs_settled_no_interaction=float(proj_fs_noint))
        print(k, {kk: (round(v, 1) if isinstance(v, float) else v) for kk, v in out[k].items()}, flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
