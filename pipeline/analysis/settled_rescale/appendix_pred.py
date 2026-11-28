"""Appendix 0.10 of the settled-reading rescale: the settled-reading decision-level predictions for the
capacity models, written BEFORE the capacity games of the rescale are analysed.

part 1 (--dm only): direction = sign of (pool Nm full mean - capacity config mean) of the per-step loss @ strong
         ensemble (C_R1_loss, lower = stronger) on the settled-reading decision metrics; no Elo involved.
part 2 (--pred, a predict_rescale.py predictions.json on the new-Elo x settled-metric root): calibrated Delta vs pool
         Nm full and its prediction interval, for every metric; the representative C_R1_loss also goes to the
         --pred-settled file read by analyze_rescale.py.

    python analysis/settled_rescale/appendix_pred.py --dm <dir>/decision_metrics.npz [--pred <predictions.json>] --out <json>
"""
from __future__ import annotations

import argparse, json, time

import numpy as np

CAP = {'Cb': ('cap_best', 5), 'Rr': ('cap_res1024x4', 3), 'M64': ('cap_mlp64x2', 1), 'M32': ('cap_mlp32x2', 1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dm', required=True); ap.add_argument('--pred'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    z = np.load(a.dm)
    models = list(z['models'])
    res = {'made': time.strftime('%F %T'), 'part1': {}, 'delta_sign': {}}
    for key in ('loss_R1', 'agree_R1', 'loss_R3', 'loss_R4', 'loss_R5'):
        v = {m: float(np.nanmean(z[key][models.index(m)])) for m in models}
        sgn = -1 if key.startswith('loss') else 1          # oriented: + = predicted stronger
        xN = np.mean([v[f'r1_N_s{i}'] for i in range(5)])
        row = {}
        for c, (code, k) in CAP.items():
            xs = [v[f'{code}_s{i}'] for i in range(k)]
            if np.all(np.isnan(xs)):
                continue
            d = sgn * (np.mean(xs) - xN)
            row[c] = {'metric_cap': float(np.mean(xs)), 'metric_N': float(xN), 'oriented_diff': float(d), 'sign': int(np.sign(d))}
        res['part1'][key] = row
    res['delta_sign'] = {c: e['sign'] for c, e in res['part1']['loss_R1'].items()}
    if a.pred:
        P = json.load(open(a.pred))
        code2 = {v[0]: c for c, v in CAP.items()}
        res['part2'] = {mid: {code2[cc]: {k: e[k] for k in ('pred', 'pi_lo', 'pi_hi', 'delta_vs_N', 'delta_pi_lo', 'delta_pi_hi', 'delta_sign')}
                              for cc, e in m['configs'].items()} | {'slope': m['slope'], 'label': m['label']}
                        for mid, m in P['metrics'].items()}
        res['delta'] = {c: res['part2']['C_R1_loss'][c]['delta_vs_N'] for c in CAP if c in res['part2']['C_R1_loss']}
        res['delta_sign'] = {c: res['part2']['C_R1_loss'][c]['delta_sign'] for c in CAP if c in res['part2']['C_R1_loss']}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1)[:4000])


if __name__ == '__main__':
    main()
