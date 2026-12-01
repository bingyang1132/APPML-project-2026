"""Post step of b_existing.py: paired (same-decision) smoothness differences, capacity config - pool Nm full, with
game-cluster bootstrap (1,000). Replaces the -inf B4_paired entries (decisions with a zero spread / sd)."""
import os
import json, numpy as np
from pathlib import Path
O = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'why_deeper' / 'b_existing'
z = np.load(O / 'per_decision.npz'); dm = np.load(Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'metric_final' / 'decision_metrics.npz')
models = list(z['models']); cfg = np.array([m.rsplit('_s', 1)[0] for m in models]); game = z['game']; G = game.max() + 1
rng = np.random.default_rng(7)
def boot(v, g):
    s = np.bincount(g, v, G); c = np.bincount(g, minlength=G).astype(float); dr = []
    for _ in range(1000):
        w = rng.multinomial(G, np.ones(G) / G); dr.append((w * s).sum() / (w * c).sum())
    return [float(v.mean()), *map(float, np.percentile(dr, [2.5, 97.5]))]
def gm(a, c):  # config mean over models of per-decision quantity
    return np.nanmean(a[cfg == c], 0)
out = {}
for c in ['cap_best', 'cap_mlp64x2', 'cap_mlp32x2', 'cap_res1024x4', 'r2_Nplus', 'r2_Nmatch']:
    e = {}
    sd_c, sd_n = gm(z['sd_read'], c), gm(z['sd_read'], 'r1_N'); sp_c, sp_n = gm(z['spread'], c), gm(z['spread'], 'r1_N')
    ok = np.isfinite(sd_c) & np.isfinite(sd_n) & (sd_c > 0) & (sd_n > 0) & (sp_c > 0) & (sp_n > 0)
    e['log_sd_read'] = boot(np.log(sd_c[ok] / sd_n[ok]), game[ok])
    e['log_spread'] = boot(np.log(sp_c[ok] / sp_n[ok]), game[ok])
    e['log_noise_over_spread'] = boot(np.log((sd_c / sp_c)[ok] / (sd_n / sp_n)[ok]), game[ok])
    e['undec'] = boot(gm(dm['undec'], c) - gm(dm['undec'], 'r1_N'), game)
    e['stab'] = boot(gm(dm['stab'], c) - gm(dm['stab'], 'r1_N'), game)
    e['n_dec_sd'] = int(ok.sum())
    out[c] = e
r = json.load(open(O / 'b_existing.json')); r['B4_paired'] = out
json.dump(r, open(O / 'b_existing.json', 'w'), indent=1, ensure_ascii=False)
for c, e in out.items():
    print(c, {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in e.items()})
