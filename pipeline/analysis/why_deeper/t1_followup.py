"""Post hoc: truth per-step loss (T1) and per-step loss @ strong ensemble of the follow-up nets (2048x2 1-epoch d0.5 seeds
1-2), relative to pool Nm full, on the same decisions / truth as truth_metrics.npz. Game-cluster bootstrap."""
import os
import glob, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_new as SN, b3_truth as B
import decision_metrics as DM
W = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'why_deeper'
names = ['why:m2048e1d05_s1', 'why:m2048e1d05_s2', 'cap_mlp2048x2_e1d05_s0']
import mv_load
nets = [mv_load.load(SN.path_of(m), device='cuda') for m in names]
files = sorted(glob.glob(str(W / 'features' / 'feat_*.npy')))
raw = np.concatenate([np.stack([n(np.load(f)) for n in nets]) for f in files], 1)
off = np.cumsum([0] + [len(np.load(f, mmap_mode='r')) for f in files])
meta = {}
for f in sorted(glob.glob(str(W / 'features' / 'meta_*.pkl'))):
    for b in pickle.load(open(f, 'rb')):
        meta[b['idx']] = b
z = np.load(W / 'analysis' / 'truth_metrics.npz')
models = [str(m) for m in z['models']]; ix = {}; [ix.setdefault(m, i) for i, m in enumerate(models)]
VT = {r['idx']: r for r in pickle.load(open(W / 'analysis' / 'truth_metrics.VT.pkl', 'rb'))}
R = B.ref_values()
recs = {}
for ci, f in enumerate(sorted(glob.glob(str(Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'replay' / 'chunk_*.pkl')))):
    for k, d in enumerate(pickle.load(open(f, 'rb'))):
        recs[ci * 500 + k] = np.asarray(d['pool'])
t1 = np.zeros((len(names), len(z['idx']))); r1 = np.zeros_like(t1)
N = [ix[f'r1_N_s{i}'] for i in range(5)]
t1N = z['T1'][N].mean(0)
dm = np.load(Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'final_scale' / 'metric_final' / 'decision_metrics.npz')
r1N = dm['loss_R1'][N].mean(0)
for k, i in enumerate(z['idx']):
    i = int(i); b = meta[i]; n = len(b['owner']); s = off[i // 1000] + b['row0']
    rn = raw[:, s:s + n].astype(np.float64); ex = ~np.isnan(b['exact']); rn[:, ex] = b['exact'][ex]
    V = (rn @ DM.weights({'keys': b['keys'], 'owner': b['owner'], 'samp': b['samp']}, DM.S03))[:, recs[i]]
    q = B.qdist(V); T = VT[i]['T'].astype(np.float64); r = R[i]
    t1[:, k] = T.max() - q @ T; r1[:, k] = r.max() - q @ r
g = z['game']; G = g.max() + 1; rng = np.random.default_rng(3)
Wb = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(1000)]).astype(float); C = np.bincount(g, minlength=G)
out = {}
for lab, sel in (('2048×2 1 轮 d0.5，3 种子', [0, 1, 2]), ('s1', [0]), ('s2', [1]), ('s0', [2])):
    for key, x in (('T1', -(t1[sel].mean(0) - t1N)), ('R1loss', -(r1[sel].mean(0) - r1N))):
        S = np.bincount(g, weights=x, minlength=G); bt = (Wb @ S) / (Wb @ C)
        out[f'{lab}|{key}'] = [float(S.sum() / C.sum() * 1e3), float(np.percentile(bt, 2.5) * 1e3), float(np.percentile(bt, 97.5) * 1e3)]
json.dump(out, open(W / 'analysis' / 't1_followup.json', 'w'), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(k, 'x1e-3 (+ = stronger than pool Nm):', ' '.join(f'{x:+.2f}' for x in v))
