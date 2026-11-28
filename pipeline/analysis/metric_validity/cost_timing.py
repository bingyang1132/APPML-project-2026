"""Metric-validity study: per-model scoring cost (CPU 1 thread and GPU) of a 512x2 value net, rows/second.
    python analysis/metric_validity/cost_timing.py <out json>"""
import os
import json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, __import__('os').path.dirname(__file__))
import mv_load
torch.set_num_threads(1)
CK = os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints')) + '/'
X = np.random.default_rng(0).random((100000, 3081), dtype=np.float32)
out = {}
for name in ['r1_N_s0', 'cap_best_s0']:
    m = mv_load.load(CK + name, device='cpu', batch=4096); m.predict(X[:4096])
    t = time.perf_counter(); m.predict(X); out[f'{name}|cpu1_rows_per_s'] = 100000 / (time.perf_counter() - t)
    if torch.cuda.is_available():
        g = mv_load.load(CK + name, device='cuda', batch=65536); g.predict(X)
        t = time.perf_counter(); [g.predict(X) for _ in range(5)]; out[f'{name}|gpu_rows_per_s'] = 5e5 / (time.perf_counter() - t)
print(out); json.dump(out, open(sys.argv[1], 'w'), indent=1)
