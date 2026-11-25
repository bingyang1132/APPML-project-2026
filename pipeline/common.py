"""Uniform loading interface for every APPML value function (zoo, distilled students, V2, V3).

Bare checkpoint names (e.g. 'r1_N_s0') are looked up in $APPML_CKPT (default `<repo>/checkpoints`), then in
`<repo>/runs/checkpoints`. Loading the old-engine V2 / V3 prints a warning (they were trained on the pre-rules-fix
engine 6791b34 and are void on the fixed engine; they are kept only as fixed test functions). `of_game` uses
agent/features2.py (the engine `tsenv2` selected).

    import sys; sys.path.insert(0, '<repo>/pipeline')
    from common import load_model
    m = load_model('r1_N_s0')                 # bare checkpoint name, alias, or a path (see below)
    p = m.predict(X)                          # X: [n, 3081] (any float dtype, cast to float32) -> [n] P(win), float32
    p = m(X)                                  # same; makes m a drop-in for value_model.Value inside ValueGreedyAgent

Accepted `path`:
  * an alias: 'V2' ($TS_EVAL_DIR/oracle/value.pt, default <repo>/third_party/ts-eval/oracle/value.pt), 'V3'
    ($APPML_V3, not public) -- both OLD ENGINE (6791b34), void on the rules-fixed engine
  * a checkpoint name under $APPML_CKPT or <repo>/runs/checkpoints (directory with value.pt or model.json)
  * a `.pt` file in the ts-eval `train_value.py` checkpoint format: dict with state_dict, mean, std, dim, hidden,
    depth (optional feat_idx). depth 0 = logistic regression on the standardised input. An optional 'widths'
    list (e.g. [1024, 512]) builds a non-uniform GELU MLP instead of hidden x depth.
  * a directory holding `model.json` = {"kind": ..., ...}:
        kind 'torch_mlp'  {"file": "value.pt"}                         -> the .pt format above
        kind 'ensemble'   {"members": [path, ...], "combine": "mean"}  -> mean of member probabilities
                          ("logit_mean" averages logits instead); member paths may be relative to the directory
        kind 'lightgbm'   {"file": "model.txt", "feat_idx": null}      -> lightgbm.Booster, binary objective
        kind 'sklearn'    {"file": "model.joblib", "feat_idx": null}   -> estimator with predict_proba
        kind 'linear_proj'{"file": "model.npz"}                        -> sigmoid(((X-mean)/std)[:, idx] @ P @ w + b)
                          (npz keys mean, std, idx (optional), P (optional, e.g. PCA basis), w, b)
  * a directory holding only `value.pt` (treated as torch_mlp).

Device: load_model(path, device=None). None -> $APPML_DEVICE if set, else 'cpu'. Torch models run on that device
in batches of `batch` rows (default 65536); the output is always a numpy float32 array on the host. CPU users in
many worker processes should call torch.set_num_threads(1) themselves.

Every loaded object has: .predict(X), .__call__(X), .name, .path, .kind, .meta (dict), .aux = False,
.feat_dim = 3081, and .of_game(game, side) (same semantics as value_model.Value.of_game: exact on finished games).

Saving helpers for producers: save_mlp(dir, model, mean, std, hidden, depth, widths=None, extra=None),
save_ensemble(dir, member_paths), write_model_json(dir, kind, **fields).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ALIASES = {
    'V2': Path(os.environ.get('TS_EVAL_DIR', REPO / 'third_party' / 'ts-eval')) / 'oracle' / 'value.pt',
    'V3': Path(os.environ.get('APPML_V3', REPO / 'checkpoints' / 'V3_not_public' / 'value.pt')),
}
OLD_ENGINE = {'V2', 'V3'}
FEAT_DIM = 3081
V2_DIR = Path(os.environ.get('APPML_CKPT', REPO / 'checkpoints'))
ZOO_DIR = REPO / 'runs' / 'checkpoints'


def _as_f32(X) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[None]
    return X.astype(np.float32, copy=False)


class _Base:
    kind = 'base'
    aux = False
    feat_dim = FEAT_DIM

    def __init__(self, path, name=None, meta=None):
        self.path = str(path)
        self.name = name or Path(path).name
        self.meta = meta or {}

    def predict(self, X) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, X) -> np.ndarray:
        return self.predict(X)

    def of_game(self, game, side) -> float:
        if game.decision is None:
            w = game.state.winner
            return 0.5 if w is None else (1.0 if w is side else 0.0)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import tsenv2  # noqa: F401  (engine = $TS_ENV_DIR)
        from features2 import featurize
        return float(self.predict(featurize(game, side, aux=False))[0])

    def __repr__(self):
        return f'<{type(self).__name__} {self.name} kind={self.kind} path={self.path}>'


# ----------------------------------------------------------------------------------------------- torch MLP
def build_mlp(dim, hidden=512, depth=2, widths=None, dropout=0.0):
    """ValueMLP-compatible network (same module names: net.0, net.3, ... so train_value state_dicts load)."""
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            layers, d = [], dim
            ws = list(widths) if widths is not None else [hidden] * depth
            for w in ws:
                layers += [nn.Linear(d, w), nn.GELU(), nn.Dropout(dropout)]
                d = w
            layers += [nn.Linear(d, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    return MLP()


class TorchMLP(_Base):
    kind = 'torch_mlp'

    def __init__(self, path, device='cpu', batch=65536, name=None):
        import torch
        ck = torch.load(str(path), map_location='cpu', weights_only=False)
        self.model = build_mlp(ck['dim'], ck.get('hidden', 512), ck.get('depth', 2), ck.get('widths'))
        self.model.load_state_dict(ck['state_dict'])
        self.model.eval().to(device)
        self.mean = torch.as_tensor(ck['mean'], dtype=torch.float32).to(device)
        self.std = torch.as_tensor(ck['std'], dtype=torch.float32).to(device)
        fi = ck.get('feat_idx')
        self.feat_idx = None
        if fi is not None and not (len(fi) == FEAT_DIM and list(fi) == list(range(FEAT_DIM))):
            self.feat_idx = torch.as_tensor(np.asarray(fi), device=device)
        self.feat_dim_in = ck.get('feat_dim', ck['dim'])
        self.device, self.batch = device, batch
        meta = {k: ck[k] for k in ('hidden', 'depth', 'widths', 'dim') if k in ck}
        meta.update(ck.get('extra', {}) or {})
        super().__init__(path, name=name, meta=meta)

    def predict(self, X) -> np.ndarray:
        import torch
        X = _as_f32(X)
        out = np.empty(len(X), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(X), self.batch):
                x = torch.from_numpy(np.ascontiguousarray(X[i:i + self.batch])).to(self.device)
                x = x[:, self.feat_idx] if self.feat_idx is not None else x[:, :self.feat_dim_in]
                out[i:i + len(x)] = torch.sigmoid(self.model((x - self.mean) / self.std)).float().cpu().numpy()
        return out


# ----------------------------------------------------------------------------------------------- others
class Ensemble(_Base):
    kind = 'ensemble'

    def __init__(self, path, members, combine='mean', name=None, meta=None):
        self.members = members
        self.combine = combine
        super().__init__(path, name=name, meta=meta)

    def predict(self, X) -> np.ndarray:
        X = _as_f32(X)
        ps = np.stack([m.predict(X) for m in self.members]).astype(np.float64)
        if self.combine == 'logit_mean':
            ps = np.clip(ps, 1e-7, 1 - 1e-7)
            z = np.log(ps / (1 - ps)).mean(0)
            return (1 / (1 + np.exp(-z))).astype(np.float32)
        return ps.mean(0).astype(np.float32)


class LightGBMModel(_Base):
    kind = 'lightgbm'

    def __init__(self, path, file, feat_idx=None, num_threads=None, name=None, meta=None):
        import lightgbm as lgb
        self.booster = lgb.Booster(model_file=str(file))
        self.feat_idx = None if feat_idx is None else np.asarray(feat_idx)
        self.num_threads = num_threads if num_threads is not None else int(os.environ.get('APPML_LGB_THREADS', '8'))
        super().__init__(path, name=name, meta=meta)

    def predict(self, X) -> np.ndarray:
        X = _as_f32(X)
        if self.feat_idx is not None:
            X = X[:, self.feat_idx]
        return self.booster.predict(X, num_threads=self.num_threads).astype(np.float32)


class SklearnModel(_Base):
    kind = 'sklearn'

    def __init__(self, path, file, feat_idx=None, name=None, meta=None):
        import joblib
        self.est = joblib.load(str(file))
        self.feat_idx = None if feat_idx is None else np.asarray(feat_idx)
        super().__init__(path, name=name, meta=meta)

    def predict(self, X) -> np.ndarray:
        X = _as_f32(X)
        if self.feat_idx is not None:
            X = X[:, self.feat_idx]
        return self.est.predict_proba(X)[:, 1].astype(np.float32)


class LinearProj(_Base):
    kind = 'linear_proj'

    def __init__(self, path, file, name=None, meta=None):
        z = np.load(str(file))
        self.mean = z['mean'].astype(np.float32); self.std = z['std'].astype(np.float32)
        self.idx = z['idx'] if 'idx' in z.files else None
        self.P = z['P'].astype(np.float32) if 'P' in z.files else None
        self.w = z['w'].astype(np.float32).reshape(-1); self.b = float(np.asarray(z['b']).reshape(-1)[0])
        super().__init__(path, name=name, meta=meta)

    def predict(self, X) -> np.ndarray:
        X = (_as_f32(X) - self.mean) / self.std
        if self.idx is not None:
            X = X[:, self.idx]
        if self.P is not None:
            X = X @ self.P
        z = X @ self.w + self.b
        return (1 / (1 + np.exp(-z.astype(np.float64)))).astype(np.float32)


# ----------------------------------------------------------------------------------------------- loader
def _resolve(path, base: Path | None = None) -> Path:
    s = str(path)
    if s in ALIASES:
        return ALIASES[s]
    p = Path(s)
    if not p.is_absolute() and base is not None and (base / p).exists():
        p = base / p
    if not p.exists() and (V2_DIR / s).exists():  # bare v2 checkpoint name, e.g. 'S_s0'
        p = V2_DIR / s
    if not p.exists() and (ZOO_DIR / s).exists():  # bare name of a checkpoint you trained into runs/
        p = ZOO_DIR / s
    return p


def load_model(path, device: str | None = None, batch: int = 65536):
    """Load any APPML value function; returns an object with .predict(X float32 [n, 3081]) -> [n] P(win)."""
    device = device or os.environ.get('APPML_DEVICE', 'cpu')
    alias = str(path) if str(path) in ALIASES else None
    if alias in OLD_ENGINE and not os.environ.get('APPML_QUIET_OLD'):
        print(f'WARNING: {alias} was trained on the pre-rules-fix engine (6791b34); void on the fixed engine',
              file=sys.stderr, flush=True)
    p = _resolve(path)
    if not p.exists():
        raise FileNotFoundError(f'no model at {path!r} (resolved {p})')
    if p.is_file():
        if p.suffix == '.json':
            p = p.parent
        else:
            return TorchMLP(p, device=device, batch=batch, name=alias or (p.parent.name if p.name == 'value.pt' else p.stem))
    spec_f = p / 'model.json'
    if not spec_f.exists():
        if (p / 'value.pt').exists():
            return TorchMLP(p / 'value.pt', device=device, batch=batch, name=p.name)
        raise FileNotFoundError(f'{p} has neither model.json nor value.pt')
    spec = json.loads(spec_f.read_text())
    kind, name, meta = spec['kind'], spec.get('name', p.name), spec.get('meta', {})
    if kind == 'torch_mlp':
        m = TorchMLP(p / spec.get('file', 'value.pt'), device=device, batch=batch, name=name)
        m.meta.update(meta); m.path = str(p)
        return m
    if kind == 'ensemble':
        members = [load_model(_resolve(q, p), device=device, batch=batch) for q in spec['members']]
        return Ensemble(p, members, spec.get('combine', 'mean'), name=name, meta=meta)
    if kind == 'lightgbm':
        return LightGBMModel(p, p / spec.get('file', 'model.txt'), spec.get('feat_idx'), name=name, meta=meta)
    if kind == 'sklearn':
        return SklearnModel(p, p / spec.get('file', 'model.joblib'), spec.get('feat_idx'), name=name, meta=meta)
    if kind == 'linear_proj':
        return LinearProj(p, p / spec.get('file', 'model.npz'), name=name, meta=meta)
    raise ValueError(f'unknown model kind {kind!r} in {spec_f}')


# ----------------------------------------------------------------------------------------------- saving
def write_model_json(d, kind, **fields):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    (d / 'model.json').write_text(json.dumps({'kind': kind, **fields}, indent=1, default=str))


def save_mlp(d, model, mean, std, hidden=512, depth=2, widths=None, extra=None, name=None, meta=None,
             feat_idx=None, state_dict=None):
    """Save a torch MLP (build_mlp / ValueMLP module names) in train_value format + model.json.
    feat_idx: optional input-column subset (mean / std are then over those columns); depth 0 = logistic."""
    import torch
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in (state_dict or model.state_dict()).items()}
    dim = FEAT_DIM if feat_idx is None else len(feat_idx)
    ck = {'state_dict': sd, 'mean': torch.as_tensor(mean).float().cpu(), 'std': torch.as_tensor(std).float().cpu(),
          'dim': dim, 'hidden': hidden, 'depth': depth, 'feat_dim': FEAT_DIM,
          'feat_idx': None if feat_idx is None else [int(i) for i in feat_idx], 'aux': False}
    if widths is not None:
        ck['widths'] = list(widths)
    if extra:
        ck['extra'] = extra
    torch.save(ck, d / 'value.pt')
    write_model_json(d, 'torch_mlp', file='value.pt', name=name or d.name, meta=meta or {})
    return d


def save_ensemble(d, member_paths, combine='mean', name=None, meta=None):
    write_model_json(d, 'ensemble', members=[str(m) for m in member_paths], combine=combine,
                     name=name or Path(d).name, meta=meta or {})
    return Path(d)


if __name__ == '__main__':  # smoke test: python common.py [model ...] (default: the shipped checkpoints)
    import time
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tsenv2  # noqa: F401
    from twilight import Game
    from twilight.baselines import AGENTS
    from features2 import featurize
    names = sys.argv[1:] or ['r1_N_s0', 'r1_S_s0']
    g = Game(seed=1); a = AGENTS['greedy'](seed=1); rows = []
    while g.decision is not None and len(rows) < 256:
        rows.append(featurize(g, g.decision.player))
        r = a.act(g, g.decision); g.step(r[0] if isinstance(r, tuple) else r)
    X = np.stack(rows)
    for n in names:
        m = load_model(n)
        t = time.perf_counter(); p = m.predict(X); dt = time.perf_counter() - t
        print(m, f'{len(X)} positions, P(win) first 4 = {np.round(p[:4], 3)}, mean {p.mean():.3f}, {dt:.2f}s')
