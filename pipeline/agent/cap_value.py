"""Value loader for capacity-sweep checkpoints in the game runners (2026-11-27, prospective metric test,
the prospective metric test). Nothing in value_agent2 / run_games_r1 / run_queue / common is changed.

value_agent2.load_value -> common.load_model knows only 'mlp' checkpoints (train_value2's ValueMLP; capacity-sweep
MLPs of any width load through it unchanged, their keys net.0 / net.3 / net.6 are the same). Residual checkpoints
('arch': 'resmlp', train/train_value_cap.py) are rebuilt here from the checkpoint's own metadata (arch, dim, hidden,
depth, ln) with train_value_cap.build_from_ckpt, and wrapped so that predict() is exactly common.TorchMLP.predict
(sigmoid(net((x - mean) / std)), same batching, same float32 path).

    load_value(path)       -> as value_agent2.load_value, plus resmlp checkpoints
    load_value_meta(path)  -> metadata-driven build for ANY capacity checkpoint (also 'mlp'); used only by
                              agent/cap_equiv_check.py to show the metadata path plays the same games as the original
                              loader on an MLP 512x2 capacity checkpoint
    patch()                -> value_agent2.load_value = load_value (in this process)
"""
from __future__ import annotations

import sys
from pathlib import Path

H = Path(__file__).resolve().parents[1]
for _p in (H, H / 'agent', H / 'train'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_ORIG = None


class MetaNet:
    """common.TorchMLP-compatible value object for a checkpoint rebuilt by train_value_cap.build_from_ckpt."""
    aux = False
    feat_dim = 3081
    kind = 'torch_cap'

    def __init__(self, ckdir, device='cpu', batch=65536):
        import torch
        import common
        from train_value_cap import build_from_ckpt
        p = Path(ckdir)
        f = p / 'value.pt' if p.is_dir() else p
        ck = torch.load(str(f), map_location='cpu', weights_only=False)
        self.arch = ck.get('arch', 'mlp')
        self.model = build_from_ckpt(ck).to(device)
        self.mean = torch.as_tensor(ck['mean'], dtype=torch.float32).to(device)
        self.std = torch.as_tensor(ck['std'], dtype=torch.float32).to(device)
        self.feat_idx = None
        assert ck.get('feat_idx') is None or list(ck['feat_idx']) == list(range(common.FEAT_DIM)), 'feat_idx not supported'
        self.feat_dim_in = ck.get('feat_dim', ck['dim'])
        self.device, self.batch = device, batch
        self.path = str(p); self.name = p.name if p.is_dir() else p.parent.name
        self.meta = {k: ck.get(k) for k in ('arch', 'hidden', 'depth', 'ln', 'dim')}
        self._predict = common.TorchMLP.predict       # the very same function body
        self._of_game = common._Base.of_game

    def predict(self, X):
        return self._predict(self, X)

    def __call__(self, X):
        return self.predict(X)

    def of_game(self, game, side):
        return self._of_game(self, game, side)

    def __repr__(self):
        return f'<MetaNet {self.name} {self.meta}>'


def _arch(path):
    import torch
    p = Path(path)
    f = p / 'value.pt' if p.is_dir() else p
    if not f.exists():
        return None
    return torch.load(str(f), map_location='cpu', weights_only=False).get('arch', 'mlp')


def load_value(value):
    import os
    import value_agent2 as va
    orig = _ORIG or va.load_value
    if isinstance(value, (str, Path)) and _arch(value) == 'resmlp':
        return MetaNet(value, device=os.environ.get('APPML_DEVICE', 'cpu'))
    return orig(value)


def load_value_meta(value):
    import os
    return MetaNet(value, device=os.environ.get('APPML_DEVICE', 'cpu'))


def patch():
    global _ORIG
    import value_agent2 as va
    if va.load_value is not load_value:
        _ORIG = va.load_value
        va.load_value = load_value
