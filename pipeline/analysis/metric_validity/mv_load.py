"""Model loader for the metric-validity study: common.load_model for 'mlp' checkpoints (all common-scale nets), and the
capacity study's own rebuild (train/train_value_cap.build_from_ckpt) for 'resmlp' checkpoints, which common.load_model
does not know. Prediction = sigmoid(net((x - mean) / std)), exactly as common.TorchMLP.predict."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP / 'train'))
import common  # noqa: E402


class _Res(common.TorchMLP):
    def __init__(self, path, device='cpu', batch=65536, name=None):  # noqa: D401  (no super().__init__ on purpose)
        import torch
        from train_value_cap import build_from_ckpt
        ck = torch.load(str(path), map_location='cpu', weights_only=False)
        self.model = build_from_ckpt(ck).to(device)
        self.mean = torch.as_tensor(ck['mean'], dtype=torch.float32).to(device)
        self.std = torch.as_tensor(ck['std'], dtype=torch.float32).to(device)
        self.feat_idx = None
        self.feat_dim_in = ck.get('feat_dim', ck['dim'])
        self.device, self.batch = device, batch
        common._Base.__init__(self, path, name=name, meta={'arch': 'resmlp'})


def load(path, device='cpu', batch=65536):
    import torch
    p = Path(path)
    ck = torch.load(str(p / 'value.pt'), map_location='cpu', weights_only=False)
    if ck.get('arch', 'mlp') == 'resmlp':
        return _Res(p / 'value.pt', device=device, batch=batch, name=p.name)
    return common.load_model(str(p), device=device, batch=batch)


if __name__ == '__main__':
    X = np.random.default_rng(0).random((4, common.FEAT_DIM), dtype=np.float32)
    for m in sys.argv[1:]:
        print(m, load(m).predict(X))
