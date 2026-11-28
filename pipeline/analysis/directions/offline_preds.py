"""Directions analysis C: forward pass of stored checkpoints over the cached held-out sets (no training).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python analysis/directions/offline_preds.py \
        --out <data>/analysis_directions/preds

Writes <out>/<pool>_pred.npy (float32 [n_models, n]), <out>/models.json, and copies y / meta plus a small decoded
feature table (<pool>_feat.npz: vp, defcon, ar, turn, phase, dtype, to_move_me, ussr) taken from the observation
vector (ts-env encode layout: countries 84 x 27, then the 153-dim global block).
"""
from __future__ import annotations

import os
import argparse, json, sys, time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))
import common  # noqa: E402

CK = Path(os.environ.get('APPML_CKPT', Path(__file__).resolve().parents[3] / 'checkpoints'))
CACHE = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'offline_r2' / 'cache'
POOLS = ['Nm', 'S', 'V1', 'V1f']
G0 = 84 * 27
PHASES = ['setup', 'headline', 'action_round', 'turn_end', 'game_over']
DTYPES = ['setup_influence', 'headline', 'play_card', 'card_use', 'place_influence', 'remove_influence', 'coup_target',
          'realign_target', 'realign_continue', 'discard_card', 'choose_card', 'choose_country', 'choose_region',
          'choose_number', 'choose_option', 'confirm', 'space_race']


def model_list():
    ms = []
    for c in ['r1_S', 'r1_N', 'r1_Na', 'r2_Nplus', 'r2_V2mixf', 'r2_V2mix', 'r2_Nmatch', 'r2_V2only', 'r2_Nearly',
              'r2_Snosui', 'r2_p5k_Nmatch', 'cap_best']:
        ms += [f'{c}_s{i}' for i in range(5)]
    ms += [f'r1_N_sub{i}' for i in range(5)]
    ms += [f'cap_mlp512x2_s{i}' for i in range(3)] + [f'cap_mlp2048x2_s{i}' for i in range(3)]
    ms += ['cap_mlp128x2_f10_s0', 'cap_mlp128x2_f30_s0', 'cap_mlp512x2_f10_s0', 'cap_mlp512x2_f30_s0',
           'cap_mlp32x2_s0', 'cap_mlp64x2_s0']
    return [m for m in ms if (CK / m).exists()]


def decode(X):
    g = X[:, G0:G0 + 153]
    return dict(vp=np.rint(g[:, 0] * 20).astype(np.int16), defcon=np.rint(g[:, 1] * 5).astype(np.int8),
                ar=np.rint(g[:, 2] * 8).astype(np.int8), turn=np.rint(g[:, 3] * 10).astype(np.int8),
                ussr=(g[:, 23] > 0.5), to_move_me=(g[:, 24] > 0.5),
                phase=np.argmax(g[:, 40:45], 1).astype(np.int8),
                dtype=np.where(g[:, 45:62].max(1) > 0.5, np.argmax(g[:, 45:62], 1), -1).astype(np.int8),
                hand=np.rint(g[:, 12] * 12).astype(np.int8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--pools', default=','.join(POOLS))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ms = model_list()
    json.dump(ms, open(out / 'models.json', 'w'))
    models = [common.load_model(str(CK / m), device='cuda', batch=65536) for m in ms]
    for p in args.pools.split(','):
        t0 = time.time()
        X = np.load(CACHE / f'{p}_heldout_X.npy', mmap_mode='r')
        y = np.load(CACHE / f'{p}_heldout_y.npy'); meta = np.load(CACHE / f'{p}_heldout_meta.npy')
        np.save(out / f'{p}_y.npy', y); np.save(out / f'{p}_meta.npy', meta)
        P = np.zeros((len(ms), len(y)), np.float32)
        feats = None
        step = 200000
        for i in range(0, len(y), step):
            xb = np.ascontiguousarray(X[i:i + step], dtype=np.float32)
            f = decode(xb)
            feats = f if feats is None else {k: np.concatenate([feats[k], f[k]]) for k in f}
            for j, m in enumerate(models):
                P[j, i:i + len(xb)] = m.predict(xb)
        np.save(out / f'{p}_pred.npy', P)
        np.savez(out / f'{p}_feat.npz', **feats)
        print(p, len(y), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
