#!/usr/bin/env python3
"""
Generate primary-challenge predictions with the ensemble from train_final_push.py.

A missing or incompatible checkpoint stops the script instead of being skipped.
"""

import os
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from models.advanced import ATCNet, EEGConformer, MixNet, STGNN
from models.ctnet import CTNet
from models.deepconv import ShallowConvNet
from models.eegnet import EEGNet, EEGNetAttention
from train_final_push import CSPFixed
from utils.euclidean_alignment import EuclideanAlignmentFixed

PRIMARY = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get(
    'NEXUS_DATA', PRIMARY.parent / '[Public] Dataset + Challenge Statement' / 'Dataset'))
CKPT_DIR = PRIMARY / 'checkpoints'
# predictions/ holds the files from the datathon, so new runs go somewhere else
OUT_DIR = PRIMARY / 'predictions_ensemble'

LABELS = ['left_hand', 'right_hand', 'both_hands', 'both_feet']
CSP_WEIGHT = 0.19

# model, checkpoint, ensemble weight, input
# The _ea checkpoints score higher on filtered data than on aligned data
# (ShallowConvNet: 61.9% vs 52.1% on the validation split), so they get filtered.
NETWORKS = [
    (EEGNet, 'eegnet.pt', 0.06, 'raw'),
    (EEGNetAttention, 'eegnet_attention.pt', 0.09, 'raw'),
    (CTNet, 'ctnet.pt', 0.12, 'raw'),
    (ATCNet, 'atcnet_opt.pt', 0.05, 'raw'),
    (STGNN, 'stgnn_ea_v2.pt', 0.05, 'filtered'),
    (MixNet, 'mixnet_ea_v2.pt', 0.10, 'filtered'),
    (ShallowConvNet, 'shallowconvnet_ea_v2.pt', 0.17, 'filtered'),
    (partial(EEGConformer, depth=4), 'eegconformer_ea_v2.pt', 0.13, 'filtered'),
]

# On MPS, EEGNet and ATCNet fall to chance accuracy with torch 2.14
device = torch.device('cpu')


def bandpass(X):
    b, a = signal.butter(4, [4, 40], btype='band', fs=160)
    return signal.filtfilt(b, a, X, axis=-1).astype(np.float32)


def zscore(X):
    return (X - X.mean(axis=2, keepdims=True)) / (X.std(axis=2, keepdims=True) + 1e-8)


def make_views(X, aligner):
    filtered = bandpass(X)
    return {'raw': zscore(X), 'filtered': zscore(filtered), 'aligned': zscore(aligner.transform(filtered))}


def label_name(raw):
    return str(raw[0]) if hasattr(raw, '__getitem__') else str(raw.limb)


def load_training():
    files = sorted((DATA_DIR / 'Training').glob('X_train_*.npy'),
                   key=lambda f: int(f.stem.split('_')[-1]))
    if not files:
        raise FileNotFoundError(f'No training data in {DATA_DIR / "Training"}. Set NEXUS_DATA.')
    X, y = [], []
    for f in files:
        pid = f.stem.split('_')[-1]
        X.append(np.load(f).astype(np.float32))
        raw = np.load(f.with_name(f'y_train_{pid}.npy'), allow_pickle=True)
        y.extend(LABELS.index(label_name(l)) for l in raw)
    return np.concatenate(X), np.array(y)


def load_networks():
    networks = []
    for build, ckpt, weight, view in NETWORKS:
        model = build(n_channels=64, n_timepoints=656, n_classes=4)
        model.load_state_dict(torch.load(CKPT_DIR / ckpt, map_location='cpu', weights_only=True))
        networks.append((model.to(device).eval(), weight, view))
        print(f'  Loaded {ckpt} (weight {weight:.2f}, {view} input)')
    return networks


@torch.no_grad()
def network_probs(model, X, batch_size=64):
    batches = torch.from_numpy(X).split(batch_size)
    return np.concatenate([torch.softmax(model(b.to(device)), 1).cpu().numpy() for b in batches])


def ensemble_probs(views, networks, csp, scaler, svm):
    probs = CSP_WEIGHT * svm.predict_proba(scaler.transform(csp.transform(views['aligned'])))
    for model, weight, view in networks:
        probs += weight * network_probs(model, views[view])
    return probs


def main():
    print('Loading networks...')
    networks = load_networks()

    print('Loading training data...')
    X, y = load_training()
    aligner = EuclideanAlignmentFixed(reg=1e-5).fit(bandpass(X))
    views = make_views(X, aligner)
    del X

    # Same split as train_final_push.py
    train, val = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=42)

    print('Fitting CSP + SVM...')
    csp = CSPFixed(n_components=8, reg=1e-4).fit(views['aligned'][train], y[train])
    scaler = StandardScaler()
    features = scaler.fit_transform(csp.transform(views['aligned'][train]))
    svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42).fit(features, y[train])

    probs = ensemble_probs({k: v[val] for k, v in views.items()}, networks, csp, scaler, svm)
    print(f'Validation accuracy: {100 * accuracy_score(y[val], probs.argmax(1)):.2f}%')

    OUT_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT_DIR / 'submission.zip', 'w') as zf:
        for f in sorted((DATA_DIR / 'Evaluation').glob('X_eval_*.npy')):
            pid = f.stem.split('_')[-1]
            X_eval = np.load(f).astype(np.float32)
            preds = np.array(LABELS)[ensemble_probs(make_views(X_eval, aligner), networks, csp, scaler, svm).argmax(1)]
            out = OUT_DIR / f'y_pred_{pid}.npy'
            np.save(out, preds)
            zf.write(out, out.name)
            print(f'  Subject {pid}: {len(preds)} predictions')
    print(f'Saved {OUT_DIR / "submission.zip"}')


if __name__ == '__main__':
    main()
