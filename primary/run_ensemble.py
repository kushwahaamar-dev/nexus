#!/usr/bin/env python3
"""
Quick Ensemble Runner - Uses all available checkpoints
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy import signal
import sys

sys.path.insert(0, str(Path(__file__).parent))

from models.eegnet import EEGNet, EEGNetAttention
from models.deepconv import ShallowConvNet
from models.ctnet import CTNet
from models.advanced import ATCNet, EEGConformer, STGNN, MixNet

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Device: {device}")

# Load data
print("\nLoading data...")
data_dir = Path('/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Training')
label_map = {'left_hand': 0, 'right_hand': 1, 'both_hands': 2, 'both_feet': 3}

X_list, y_list = [], []
for x_file in sorted(data_dir.glob("X_train_*.npy"), key=lambda x: int(x.stem.split('_')[-1])):
    pid = x_file.stem.split('_')[-1]
    X = np.load(x_file)
    y_raw = np.load(data_dir / f"y_train_{pid}.npy", allow_pickle=True)
    y = [label_map[str(l[0]) if hasattr(l, '__getitem__') else str(l.limb)] for l in y_raw]
    X_list.append(X)
    y_list.append(y)

X_all = np.concatenate(X_list).astype(np.float32)
y_all = np.concatenate(y_list)

# Bandpass filter
print("Applying bandpass filter...")
b, a = signal.butter(4, [4, 40], btype='band', fs=160)
X_filtered = signal.filtfilt(b, a, X_all, axis=-1).astype(np.float32)

# Normalize
X_norm = (X_filtered - X_filtered.mean(axis=2, keepdims=True)) / (X_filtered.std(axis=2, keepdims=True) + 1e-8)

# Split
X_train, X_val, y_train, y_val = train_test_split(
    X_norm, y_all, test_size=0.15, random_state=42, stratify=y_all
)

val_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), 
    batch_size=64
)

print(f"Validation set: {len(y_val)} samples")

# ============================================
# LOAD ALL MODELS
# ============================================

ckpt_dir = Path('/Users/amar/Codes/Neurotrack/NEXUS/primary/checkpoints')

# Map checkpoint files to model classes
checkpoint_map = {
    'eegnet.pt': (EEGNet, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'eegnet_attention.pt': (EEGNetAttention, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'shallowconvnet.pt': (ShallowConvNet, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'ctnet.pt': (CTNet, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'atcnet_opt.pt': (ATCNet, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'eegconformer_opt.pt': (EEGConformer, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'stgnn_v2.pt': (STGNN, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'mixnet_v2.pt': (MixNet, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'shallowconvnet_ea_v2.pt': (ShallowConvNet, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'stgnn_ea_v2.pt': (STGNN, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'mixnet_ea_v2.pt': (MixNet, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
    'eegconformer_ea_v2.pt': (EEGConformer, {'n_channels': 64, 'n_timepoints': 656, 'n_classes': 4}),
}

print("\n=== Loading Models ===")

loaded_models = []
all_probs = []

for ckpt_file, (model_class, kwargs) in checkpoint_map.items():
    ckpt_path = ckpt_dir / ckpt_file
    if not ckpt_path.exists():
        continue
    
    try:
        model = model_class(**kwargs).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()
        
        probs_list = []
        preds_list = []
        labels_list = []
        
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                out = model(xb)
                probs = torch.softmax(out, dim=1)
                probs_list.append(probs.cpu().numpy())
                preds_list.extend(out.argmax(1).cpu().numpy())
                labels_list.extend(yb.numpy())
        
        probs_arr = np.concatenate(probs_list, axis=0)
        acc = accuracy_score(labels_list, preds_list) * 100
        
        print(f"  {ckpt_file}: {acc:.2f}%")
        loaded_models.append((ckpt_file.replace('.pt', ''), model, acc, probs_arr))
        all_probs.append(probs_arr)
        
    except Exception as e:
        print(f"  Error loading {ckpt_file}: {e}")

print(f"\n✓ Loaded {len(loaded_models)} models")

if len(loaded_models) == 0:
    print("No models loaded!")
    exit(1)

# ============================================
# ENSEMBLE OPTIMIZATION
# ============================================

print("\n=== Ensemble Optimization ===")

n_models = len(all_probs)
y_true = y_val

# Uniform weights
uniform_probs = np.mean(all_probs, axis=0)
uniform_preds = np.argmax(uniform_probs, axis=1)
uniform_acc = accuracy_score(y_true, uniform_preds) * 100
print(f"Uniform ensemble: {uniform_acc:.2f}%")

# Optimize with Dirichlet sampling
best_acc = uniform_acc
best_weights = np.ones(n_models) / n_models

print("Optimizing weights (2000 trials)...")
for trial in range(2000):
    weights = np.random.dirichlet(np.ones(n_models) * 0.5)
    
    weighted_probs = np.zeros_like(all_probs[0])
    for w, p in zip(weights, all_probs):
        weighted_probs += w * p
    
    preds = np.argmax(weighted_probs, axis=1)
    acc = accuracy_score(y_true, preds) * 100
    
    if acc > best_acc:
        best_acc = acc
        best_weights = weights
        print(f"  Trial {trial}: {acc:.2f}%")

print(f"\n{'='*50}")
print(f"  BEST ENSEMBLE ACCURACY: {best_acc:.2f}%")
print(f"{'='*50}")

# Show weights
print("\nOptimal weights:")
for (name, _, _, _), w in zip(loaded_models, best_weights):
    if w > 0.01:
        print(f"  {name}: {w:.3f}")

# ============================================
# GENERATE PREDICTIONS
# ============================================

print("\n=== Generating Predictions ===")

eval_dir = Path('/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Evaluation')
pred_dir = Path('/Users/amar/Codes/Neurotrack/NEXUS/primary/predictions')
pred_dir.mkdir(exist_ok=True)

label_map_inv = {0: 'left_hand', 1: 'right_hand', 2: 'both_hands', 3: 'both_feet'}

for x_file in sorted(eval_dir.glob("X_eval_*.npy")):
    pid = x_file.stem.split('_')[-1]
    
    # Load and preprocess
    X_eval = np.load(x_file).astype(np.float32)
    X_eval = signal.filtfilt(b, a, X_eval, axis=-1).astype(np.float32)
    X_eval = (X_eval - X_eval.mean(axis=2, keepdims=True)) / (X_eval.std(axis=2, keepdims=True) + 1e-8)
    
    X_t = torch.FloatTensor(X_eval).to(device)
    
    # Get predictions from each loaded model
    eval_probs = []
    for name, model, _, _ in loaded_models:
        with torch.no_grad():
            out = model(X_t)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            eval_probs.append(probs)
    
    # Weighted ensemble
    final_probs = np.zeros((X_eval.shape[0], 4))
    for w, p in zip(best_weights, eval_probs):
        final_probs += w * p
    
    preds = np.argmax(final_probs, axis=1)
    preds_str = np.array([label_map_inv[p] for p in preds])
    
    np.save(pred_dir / f'y_pred_{pid}.npy', preds_str)
    print(f"  Subject {pid}: {len(preds)} predictions")

# Create submission zip
import zipfile
zip_path = pred_dir.parent / 'submission.zip'
with zipfile.ZipFile(zip_path, 'w') as zf:
    for f in pred_dir.glob('y_pred_*.npy'):
        zf.write(f, f.name)

print(f"\n✓ Submission saved: {zip_path}")
print(f"\n{'='*60}")
print(f"  FINAL ENSEMBLE ACCURACY: {best_acc:.2f}%")
print(f"{'='*60}")
