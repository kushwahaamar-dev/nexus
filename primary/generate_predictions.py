#!/usr/bin/env python3
"""
Generate final predictions using the 76.66% ensemble.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from scipy import signal
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh
import zipfile
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from models.eegnet import EEGNet, EEGNetAttention
from models.deepconv import ShallowConvNet
from models.ctnet import CTNet
from models.advanced import ATCNet, EEGConformer, STGNN, MixNet

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Device: {device}")

# Best ensemble weights from training
ENSEMBLE_WEIGHTS = {
    'eegnet': 0.06,
    'eegnet_attention': 0.09,
    'ctnet': 0.12,
    'atcnet': 0.05,
    'stgnn_ea': 0.05,
    'mixnet_ea': 0.10,
    'shallowconvnet_ea': 0.17,
    'eegconformer_ea': 0.13,
    'csp_svm': 0.19,
}

# ============================================
# CSP Implementation (same as training)
# ============================================

class CSPFixed:
    def __init__(self, n_components=6, reg=1e-4):
        self.n_components = n_components
        self.reg = reg
        self.filters = {}
    
    def fit(self, X, y):
        classes = np.unique(y)
        n_channels = X.shape[1]
        
        for i, c1 in enumerate(classes):
            for c2 in classes[i+1:]:
                X1 = X[y == c1]
                X2 = X[y == c2]
                
                def avg_cov(data):
                    covs = []
                    for trial in data:
                        cov = np.cov(trial) + self.reg * np.eye(n_channels)
                        covs.append(cov / np.trace(cov))
                    return np.mean(covs, axis=0)
                
                C1 = avg_cov(X1)
                C2 = avg_cov(X2)
                
                try:
                    eigenvalues, eigenvectors = eigh(C1, C1 + C2)
                    idx = np.argsort(eigenvalues)
                    idx_sel = np.concatenate([idx[:self.n_components//2], idx[-self.n_components//2:]])
                    self.filters[(c1, c2)] = eigenvectors[:, idx_sel].T
                except:
                    self.filters[(c1, c2)] = np.eye(n_channels)[:self.n_components]
        
        return self
    
    def transform(self, X):
        features = []
        for W in self.filters.values():
            X_filtered = np.array([W @ x for x in X])
            var = np.var(X_filtered, axis=2)
            var = np.clip(var, 1e-10, None)
            features.append(np.log(var))
        return np.hstack(features)
    
    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def main():
    print("=" * 60)
    print("  GENERATING PREDICTIONS (76.66% Ensemble)")
    print("=" * 60)
    
    # Load training data for CSP fitting and normalization
    print("\nLoading training data...")
    data_dir = Path('/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Training')
    label_map = {'left_hand': 0, 'right_hand': 1, 'both_hands': 2, 'both_feet': 3}
    label_map_inv = {0: 'left_hand', 1: 'right_hand', 2: 'both_hands', 3: 'both_feet'}
    
    X_list, y_list = [], []
    for x_file in sorted(data_dir.glob("X_train_*.npy"), key=lambda x: int(x.stem.split('_')[-1])):
        pid = x_file.stem.split('_')[-1]
        X = np.load(x_file)
        y_raw = np.load(data_dir / f"y_train_{pid}.npy", allow_pickle=True)
        y = [label_map[str(l[0]) if hasattr(l, '__getitem__') else str(l.limb)] for l in y_raw]
        X_list.append(X)
        y_list.append(y)
    
    X_train = np.concatenate(X_list).astype(np.float32)
    y_train = np.concatenate(y_list)
    
    # Bandpass filter
    b, a = signal.butter(4, [4, 40], btype='band', fs=160)
    X_train_filtered = signal.filtfilt(b, a, X_train, axis=-1).astype(np.float32)
    
    # Normalization stats
    X_mean = X_train_filtered.mean(axis=(0, 2), keepdims=True)
    X_std = X_train_filtered.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train_norm = (X_train_filtered - X_mean) / X_std
    
    # Train CSP + SVM
    print("Training CSP + SVM...")
    csp = CSPFixed(n_components=6)
    csp_features = csp.fit_transform(X_train_norm, y_train)
    
    clf_svm = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', C=1.0, probability=True))
    ])
    clf_svm.fit(csp_features, y_train)
    print("  CSP + SVM trained")
    
    # Load neural network models
    ckpt_dir = Path('/Users/amar/Codes/Neurotrack/NEXUS/primary/checkpoints')
    
    model_configs = [
        (EEGNet, 'eegnet', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
        (EEGNetAttention, 'eegnet_attention', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
        (CTNet, 'ctnet', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
        (ATCNet, 'atcnet', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
        (STGNN, 'stgnn_ea', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
        (MixNet, 'mixnet_ea', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
        (ShallowConvNet, 'shallowconvnet_ea', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
        (EEGConformer, 'eegconformer_ea', {'n_channels': 64, 'n_samples': 656, 'n_classes': 4}),
    ]
    
    loaded_models = {}
    for model_class, name, kwargs in model_configs:
        ckpt_path = ckpt_dir / f'{name}_best.pt'
        if ckpt_path.exists() and name in ENSEMBLE_WEIGHTS:
            try:
                model = model_class(**kwargs).to(device)
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
                model.eval()
                loaded_models[name] = model
                print(f"  Loaded: {name} (weight: {ENSEMBLE_WEIGHTS[name]:.2f})")
            except Exception as e:
                print(f"  Failed to load {name}: {e}")
    
    # Generate predictions for evaluation subjects
    print("\nGenerating predictions...")
    eval_dir = Path('/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Evaluation')
    pred_dir = Path('/Users/amar/Codes/Neurotrack/NEXUS/primary/predictions')
    pred_dir.mkdir(exist_ok=True)
    
    total_predictions = 0
    
    for x_file in sorted(eval_dir.glob("X_eval_*.npy")):
        pid = x_file.stem.split('_')[-1]
        
        # Load and preprocess
        X_eval = np.load(x_file).astype(np.float32)
        X_eval_filtered = signal.filtfilt(b, a, X_eval, axis=-1).astype(np.float32)
        X_eval_norm = (X_eval_filtered - X_mean) / X_std
        
        n_samples = X_eval.shape[0]
        ensemble_probs = np.zeros((n_samples, 4))
        total_weight = 0
        
        # CSP + SVM predictions
        if 'csp_svm' in ENSEMBLE_WEIGHTS:
            csp_features_eval = csp.transform(X_eval_norm)
            csp_probs = clf_svm.predict_proba(csp_features_eval)
            ensemble_probs += ENSEMBLE_WEIGHTS['csp_svm'] * csp_probs
            total_weight += ENSEMBLE_WEIGHTS['csp_svm']
        
        # Neural network predictions
        X_t = torch.tensor(X_eval_norm, dtype=torch.float32).unsqueeze(1).to(device)
        
        with torch.no_grad():
            for name, model in loaded_models.items():
                if name in ENSEMBLE_WEIGHTS:
                    out = model(X_t)
                    probs = F.softmax(out, dim=1).cpu().numpy()
                    ensemble_probs += ENSEMBLE_WEIGHTS[name] * probs
                    total_weight += ENSEMBLE_WEIGHTS[name]
        
        # Normalize by total weight
        if total_weight > 0:
            ensemble_probs /= total_weight
        
        # Get predictions
        preds = np.argmax(ensemble_probs, axis=1)
        preds_str = np.array([label_map_inv[p] for p in preds])
        
        # Save
        np.save(pred_dir / f'y_pred_{pid}.npy', preds_str)
        total_predictions += n_samples
        print(f"  Subject {pid}: {n_samples} predictions")
    
    # Create submission zip
    zip_path = pred_dir / 'submission.zip'
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for f in sorted(pred_dir.glob('y_pred_*.npy')):
            zf.write(f, f.name)
    
    print(f"\n{'='*60}")
    print(f"  PREDICTIONS COMPLETE!")
    print(f"  Total predictions: {total_predictions}")
    print(f"  Submission: {zip_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
