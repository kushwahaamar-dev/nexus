#!/usr/bin/env python3
"""
Generate Advanced Challenge Predictions
========================================
Uses the trained multi-task ensemble to generate predictions
for both limb type AND execution type.

Output format: y_pred_{pid}.npy with shape (n_samples, 2)
  - Column 0: limb type (left_hand, right_hand, both_hands, both_feet)
  - Column 1: execution type (real, imagined)
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from scipy import signal
import zipfile
import sys
import warnings

warnings.filterwarnings('ignore')

from scipy.linalg import eigh

# Add primary models to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "primary"))

from models.eegnet import EEGNet
from models.deepconv import ShallowConvNet
from models.advanced import ATCNet, MixNet


# ============================================
# CSP Implementation (must match training)
# ============================================

class CSPMultiClass:
    """CSP for multi-class classification with proper regularization."""
    
    def __init__(self, n_components=6, reg=1e-4):
        self.n_components = n_components
        self.reg = reg
        self.filters = {}
    
    def fit(self, X, y):
        classes = np.unique(y)
        n_channels = X.shape[1]
        
        for i, c1 in enumerate(classes):
            for c2 in classes[i+1:]:
                X1, X2 = X[y == c1], X[y == c2]
                
                def avg_cov(data):
                    covs = []
                    for trial in data:
                        cov = np.cov(trial) + self.reg * np.eye(n_channels)
                        covs.append(cov / np.trace(cov))
                    return np.mean(covs, axis=0)
                
                C1 = avg_cov(X1)
                C2 = avg_cov(X2)
                
                try:
                    eigvals, eigvecs = eigh(C1, C1 + C2)
                    idx = np.argsort(eigvals)
                    n = self.n_components // 2
                    selected = np.concatenate([idx[:n], idx[-n:]])
                    self.filters[(c1, c2)] = eigvecs[:, selected].T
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

# ============================================
# Multi-Task Models (same as training)
# ============================================

class MultiTaskEEGNet(torch.nn.Module):
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, 
                 F1=8, F2=16, D=2, dropout=0.5):
        super().__init__()
        self.backbone = EEGNet(n_channels, n_timepoints, F2, F1, F2, D, dropout=dropout)
        self.backbone.classifier = torch.nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        self.limb_head = torch.nn.Linear(feat_size, n_limb)
        self.exec_head = torch.nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


class MultiTaskShallowConvNet(torch.nn.Module):
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, dropout=0.5):
        super().__init__()
        self.backbone = ShallowConvNet(n_channels, n_timepoints, 64, dropout=dropout)
        self.backbone.classifier = torch.nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        self.limb_head = torch.nn.Linear(feat_size, n_limb)
        self.exec_head = torch.nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


class MultiTaskATCNet(torch.nn.Module):
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, dropout=0.3):
        super().__init__()
        self.backbone = ATCNet(n_channels, n_timepoints, 64, 
                               n_windows=3, tcn_depth=2, dropout=dropout)
        self.backbone.fc = torch.nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        self.limb_head = torch.nn.Linear(feat_size, n_limb)
        self.exec_head = torch.nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


class MultiTaskMixNet(torch.nn.Module):
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, dropout=0.3):
        super().__init__()
        self.backbone = MixNet(n_channels, n_timepoints, 64, dropout=dropout)
        self.backbone.fc = torch.nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        self.limb_head = torch.nn.Linear(feat_size, n_limb)
        self.exec_head = torch.nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


def main():
    print("=" * 60)
    print("  GENERATING ADVANCED CHALLENGE PREDICTIONS")
    print("=" * 60)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Paths - Use Challenge_Dataset for advanced challenge
    ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
    eval_dir = Path("/Users/amar/Codes/Neurotrack/NEXUS/[Public] Dataset + Challenge Statement/Dataset/Challenge_Dataset/Evaluation_Challenge")
    
    if not eval_dir.exists():
        eval_dir = Path("/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Challenge_Dataset/Evaluation_Challenge")
    
    train_dir = Path("/Users/amar/Codes/Neurotrack/NEXUS/[Public] Dataset + Challenge Statement/Dataset/Challenge_Dataset/Training_Challenge")
    if not train_dir.exists():
        train_dir = Path("/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Challenge_Dataset/Training_Challenge")
    
    pred_dir = Path(__file__).resolve().parent / "predictions"
    pred_dir.mkdir(exist_ok=True)
    
    # Label mappings
    limb_map_inv = {0: 'left_hand', 1: 'right_hand', 2: 'both_hands', 3: 'both_feet'}
    exec_map_inv = {0: 'real', 1: 'imagined'}
    
    # ============================================
    # Load training data for preprocessing reference
    # ============================================
    print("\nLoading training data for reference...")
    X_train_list = []
    for x_file in sorted(train_dir.glob("X_train_challenge_*.npy")):
        X_train_list.append(np.load(x_file))
    X_train = np.concatenate(X_train_list).astype(np.float32)
    
    # Filter
    b, a = signal.butter(4, [4, 40], btype='band', fs=160)
    X_train_f = signal.filtfilt(b, a, X_train, axis=-1).astype(np.float32)
    
    # Load EA matrix
    ea_matrix = np.load(ckpt_dir / "ea_matrix.npy")
    
    # Apply EA to training to get normalization stats
    X_train_ea = np.array([ea_matrix @ x for x in X_train_f])
    
    # ============================================
    # Load ensemble config
    # ============================================
    ensemble_config = np.load(ckpt_dir / "adv_ensemble_config.npy", allow_pickle=True).item()
    weights = ensemble_config['weights']
    print(f"Loaded ensemble config: score={ensemble_config['combined_score']:.4f}")
    
    # ============================================
    # Load models
    # ============================================
    print("\nLoading models...")
    
    model_configs = [
        (MultiTaskEEGNet, "eegnet_mt_s42"),
        (MultiTaskEEGNet, "eegnet_mt_s123"),
        (MultiTaskShallowConvNet, "shallowconv_mt_s42"),
        (MultiTaskShallowConvNet, "shallowconv_mt_s123"),
        (MultiTaskATCNet, "atcnet_mt_s42"),
        (MultiTaskATCNet, "atcnet_mt_s123"),
        (MultiTaskMixNet, "mixnet_mt_s42"),
        (MultiTaskMixNet, "mixnet_mt_s123"),
    ]
    
    loaded_models = {}
    for model_class, ckpt_name in model_configs:
        ckpt_path = ckpt_dir / f"{ckpt_name}.pt"
        weight_key = ckpt_name.replace('_', '-').replace('s42', 's42').replace('s123', 's123')
        
        # Find matching weight key
        matching_key = None
        for k in weights.keys():
            if k.lower().replace('-', '_') == ckpt_name.lower():
                matching_key = k
                break
        
        if ckpt_path.exists():
            try:
                model = model_class(n_channels=64, n_timepoints=656).to(device)
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
                model.eval()
                loaded_models[ckpt_name] = (model, weights.get(matching_key, 1.0/len(model_configs)))
                print(f"  Loaded: {ckpt_name}")
            except Exception as e:
                print(f"  Failed to load {ckpt_name}: {e}")
    
    # ============================================
    # Load CSP models
    # ============================================
    csp_limb_data = np.load(ckpt_dir / "csp_limb.npy", allow_pickle=True).item()
    csp_exec_data = np.load(ckpt_dir / "csp_exec.npy", allow_pickle=True).item()
    
    csp_limb = csp_limb_data['csp']
    scaler_limb = csp_limb_data['scaler']
    svm_limb = csp_limb_data['svm']
    
    csp_exec = csp_exec_data['csp']
    scaler_exec = csp_exec_data['scaler']
    svm_exec = csp_exec_data['svm']
    
    csp_weight = weights.get('CSP+SVM', 0.15)
    print(f"  Loaded CSP+SVM (weight={csp_weight:.3f})")
    
    # ============================================
    # Generate predictions for evaluation data
    # ============================================
    print("\nGenerating predictions...")
    
    total_preds = 0
    
    for x_file in sorted(eval_dir.glob("X_eval_challenge_*.npy")):
        pid = x_file.stem.replace("X_eval_challenge_", "")
        
        # Load and preprocess
        X_eval = np.load(x_file).astype(np.float32)
        X_eval_f = signal.filtfilt(b, a, X_eval, axis=-1).astype(np.float32)
        X_eval_ea = np.array([ea_matrix @ x for x in X_eval_f])
        
        # Normalize
        X_eval_norm = (X_eval_ea - X_eval_ea.mean(axis=2, keepdims=True)) / (X_eval_ea.std(axis=2, keepdims=True) + 1e-8)
        
        n_samples = X_eval.shape[0]
        limb_probs = np.zeros((n_samples, 4))
        exec_probs = np.zeros((n_samples, 2))
        total_weight = 0.0
        
        # Neural network predictions
        X_t = torch.FloatTensor(X_eval_norm).to(device)
        
        with torch.no_grad():
            for name, (model, weight) in loaded_models.items():
                limb_logits, exec_logits = model(X_t)
                limb_probs += weight * F.softmax(limb_logits, dim=1).cpu().numpy()
                exec_probs += weight * F.softmax(exec_logits, dim=1).cpu().numpy()
                total_weight += weight
        
        # CSP predictions
        X_csp_limb = scaler_limb.transform(csp_limb.transform(X_eval_norm))
        X_csp_exec = scaler_exec.transform(csp_exec.transform(X_eval_norm))
        
        limb_probs += csp_weight * svm_limb.predict_proba(X_csp_limb)
        exec_probs += csp_weight * svm_exec.predict_proba(X_csp_exec)
        total_weight += csp_weight
        
        # Normalize
        limb_probs /= total_weight
        exec_probs /= total_weight
        
        # Get predictions
        limb_preds = np.argmax(limb_probs, axis=1)
        exec_preds = np.argmax(exec_probs, axis=1)
        
        # Convert to string labels and combine
        preds_combined = np.array([
            [limb_map_inv[l], exec_map_inv[e]] 
            for l, e in zip(limb_preds, exec_preds)
        ])
        
        # Save predictions (format: y_pred_challenge_A.npy with N x 2)
        np.save(pred_dir / f"y_pred_challenge_{pid}.npy", preds_combined)
        total_preds += n_samples
        print(f"  Subject {pid}: {n_samples} predictions")
    
    # ============================================
    # Create submission zip
    # ============================================
    zip_path = pred_dir / "submission_challenge.zip"
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for f in sorted(pred_dir.glob("y_pred_challenge_*.npy")):
            zf.write(f, f.name)
    
    print(f"\n{'='*60}")
    print(f"  ADVANCED PREDICTIONS COMPLETE!")
    print(f"  Total predictions: {total_preds}")
    print(f"  Submission: {zip_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
