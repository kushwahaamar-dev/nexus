#!/usr/bin/env python3
"""
Advanced Challenge Ensemble Training
=====================================
Multi-model ensemble for the Advanced Challenge (limb + execution type).

Target: 70%+ weighted accuracy (0.7 * limb_acc + 0.3 * exec_acc)
Training time: < 1 hour

Uses the same ensemble approach as primary challenge:
- 4 architectures × 2 seeds = 8 models
- CSP + SVM for both tasks
- Euclidean Alignment for cross-subject generalization
- Optimized ensemble weights
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from scipy import signal
from scipy.linalg import eigh, sqrtm, inv
import warnings
import time

warnings.filterwarnings('ignore')

# Add primary models to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "primary"))

from models.eegnet import EEGNet
from models.deepconv import ShallowConvNet
from models.advanced import ATCNet, MixNet

# ============================================
# EUCLIDEAN ALIGNMENT (Critical for cross-subject!)
# ============================================

class EuclideanAlignment:
    """Euclidean Alignment for cross-subject EEG transfer."""
    
    def __init__(self, reg=1e-4):
        self.reg = reg
        self.ref_matrix = None
    
    def fit(self, X):
        n_samples, n_channels, n_times = X.shape
        covs = []
        for i in range(n_samples):
            cov = np.cov(X[i])
            cov += self.reg * np.eye(n_channels)
            covs.append(cov)
        
        mean_cov = np.mean(covs, axis=0)
        
        try:
            # Eigendecomposition-based robust whitening
            eigvals, eigvecs = np.linalg.eigh(mean_cov)
            eigvals = np.clip(eigvals, self.reg, None)
            D_inv_sqrt = np.diag(1.0 / np.sqrt(eigvals))
            self.ref_matrix = eigvecs @ D_inv_sqrt @ eigvecs.T
        except:
            self.ref_matrix = np.eye(n_channels)
        
        return self
    
    def transform(self, X):
        n_samples = X.shape[0]
        X_aligned = np.zeros_like(X)
        for i in range(n_samples):
            X_aligned[i] = self.ref_matrix @ X[i]
        return X_aligned
    
    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ============================================
# CSP Implementation for Multi-class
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
# Multi-Task Models
# ============================================

class MultiTaskEEGNet(nn.Module):
    """EEGNet with two heads for limb and execution classification."""
    
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, 
                 F1=8, F2=16, D=2, dropout=0.5):
        super().__init__()
        
        # Shared backbone
        self.backbone = EEGNet(n_channels, n_timepoints, F2, F1, F2, D, dropout=dropout)
        
        # Get feature size
        self.backbone.classifier = nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        
        # Task-specific heads
        self.limb_head = nn.Linear(feat_size, n_limb)
        self.exec_head = nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


class MultiTaskShallowConvNet(nn.Module):
    """ShallowConvNet with two heads for limb and execution classification."""
    
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, dropout=0.5):
        super().__init__()
        
        # Shared backbone
        self.backbone = ShallowConvNet(n_channels, n_timepoints, 64, dropout=dropout)
        
        # Get feature size
        self.backbone.classifier = nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        
        # Task-specific heads
        self.limb_head = nn.Linear(feat_size, n_limb)
        self.exec_head = nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


class MultiTaskATCNet(nn.Module):
    """ATCNet with two heads for limb and execution classification."""
    
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, dropout=0.3):
        super().__init__()
        
        # Shared backbone (reduced for speed)
        self.backbone = ATCNet(n_channels, n_timepoints, 64, 
                               n_windows=3, tcn_depth=2, dropout=dropout)
        
        # Get feature size
        self.backbone.fc = nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        
        # Task-specific heads
        self.limb_head = nn.Linear(feat_size, n_limb)
        self.exec_head = nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


class MultiTaskMixNet(nn.Module):
    """MixNet with two heads for limb and execution classification."""
    
    def __init__(self, n_channels=64, n_timepoints=656, n_limb=4, n_exec=2, dropout=0.3):
        super().__init__()
        
        # Shared backbone
        self.backbone = MixNet(n_channels, n_timepoints, 64, dropout=dropout)
        
        # Get feature size
        self.backbone.fc = nn.Identity()
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_timepoints)
            feat_size = self.backbone(x).shape[-1]
        
        # Task-specific heads
        self.limb_head = nn.Linear(feat_size, n_limb)
        self.exec_head = nn.Linear(feat_size, n_exec)
    
    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        features = self.backbone(x)
        return self.limb_head(features), self.exec_head(features)


# ============================================
# Training Utilities
# ============================================

def augment_batch(X, y_limb, y_exec):
    """Data augmentation for EEG."""
    X_aug = X.clone()
    for i in range(X.shape[0]):
        if np.random.random() < 0.4:
            aug = np.random.randint(4)
            if aug == 0:  # Noise
                X_aug[i] += torch.randn_like(X_aug[i]) * 0.1
            elif aug == 1:  # Time shift
                X_aug[i] = torch.roll(X_aug[i], np.random.randint(-20, 20), dims=-1)
            elif aug == 2:  # Channel dropout
                ch = np.random.choice(64, np.random.randint(1, 4), replace=False)
                X_aug[i, ch, :] = 0
            elif aug == 3:  # Scale
                X_aug[i] *= np.random.uniform(0.85, 1.15)
    return X_aug, y_limb, y_exec


def train_model(model, train_loader, val_loader, device, epochs, name, lr=1e-3, seed=42):
    """Train a multi-task model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model.to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    best_score = 0
    patience_counter = 0
    ckpt_name = f"{name.lower().replace(' ', '_').replace('-', '_')}.pt"
    
    print(f"\n=== {name} (seed={seed}) ===")
    
    for epoch in range(epochs):
        model.train()
        for bx, by_limb, by_exec in train_loader:
            bx, by_limb, by_exec = augment_batch(bx, by_limb, by_exec)
            bx, by_limb, by_exec = bx.to(device), by_limb.to(device), by_exec.to(device)
            
            opt.zero_grad()
            limb_logits, exec_logits = model(bx)
            
            # Weighted loss: limb is more important
            loss = 0.7 * crit(limb_logits, by_limb) + 0.3 * crit(exec_logits, by_exec)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        
        scheduler.step()
        
        # Validation
        model.eval()
        limb_preds, limb_true = [], []
        exec_preds, exec_true = [], []
        
        with torch.no_grad():
            for bx, by_limb, by_exec in val_loader:
                bx = bx.to(device)
                limb_logits, exec_logits = model(bx)
                limb_preds.extend(limb_logits.argmax(1).cpu().numpy())
                exec_preds.extend(exec_logits.argmax(1).cpu().numpy())
                limb_true.extend(by_limb.numpy())
                exec_true.extend(by_exec.numpy())
        
        limb_acc = accuracy_score(limb_true, limb_preds)
        exec_acc = accuracy_score(exec_true, exec_preds)
        score = 0.7 * limb_acc + 0.3 * exec_acc
        
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), f"checkpoints/{ckpt_name}")
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}: limb={limb_acc:.3f} exec={exec_acc:.3f} score={score:.3f} (best={best_score:.3f})")
        
        if patience_counter >= 12:
            print(f"  Early stop at epoch {epoch+1}")
            break
    
    model.load_state_dict(torch.load(f"checkpoints/{ckpt_name}"))
    print(f"  BEST SCORE: {best_score:.4f}")
    return model, best_score


def main():
    print("=" * 60)
    print("  ADVANCED CHALLENGE ENSEMBLE TRAINING")
    print("  Target: 70%+ (0.7*limb + 0.3*exec)")
    print("=" * 60)
    
    start_time = time.time()
    
    np.random.seed(42)
    torch.manual_seed(42)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # ============================================
    # Load Challenge Data (with execution labels)
    # ============================================
    print("\nLoading challenge data...")
    
    # Use Challenge_Dataset for advanced challenge (has both limb AND execution_type)
    data_dir = Path("/Users/amar/Codes/Neurotrack/NEXUS/[Public] Dataset + Challenge Statement/Dataset/Challenge_Dataset/Training_Challenge")
    
    if not data_dir.exists():
        data_dir = Path("/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Challenge_Dataset/Training_Challenge")
    
    limb_map = {'left_hand': 0, 'right_hand': 1, 'both_hands': 2, 'both_feet': 3}
    exec_map = {'real': 0, 'imagined': 1}
    
    X_list, y_limb_list, y_exec_list = [], [], []
    
    # Challenge files have format X_train_challenge_A.npy and y_train_challenge_A.npy
    for x_file in sorted(data_dir.glob("X_train_challenge_*.npy")):
        pid = x_file.stem.replace("X_train_challenge_", "")
        X = np.load(x_file)
        y_raw = np.load(data_dir / f"y_train_challenge_{pid}.npy", allow_pickle=True)
        
        limb_labels = []
        exec_labels = []
        
        for l in y_raw:
            # Challenge dataset has structured records with limb and execution_type
            limb_labels.append(limb_map[str(l.limb)])
            exec_labels.append(exec_map[str(l.execution_type)])
        
        X_list.append(X)
        y_limb_list.append(np.array(limb_labels))
        y_exec_list.append(np.array(exec_labels))
    
    X_raw = np.concatenate(X_list).astype(np.float32)
    y_limb = np.concatenate(y_limb_list)
    y_exec = np.concatenate(y_exec_list)
    
    print(f"Data loaded: {X_raw.shape[0]} samples")
    print(f"Limb classes: {np.bincount(y_limb)}")
    print(f"Exec classes: {np.bincount(y_exec)}")
    
    # ============================================
    # Preprocessing
    # ============================================
    print("\nPreprocessing...")
    
    # Bandpass filter (4-40 Hz)
    b, a = signal.butter(4, [4, 40], btype='band', fs=160)
    X_filtered = signal.filtfilt(b, a, X_raw, axis=-1).astype(np.float32)
    
    # Euclidean Alignment
    print("Applying Euclidean Alignment...")
    ea = EuclideanAlignment(reg=1e-4)
    X_aligned = ea.fit_transform(X_filtered).astype(np.float32)
    
    # Normalization
    def normalize(X):
        return (X - X.mean(axis=2, keepdims=True)) / (X.std(axis=2, keepdims=True) + 1e-8)
    
    X_norm = normalize(X_aligned)
    
    # Split with stratification on combined labels
    strat_labels = y_limb * 10 + y_exec
    X_train, X_val, y_limb_train, y_limb_val, y_exec_train, y_exec_val = train_test_split(
        X_norm, y_limb, y_exec, test_size=0.15, stratify=strat_labels, random_state=42
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # DataLoaders
    train_ds = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_limb_train),
        torch.LongTensor(y_exec_train)
    )
    val_ds = TensorDataset(
        torch.FloatTensor(X_val),
        torch.LongTensor(y_limb_val),
        torch.LongTensor(y_exec_val)
    )
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64)
    
    Path("checkpoints").mkdir(exist_ok=True)
    
    # ============================================
    # Train Models (4 archs × 2 seeds = 8 models)
    # ============================================
    all_models = []
    results = {}
    
    model_configs = [
        (MultiTaskEEGNet, "EEGNet-MT", {}),
        (MultiTaskShallowConvNet, "ShallowConv-MT", {}),
        (MultiTaskATCNet, "ATCNet-MT", {}),
        (MultiTaskMixNet, "MixNet-MT", {}),
    ]
    
    for model_class, name, kwargs in model_configs:
        for seed in [42, 123]:
            model = model_class(n_channels=64, n_timepoints=656, **kwargs)
            model_name = f"{name}-s{seed}"
            trained_model, score = train_model(
                model, train_loader, val_loader, device,
                epochs=25, name=model_name, lr=1e-3, seed=seed
            )
            all_models.append((model_name, trained_model))
            results[model_name] = score
    
    # ============================================
    # CSP + SVM for both tasks
    # ============================================
    print("\n=== CSP + SVM ===")
    
    # Limb CSP + SVM
    csp_limb = CSPMultiClass(n_components=8, reg=1e-4)
    X_train_csp_limb = csp_limb.fit_transform(X_train, y_limb_train)
    X_val_csp_limb = csp_limb.transform(X_val)
    
    scaler_limb = StandardScaler()
    X_train_csp_limb_s = scaler_limb.fit_transform(X_train_csp_limb)
    X_val_csp_limb_s = scaler_limb.transform(X_val_csp_limb)
    
    svm_limb = SVC(kernel='rbf', C=10, probability=True)
    svm_limb.fit(X_train_csp_limb_s, y_limb_train)
    limb_acc_csp = accuracy_score(y_limb_val, svm_limb.predict(X_val_csp_limb_s))
    print(f"  CSP+SVM Limb: {limb_acc_csp:.4f}")
    
    # Exec CSP + SVM (binary)
    csp_exec = CSPMultiClass(n_components=6, reg=1e-4)
    X_train_csp_exec = csp_exec.fit_transform(X_train, y_exec_train)
    X_val_csp_exec = csp_exec.transform(X_val)
    
    scaler_exec = StandardScaler()
    X_train_csp_exec_s = scaler_exec.fit_transform(X_train_csp_exec)
    X_val_csp_exec_s = scaler_exec.transform(X_val_csp_exec)
    
    svm_exec = SVC(kernel='rbf', C=10, probability=True)
    svm_exec.fit(X_train_csp_exec_s, y_exec_train)
    exec_acc_csp = accuracy_score(y_exec_val, svm_exec.predict(X_val_csp_exec_s))
    print(f"  CSP+SVM Exec: {exec_acc_csp:.4f}")
    
    csp_score = 0.7 * limb_acc_csp + 0.3 * exec_acc_csp
    print(f"  CSP+SVM Combined: {csp_score:.4f}")
    results['CSP+SVM'] = csp_score
    
    # ============================================
    # Ensemble Optimization
    # ============================================
    print("\n=== Optimizing Ensemble ===")
    
    # Collect predictions from all models
    limb_probs_list = []
    exec_probs_list = []
    model_names = []
    
    X_val_t = torch.FloatTensor(X_val).to(device)
    
    for name, model in all_models:
        model.eval()
        with torch.no_grad():
            limb_logits, exec_logits = model(X_val_t)
            limb_probs = torch.softmax(limb_logits, dim=1).cpu().numpy()
            exec_probs = torch.softmax(exec_logits, dim=1).cpu().numpy()
        limb_probs_list.append(limb_probs)
        exec_probs_list.append(exec_probs)
        model_names.append(name)
    
    # Add CSP predictions
    limb_probs_list.append(svm_limb.predict_proba(X_val_csp_limb_s))
    exec_probs_list.append(svm_exec.predict_proba(X_val_csp_exec_s))
    model_names.append('CSP+SVM')
    
    # Grid search for best weights
    n_models = len(model_names)
    best_score = 0
    best_weights = np.ones(n_models) / n_models
    
    for _ in range(1000):
        weights = np.random.dirichlet(np.ones(n_models) * 2)
        
        limb_ensemble = sum(w * p for w, p in zip(weights, limb_probs_list))
        exec_ensemble = sum(w * p for w, p in zip(weights, exec_probs_list))
        
        limb_preds = np.argmax(limb_ensemble, axis=1)
        exec_preds = np.argmax(exec_ensemble, axis=1)
        
        limb_acc = accuracy_score(y_limb_val, limb_preds)
        exec_acc = accuracy_score(y_exec_val, exec_preds)
        score = 0.7 * limb_acc + 0.3 * exec_acc
        
        if score > best_score:
            best_score = score
            best_weights = weights
    
    print(f"\nBest ensemble weights:")
    for name, w in zip(model_names, best_weights):
        if w > 0.03:
            print(f"  {name}: {w:.3f}")
    
    # Final ensemble predictions
    limb_ensemble = sum(w * p for w, p in zip(best_weights, limb_probs_list))
    exec_ensemble = sum(w * p for w, p in zip(best_weights, exec_probs_list))
    
    limb_preds_final = np.argmax(limb_ensemble, axis=1)
    exec_preds_final = np.argmax(exec_ensemble, axis=1)
    
    final_limb_acc = accuracy_score(y_limb_val, limb_preds_final)
    final_exec_acc = accuracy_score(y_exec_val, exec_preds_final)
    final_score = 0.7 * final_limb_acc + 0.3 * final_exec_acc
    
    results['ENSEMBLE'] = final_score
    
    # ============================================
    # Save ensemble config
    # ============================================
    ensemble_config = {
        'weights': dict(zip(model_names, best_weights.tolist())),
        'limb_acc': final_limb_acc,
        'exec_acc': final_exec_acc,
        'combined_score': final_score
    }
    
    np.save('checkpoints/adv_ensemble_config.npy', ensemble_config, allow_pickle=True)
    
    # Save CSP and scalers
    np.save('checkpoints/csp_limb.npy', {'csp': csp_limb, 'scaler': scaler_limb, 'svm': svm_limb}, allow_pickle=True)
    np.save('checkpoints/csp_exec.npy', {'csp': csp_exec, 'scaler': scaler_exec, 'svm': svm_exec}, allow_pickle=True)
    np.save('checkpoints/ea_matrix.npy', ea.ref_matrix)
    
    # ============================================
    # Results
    # ============================================
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("  FINAL RESULTS")
    print("=" * 60)
    
    for name, score in sorted(results.items(), key=lambda x: -x[1]):
        marker = " ★ BEST" if score == max(results.values()) else ""
        print(f"  {name:25s}: {100*score:.2f}%{marker}")
    
    print(f"\n  {'='*40}")
    print(f"  ENSEMBLE ACCURACY")
    print(f"  Limb:     {100*final_limb_acc:.2f}%")
    print(f"  Exec:     {100*final_exec_acc:.2f}%")
    print(f"  Combined: {100*final_score:.2f}%")
    print(f"  {'='*40}")
    
    print(f"\n  Training time: {elapsed/60:.1f} minutes")
    
    if final_score >= 0.70:
        print("\n  TARGET ACHIEVED: 70%+!")
    elif final_score >= 0.65:
        print("\n  Good progress: 65%+")
    
    print("\n" + "=" * 60)
    print("  Next: run generate_advanced_predictions.py")
    print("=" * 60)


if __name__ == '__main__':
    main()
