"""
Ensemble Classifier for EEG Motor Imagery Classification

Combines multiple models and feature extraction methods:
- Deep learning models (EEGNet, CTNet, DeepConvNet)
- Traditional ML with CSP features (SVM, Random Forest, XGBoost)

Uses various ensemble strategies:
- Soft voting (probability averaging)
- Hard voting (majority voting)
- Stacking (meta-learner)
- Weighted averaging
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression


class DeepModelWrapper:
    """
    Wrapper for PyTorch models to provide sklearn-like interface.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_tensor)
            probs = F.softmax(logits, dim=1)
            return probs.cpu().numpy()
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get class predictions."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class EnsembleClassifier:
    """
    Ensemble classifier combining multiple models.
    
    Supports various voting strategies:
    - 'soft': Average predicted probabilities
    - 'hard': Majority voting on predicted classes
    - 'weighted': Weighted average of probabilities
    - 'stacking': Train meta-learner on base model predictions
    """
    
    def __init__(
        self,
        models: List[Tuple[str, Union[nn.Module, BaseEstimator]]],
        voting: str = 'soft',
        weights: Optional[List[float]] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            models: List of (name, model) tuples
            voting: Voting strategy ('soft', 'hard', 'weighted', 'stacking')
            weights: Model weights for weighted voting
            device: Device for PyTorch models
        """
        self.models = []
        self.model_names = []
        self.voting = voting
        self.device = device
        
        for name, model in models:
            self.model_names.append(name)
            if isinstance(model, nn.Module):
                self.models.append(DeepModelWrapper(model, device))
            else:
                self.models.append(model)
        
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)
            if len(w) != len(self.models):
                raise ValueError(
                    f"Length of weights ({len(w)}) must match number of models ({len(self.models)})"
                )
            if np.any(~np.isfinite(w)) or np.any(w < 0):
                raise ValueError("Ensemble weights must be finite and non-negative")
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                raise ValueError("Sum of ensemble weights must be strictly positive")
            self.weights = w / w_sum
        else:
            n = len(self.models)
            self.weights = np.full(n, 1.0 / n, dtype=np.float64) if n > 0 else np.array([], dtype=np.float64)
        
        self.meta_learner = None
        if voting == 'stacking':
            self.meta_learner = LogisticRegression(max_iter=1000)
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fit ensemble (only needed for stacking).
        
        For stacking, fits the meta-learner on base model predictions.
        """
        if self.voting == 'stacking':
            all_probs = []
            for model in self.models:
                probs = model.predict_proba(X)
                all_probs.append(probs)
            
            meta_features = np.hstack(all_probs)
            
            self.meta_learner.fit(meta_features, y)
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get ensemble probability predictions."""
        all_probs = []
        active_indices = []

        for idx, model in enumerate(self.models):
            try:
                probs = model.predict_proba(X)
                all_probs.append(probs)
                active_indices.append(idx)
            except Exception as e:
                print(f"Warning: Model prediction failed: {e}")
                continue

        if not all_probs:
            raise ValueError("All models failed to predict")

        all_probs = np.asarray(all_probs, dtype=np.float64)  # (n_active, n_samples, n_classes)

        if self.voting == 'soft':
            return np.mean(all_probs, axis=0)

        elif self.voting == 'weighted':
            # Weighted average using aligned, re-normalized active weights
            active_weights = self.weights[active_indices]
            w_sum = float(np.sum(active_weights))
            if w_sum <= 0.0:
                active_weights = np.full(len(active_indices), 1.0 / len(active_indices), dtype=np.float64)
            else:
                active_weights = active_weights / w_sum
            return np.tensordot(active_weights, all_probs, axes=([0], [0]))

        elif self.voting == 'stacking':
            if len(active_indices) != len(self.models):
                raise RuntimeError(
                    "Stacking needs every base model; the meta-learner was fitted on all of them"
                )
            # Meta-learner: (n_samples, n_active * n_classes)
            meta_features = all_probs.transpose(1, 0, 2).reshape(X.shape[0], -1)
            return self.meta_learner.predict_proba(meta_features)

        else:
            raise ValueError(f"Unknown voting method: {self.voting}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get ensemble class predictions."""
        if self.voting == 'hard':
            all_preds = []
            for model in self.models:
                preds = model.predict(X)
                all_preds.append(preds)
            
            all_preds = np.array(all_preds)  # (n_models, n_samples)
            
            from scipy import stats
            final_preds = stats.mode(all_preds, axis=0, keepdims=False)[0]
            return final_preds
        else:
            probs = self.predict_proba(X)
            return np.argmax(probs, axis=1)
    
    def get_model_scores(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, float]:
        """Get individual model accuracies."""
        from sklearn.metrics import accuracy_score
        
        scores = {}
        for name, model in zip(self.model_names, self.models):
            preds = model.predict(X)
            scores[name] = accuracy_score(y, preds)
        
        return scores


if __name__ == '__main__':
    print("Testing Ensemble Classifier...")
    
    from .eegnet import EEGNet
    from .ctnet import CTNet
    
    n_channels = 64
    n_timepoints = 656
    n_classes = 4
    
    model1 = EEGNet(n_channels, n_timepoints, n_classes)
    model2 = CTNet(n_channels, n_timepoints, n_classes)
    
    ensemble = EnsembleClassifier([
        ('eegnet', model1),
        ('ctnet', model2)
    ], voting='soft')
    
    X = np.random.randn(16, n_channels, n_timepoints).astype(np.float32)
    
    probs = ensemble.predict_proba(X)
    preds = ensemble.predict(X)
    
    print(f"Ensemble probs shape: {probs.shape}")
    print(f"Ensemble preds shape: {preds.shape}")
