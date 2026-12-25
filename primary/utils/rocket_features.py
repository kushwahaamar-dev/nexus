"""
ROCKET/MiniRocket Feature Extraction for EEG Classification

This module provides a custom implementation that works with our EEG data format.

Reference:
Dempster et al., "MiniRocket: A Very Fast (Almost) Deterministic Transform 
for Time Series Classification" (2021)
"""

import numpy as np
from typing import Tuple, Optional
from sklearn.base import BaseEstimator, TransformerMixin


def apply_kernel(
    x: np.ndarray,
    weights: np.ndarray,
    dilation: int,
    bias: float
) -> Tuple[float, float]:
    """
    Apply a single kernel and compute PPV (proportion of positive values).
    
    Args:
        x: Input time series (1D)
        weights: Kernel weights
        dilation: Dilation factor
        bias: Bias term
        
    Returns:
        ppv: Proportion of positive values
        max_val: Maximum value
    """
    kernel_length = len(weights)
    output_length = len(x) - (kernel_length - 1) * dilation

    if output_length <= 0:
        return 0.0, 0.0

    output = np.full(output_length, bias, dtype=np.float64)
    for j in range(kernel_length):
        w_j = weights[j]
        if w_j != 0.0:
            output += w_j * x[j * dilation : j * dilation + output_length]

    return float(np.mean(output > 0)), float(np.max(output))


def _apply_kernel_batch(
    X: np.ndarray,
    weights: np.ndarray,
    dilation: int,
    bias: float,
    compute_max: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Vectorized dilated 1D convolution across (n_samples, n_channels, n_timepoints)."""
    kernel_length = len(weights)
    output_length = X.shape[-1] - (kernel_length - 1) * dilation
    if output_length <= 0:
        zeros = np.zeros(X.shape[:2], dtype=np.float64)
        return zeros, (zeros if compute_max else None)

    output = np.full((X.shape[0], X.shape[1], output_length), bias, dtype=np.float64)
    for j in range(kernel_length):
        w_j = weights[j]
        if w_j != 0.0:
            output += w_j * X[:, :, j * dilation : j * dilation + output_length]

    ppv = np.mean(output > 0, axis=-1)
    max_val = np.max(output, axis=-1) if compute_max else None
    return ppv, max_val


class MiniRocketTransformer(BaseEstimator, TransformerMixin):
    """
    MiniRocket: Faster deterministic variant of ROCKET.
    
    Uses a fixed set of kernels with only PPV features.
    Achieves similar accuracy to ROCKET but much faster.
    """
    
    def __init__(
        self,
        num_kernels: int = 10000,
        random_state: int = 42
    ):
        self.num_kernels = num_kernels
        self.random_state = random_state
        self.kernels_ = None
        self.indices_ = None
    
    def _generate_kernels(self, n_timepoints: int):
        """Generate deterministic kernels for MiniRocket."""
        np.random.seed(self.random_state)
        
        # Fixed kernel length of 9 (most important for EEG)
        kernel_length = 9
        
        # Pre-defined weights (84 combinations)
        base_weights = []
        for i in range(7):
            w = np.zeros(kernel_length)
            indices = np.random.choice(kernel_length, 3, replace=False)
            w[indices] = np.array([-1, 2, -1])
            w = w - w.mean()
            base_weights.append(w)
        
        # Repeat to get num_kernels
        n_base = len(base_weights)
        weights = [base_weights[i % n_base].copy() for i in range(self.num_kernels)]
        
        # Varying dilations
        max_dilation = (n_timepoints - 1) // (kernel_length - 1)
        dilations = np.zeros(self.num_kernels, dtype=np.int32)
        for i in range(self.num_kernels):
            dilations[i] = 1 + (i % max(1, max_dilation))
        
        # Biases sampled from data (will be set during fit)
        biases = np.random.uniform(-1, 1, self.num_kernels)
        
        return weights, dilations, biases
    
    def fit(self, X: np.ndarray, y=None) -> 'MiniRocketTransformer':
        """Fit the transformer."""
        n_samples, n_channels, n_timepoints = X.shape
        
        weights, dilations, biases = self._generate_kernels(n_timepoints)
        
        # Compute biases from quantiles of convolution outputs (vectorized)
        X_sub = X[: min(100, n_samples)]
        for i in range(min(100, self.num_kernels)):
            d = int(dilations[i])
            end = n_timepoints - 8 * d
            if end > 0:
                step = d * 2
                idx = np.arange(0, end, step)
                out = np.zeros((X_sub.shape[0], n_channels, len(idx)), dtype=np.float64)
                w = weights[i]
                for k in range(9):
                    if w[k] != 0.0:
                        out += w[k] * X_sub[:, :, idx + k * d]
                biases[i] = -np.quantile(out, np.random.uniform(0.1, 0.9))
        
        self.kernels_ = (weights, dilations, biases)
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data using MiniRocket kernels."""
        if self.kernels_ is None:
            raise ValueError("Transformer not fitted.")
        
        n_samples, n_channels, _ = X.shape
        weights, dilations, biases = self.kernels_

        # Output layout: per kernel, per channel, ppv
        features = np.empty((n_samples, self.num_kernels, n_channels), dtype=np.float64)
        for kernel_idx in range(self.num_kernels):
            ppv, _ = _apply_kernel_batch(
                X, weights[kernel_idx], int(dilations[kernel_idx]), float(biases[kernel_idx]), compute_max=False
            )
            features[:, kernel_idx, :] = ppv

        return features.reshape(n_samples, -1)
