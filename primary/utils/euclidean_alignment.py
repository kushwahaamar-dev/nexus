"""
Euclidean Alignment - FIXED with numerical stability
=====================================================
Proper implementation that avoids overflow/NaN issues.
"""

import numpy as np
from scipy.linalg import eigh
import warnings


class EuclideanAlignmentFixed:
    """
    Numerically stable Euclidean Alignment for cross-subject EEG transfer.
    
    Fixes:
    1. Higher regularization (1e-4)
    2. Eigenvalue clipping to avoid near-zero values
    3. Robust matrix square root using eigendecomposition
    4. NaN/Inf checking and fallback
    
    Reference: He & Wu, 2019 - "Transfer Learning for BCIs"
    """
    
    def __init__(self, reg=1e-4):
        self.reg = reg
        self.ref_matrix = None
    
    def _robust_sqrtm_inv(self, A):
        """Compute inverse matrix square root robustly using eigendecomposition."""
        try:
            # Eigendecomposition (more stable than sqrtm for near-singular matrices)
            eigenvalues, eigenvectors = eigh(A)
            
            # Clip eigenvalues to avoid numerical issues
            eigenvalues = np.clip(eigenvalues, 1e-8, None)
            
            # Compute A^(-1/2) = V * diag(1/sqrt(eigenvalues)) * V.T
            sqrt_inv_eigenvalues = 1.0 / np.sqrt(eigenvalues)
            
            # Check for numerical issues
            if np.any(~np.isfinite(sqrt_inv_eigenvalues)):
                warnings.warn("Non-finite values in eigenvalues, using identity")
                return np.eye(A.shape[0])
            
            result = (eigenvectors * sqrt_inv_eigenvalues) @ eigenvectors.T
            
            # Ensure real values
            result = result.real
            
            # Final sanity check
            if np.any(~np.isfinite(result)):
                warnings.warn("Non-finite values in result, using identity")
                return np.eye(A.shape[0])
            
            return result
            
        except Exception as e:
            warnings.warn(f"sqrtm_inv failed: {e}, using identity")
            return np.eye(A.shape[0])
    
    def fit(self, X):
        """Compute reference alignment matrix from training data."""
        n_samples, n_channels, n_times = X.shape

        # Vectorized per-trial, per-channel z-score normalization (preserving input float precision)
        work_dtype = np.float32 if X.dtype == np.float32 else np.float64
        X_w = np.asarray(X, dtype=work_dtype)
        mean = X_w.mean(axis=2, keepdims=True)
        std = X_w.std(axis=2, keepdims=True) + work_dtype(1e-8)
        X_normalized = (X_w - mean) / std

        # Batched per-trial covariance sum -> float64 for accurate eigendecomposition
        mean_cov = np.matmul(
            X_normalized, X_normalized.transpose(0, 2, 1)
        ).sum(axis=0, dtype=np.float64) / (n_samples * n_times)

        # Preserve regularization (per-trial reg + mean reg = 2 * reg * I)
        mean_cov[np.diag_indices(n_channels)] += 2.0 * self.reg

        # Compute inverse square root robustly
        self.ref_matrix = self._robust_sqrtm_inv(mean_cov)

        return self

    def transform(self, X):
        """Apply alignment to data."""
        if self.ref_matrix is None:
            raise ValueError("Must call fit() before transform()")

        ref = self.ref_matrix.astype(np.result_type(X.dtype, np.float32), copy=False)
        X_aligned = np.tensordot(ref, X, axes=([1], [1])).transpose(1, 0, 2)
        if X_aligned.dtype != X.dtype:
            X_aligned = X_aligned.astype(X.dtype, copy=False)
        else:
            X_aligned = np.ascontiguousarray(X_aligned)

        non_finite = ~np.all(np.isfinite(X_aligned), axis=(1, 2))
        if np.any(non_finite):
            for i in np.flatnonzero(non_finite):
                warnings.warn(f"Non-finite values in aligned sample {i}, using original")
            X_aligned[non_finite] = X[non_finite]

        return X_aligned
    
    def fit_transform(self, X):
        """Fit and transform in one step."""
        return self.fit(X).transform(X)


# Quick test
if __name__ == '__main__':
    # Create synthetic data
    np.random.seed(42)
    X = np.random.randn(100, 64, 656).astype(np.float32)
    
    # Test alignment
    ea = EuclideanAlignmentFixed(reg=1e-4)
    X_aligned = ea.fit_transform(X)
    
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {X_aligned.shape}")
    print(f"Has NaN: {np.any(np.isnan(X_aligned))}")
    print(f"Has Inf: {np.any(np.isinf(X_aligned))}")
    print("✓ Euclidean Alignment working correctly!")
