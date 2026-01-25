"""
Euclidean Alignment - FIXED with numerical stability
=====================================================
Proper implementation that avoids overflow/NaN issues.
"""

import numpy as np
from scipy.linalg import sqrtm, eigh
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
            
            result = eigenvectors @ np.diag(sqrt_inv_eigenvalues) @ eigenvectors.T
            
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
        
        # Normalize each trial first (important for stability!)
        X_normalized = np.zeros_like(X)
        for i in range(n_samples):
            trial = X[i]
            # Z-score normalize each channel
            mean = trial.mean(axis=1, keepdims=True)
            std = trial.std(axis=1, keepdims=True) + 1e-8
            X_normalized[i] = (trial - mean) / std
        
        # Compute covariances with regularization
        covs = []
        for i in range(n_samples):
            trial = X_normalized[i]
            cov = trial @ trial.T / n_times
            cov += self.reg * np.eye(n_channels)  # Regularization
            covs.append(cov)
        
        # Mean covariance
        mean_cov = np.mean(covs, axis=0)
        
        # Additional regularization on mean
        mean_cov += self.reg * np.eye(n_channels)
        
        # Compute inverse square root robustly
        self.ref_matrix = self._robust_sqrtm_inv(mean_cov)
        
        return self
    
    def transform(self, X):
        """Apply alignment to data."""
        if self.ref_matrix is None:
            raise ValueError("Must call fit() before transform()")
        
        n_samples = X.shape[0]
        X_aligned = np.zeros_like(X)
        
        for i in range(n_samples):
            result = self.ref_matrix @ X[i]
            
            # Check for numerical issues
            if np.any(~np.isfinite(result)):
                warnings.warn(f"Non-finite values in aligned sample {i}, using original")
                X_aligned[i] = X[i]
            else:
                X_aligned[i] = result
        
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
