"""
EEG Data Augmentation Module

Augmentation techniques designed for EEG motor imagery classification,
based on recent literature.
"""

import numpy as np
import torch
from typing import Tuple
import random


class EEGAugmentor:
    """
    Comprehensive EEG data augmentation for motor imagery classification.
    
    Augmentation helps prevent overfitting and improves model generalization,
    especially important given the small sample sizes typical in EEG datasets.
    """
    
    def __init__(
        self,
        noise_std: float = 0.1,
        time_shift_max: int = 20,
        channel_dropout_prob: float = 0.1,
        temporal_mask_max: int = 50,
        amplitude_scale_range: Tuple[float, float] = (0.9, 1.1),
        prob: float = 0.5
    ):
        """
        Args:
            noise_std: Standard deviation of Gaussian noise
            time_shift_max: Maximum samples for time shifting
            channel_dropout_prob: Probability of dropping each channel
            temporal_mask_max: Maximum length of temporal mask
            amplitude_scale_range: Range for amplitude scaling
            prob: Probability of applying each augmentation
        """
        self.noise_std = noise_std
        self.time_shift_max = time_shift_max
        self.channel_dropout_prob = channel_dropout_prob
        self.temporal_mask_max = temporal_mask_max
        self.amplitude_scale_range = amplitude_scale_range
        self.prob = prob
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply random augmentations to input EEG data.
        
        Args:
            x: EEG data, shape (n_channels, n_timepoints)
            
        Returns:
            Augmented data, same shape
        """
        x = x.clone()
        
        if random.random() < self.prob:
            x = self.add_gaussian_noise(x)
        
        if random.random() < self.prob:
            x = self.time_shift(x)
        
        if random.random() < self.prob:
            x = self.channel_dropout(x)
        
        if random.random() < self.prob:
            x = self.amplitude_scale(x)
        
        if random.random() < self.prob * 0.5:  # Less frequent
            x = self.temporal_mask(x)
        
        return x
    
    def add_gaussian_noise(self, x: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x) * self.noise_std
        return x + noise
    
    def time_shift(self, x: torch.Tensor) -> torch.Tensor:
        """
        Randomly shift the signal in time.
        
        Uses circular shift to preserve signal length.
        """
        shift = random.randint(-self.time_shift_max, self.time_shift_max)
        return torch.roll(x, shifts=shift, dims=-1)
    
    def channel_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """
        Randomly zero out some channels.
        
        Helps the model be robust to missing/noisy electrodes.
        """
        n_channels = x.shape[0]
        mask = torch.rand(n_channels, 1) > self.channel_dropout_prob
        mask = mask.to(x.device).float()
        return x * mask
    
    def temporal_mask(self, x: torch.Tensor) -> torch.Tensor:
        """
        Randomly mask a contiguous section of time points.
        
        Similar to SpecAugment for audio, helps with temporal robustness.
        """
        n_timepoints = x.shape[-1]
        mask_length = random.randint(1, self.temporal_mask_max)
        mask_start = random.randint(0, n_timepoints - mask_length)
        
        x_masked = x.clone()
        x_masked[:, mask_start:mask_start + mask_length] = 0
        return x_masked
    
    def amplitude_scale(self, x: torch.Tensor) -> torch.Tensor:
        """
        Randomly scale the amplitude of the signal.
        
        Simulates variations in electrode impedance.
        """
        scale = random.uniform(*self.amplitude_scale_range)
        return x * scale


class MixupAugmentor:
    """
    Mixup augmentation for EEG classification.
    
    Creates virtual training examples by linearly interpolating
    between pairs of samples and their labels.
    """
    
    def __init__(self, alpha: float = 0.2):
        """
        Args:
            alpha: Beta distribution parameter for mixing coefficient
        """
        self.alpha = alpha
    
    def __call__(
        self,
        x: torch.Tensor,
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply mixup augmentation to a batch.
        
        Args:
            x: Batch of EEG data, shape (batch, n_channels, n_timepoints)
            y: Batch of labels, shape (batch,)
            
        Returns:
            mixed_x: Mixed samples
            y_a: Original labels
            y_b: Shuffled labels
            lam: Mixing coefficient
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    
    x = torch.randn(64, 656)  # Single epoch
    
    augmentor = EEGAugmentor()
    
    print("Original shape:", x.shape)
    print("Original stats: mean={:.3f}, std={:.3f}".format(x.mean(), x.std()))
    
    x_aug = augmentor(x)
    print("Augmented stats: mean={:.3f}, std={:.3f}".format(x_aug.mean(), x_aug.std()))
    
    batch_x = torch.randn(16, 64, 656)
    batch_y = torch.randint(0, 4, (16,))
    
    mixup = MixupAugmentor(alpha=0.2)
    mixed_x, y_a, y_b, lam = mixup(batch_x, batch_y)
    print(f"\nMixup lambda: {lam:.3f}")
    print(f"Mixed batch shape: {mixed_x.shape}")
