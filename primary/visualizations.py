"""
EEG Topographic Visualizations
==============================
Mu/Theta/Beta band power heatmaps for motor imagery classification.
Aligns with judge feedback on baseline visualization strategies.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Standard 10-20 electrode positions (approximate 2D projection for 64 channels)
# Using BioSemi 64-channel layout approximation
CHANNEL_POSITIONS = {
    # Frontal
    0: (-0.4, 0.9), 1: (-0.2, 0.9), 2: (0.0, 0.95), 3: (0.2, 0.9), 4: (0.4, 0.9),
    5: (-0.6, 0.7), 6: (-0.3, 0.7), 7: (0.0, 0.7), 8: (0.3, 0.7), 9: (0.6, 0.7),
    # Frontal-Central
    10: (-0.8, 0.5), 11: (-0.5, 0.5), 12: (-0.25, 0.5), 13: (0.0, 0.5), 14: (0.25, 0.5),
    15: (0.5, 0.5), 16: (0.8, 0.5),
    # Central (Motor cortex - key region!)
    17: (-0.9, 0.25), 18: (-0.6, 0.25), 19: (-0.3, 0.25), 20: (0.0, 0.25), 21: (0.3, 0.25),
    22: (0.6, 0.25), 23: (0.9, 0.25),
    # Central-Parietal
    24: (-0.9, 0.0), 25: (-0.6, 0.0), 26: (-0.3, 0.0), 27: (0.0, 0.0), 28: (0.3, 0.0),
    29: (0.6, 0.0), 30: (0.9, 0.0),
    # Parietal
    31: (-0.8, -0.25), 32: (-0.5, -0.25), 33: (-0.25, -0.25), 34: (0.0, -0.25), 35: (0.25, -0.25),
    36: (0.5, -0.25), 37: (0.8, -0.25),
    # Parietal-Occipital
    38: (-0.6, -0.5), 39: (-0.3, -0.5), 40: (0.0, -0.5), 41: (0.3, -0.5), 42: (0.6, -0.5),
    # Occipital
    43: (-0.4, -0.7), 44: (-0.2, -0.7), 45: (0.0, -0.75), 46: (0.2, -0.7), 47: (0.4, -0.7),
    # Temporal Left
    48: (-0.95, 0.6), 49: (-0.95, 0.3), 50: (-0.95, 0.0), 51: (-0.95, -0.3),
    # Temporal Right
    52: (0.95, 0.6), 53: (0.95, 0.3), 54: (0.95, 0.0), 55: (0.95, -0.3),
    # Additional
    56: (-0.7, 0.85), 57: (0.7, 0.85), 58: (-0.75, -0.6), 59: (0.75, -0.6),
    60: (-0.5, -0.8), 61: (0.5, -0.8), 62: (-0.2, -0.85), 63: (0.2, -0.85),
}

CLASS_NAMES = ['Left Hand', 'Right Hand', 'Both Hands', 'Both Feet']
COLORS = ['#3498db', '#e74c3c', '#9b59b6', '#2ecc71']


def compute_band_power(data, fs=160, band='mu'):
    """Compute band power for each channel."""
    bands = {
        'delta': (1, 4),
        'theta': (4, 8),
        'alpha': (8, 12),
        'mu': (8, 12),      # Same as alpha, sensorimotor
        'beta': (13, 30),
        'low_beta': (13, 20),
        'high_beta': (20, 30),
        'gamma': (30, 45),
    }
    
    low, high = bands[band]
    n_channels = data.shape[0]
    powers = np.zeros(n_channels)
    
    for ch in range(n_channels):
        # Welch's method for power spectral density
        freqs, psd = signal.welch(data[ch], fs=fs, nperseg=min(256, data.shape[1]))
        # Find frequency band
        idx = np.logical_and(freqs >= low, freqs <= high)
        # Integrate power in band
        powers[ch] = np.trapz(psd[idx], freqs[idx])
    
    return powers


def plot_topomap(powers, ax, title='', vmin=None, vmax=None, cmap='RdBu_r'):
    """Plot topographic heatmap."""
    from scipy.interpolate import griddata
    
    # Get electrode positions
    x = np.array([CHANNEL_POSITIONS[i][0] for i in range(64)])
    y = np.array([CHANNEL_POSITIONS[i][1] for i in range(64)])
    
    # Create interpolation grid
    xi = np.linspace(-1.1, 1.1, 100)
    yi = np.linspace(-1.1, 1.1, 100)
    Xi, Yi = np.meshgrid(xi, yi)
    
    # Interpolate
    Zi = griddata((x, y), powers, (Xi, Yi), method='cubic')
    
    # Mask outside head
    mask = Xi**2 + Yi**2 > 1.05
    Zi[mask] = np.nan
    
    # Plot
    im = ax.contourf(Xi, Yi, Zi, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
    
    # Draw head outline
    theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=2)
    
    # Draw nose
    ax.plot([0, 0.1, 0], [1, 1.15, 1], 'k-', linewidth=2)
    ax.plot([0, -0.1, 0], [1, 1.15, 1], 'k-', linewidth=2)
    
    # Draw ears
    ax.plot([-1, -1.1, -1.1, -1], [0.1, 0.1, -0.1, -0.1], 'k-', linewidth=2)
    ax.plot([1, 1.1, 1.1, 1], [0.1, 0.1, -0.1, -0.1], 'k-', linewidth=2)
    
    # Plot electrode positions
    ax.scatter(x, y, c='k', s=5, zorder=5)
    
    # Motor cortex markers (C3, Cz, C4 approximate)
    motor_channels = [19, 20, 21]  # Left motor, central, right motor
    ax.scatter([x[i] for i in motor_channels], [y[i] for i in motor_channels], 
               c='yellow', s=50, edgecolors='black', linewidth=1.5, zorder=6, marker='*')
    
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.1, 1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    return im


def create_band_power_visualization(X, y, output_dir='visualizations'):
    """Create topographic heatmaps for each class and frequency band."""
    Path(output_dir).mkdir(exist_ok=True)
    
    bands = ['theta', 'mu', 'beta']
    band_labels = ['Theta (4-8 Hz)', 'Mu/Alpha (8-12 Hz)', 'Beta (13-30 Hz)']
    
    # Compute mean band power per class
    class_powers = {band: [] for band in bands}
    
    for class_idx in range(4):
        class_data = X[y == class_idx]
        
        for band in bands:
            # Average across trials
            powers = np.mean([compute_band_power(trial, band=band) for trial in class_data], axis=0)
            class_powers[band].append(powers)
    
    # Figure 1: Band power by class
    fig, axes = plt.subplots(4, 3, figsize=(15, 18))
    fig.suptitle('Topographic Band Power by Movement Class', fontsize=16, fontweight='bold', y=0.98)
    
    for band_idx, (band, band_label) in enumerate(zip(bands, band_labels)):
        # Get global min/max for consistent colorbar
        all_powers = np.concatenate(class_powers[band])
        vmin, vmax = np.percentile(all_powers, [5, 95])
        
        for class_idx in range(4):
            ax = axes[class_idx, band_idx]
            powers = class_powers[band][class_idx]
            
            # Log transform for better visualization
            powers_log = np.log10(powers + 1e-10)
            
            title = f'{CLASS_NAMES[class_idx]}\n{band_label}'
            im = plot_topomap(powers_log, ax, title=title)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/band_power_by_class.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir}/band_power_by_class.png")
    
    # Figure 2: Mu band differences (key for motor imagery!)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Mu Band (8-12 Hz) Differences Between Classes\n(Key for Motor Imagery)', 
                 fontsize=14, fontweight='bold')
    
    comparisons = [
        (0, 1, 'Left vs Right Hand'),
        (0, 2, 'Left Hand vs Both Hands'),
        (0, 3, 'Left Hand vs Feet'),
        (1, 2, 'Right Hand vs Both Hands'),
        (1, 3, 'Right Hand vs Feet'),
        (2, 3, 'Both Hands vs Feet'),
    ]
    
    mu_powers = class_powers['mu']
    
    for idx, (c1, c2, title) in enumerate(comparisons):
        ax = axes[idx // 3, idx % 3]
        diff = np.log10(mu_powers[c1] + 1e-10) - np.log10(mu_powers[c2] + 1e-10)
        
        vmax = np.percentile(np.abs(diff), 95)
        im = plot_topomap(diff, ax, title=title, vmin=-vmax, vmax=vmax, cmap='RdBu_r')
    
    # Add colorbar
    fig.subplots_adjust(right=0.85)
    cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Log Power Difference', fontsize=10)
    
    plt.savefig(f'{output_dir}/mu_band_differences.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir}/mu_band_differences.png")
    
    # Figure 3: Power spectrum comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Power Spectral Density by Class (Motor Cortex Channels)', fontsize=14, fontweight='bold')
    
    motor_channels = [19, 20, 21]  # C3, Cz, C4 approximation
    
    for class_idx in range(4):
        ax = axes[class_idx // 2, class_idx % 2]
        class_data = X[y == class_idx]
        
        # Average across trials and motor channels
        avg_signal = np.mean(class_data[:, motor_channels, :], axis=(0, 1))
        
        # Compute PSD
        freqs, psd = signal.welch(avg_signal, fs=160, nperseg=256)
        
        ax.semilogy(freqs, psd, color=COLORS[class_idx], linewidth=2)
        ax.axvspan(4, 8, alpha=0.2, color='purple', label='Theta')
        ax.axvspan(8, 12, alpha=0.2, color='green', label='Mu/Alpha')
        ax.axvspan(13, 30, alpha=0.2, color='orange', label='Beta')
        
        ax.set_xlabel('Frequency (Hz)', fontsize=10)
        ax.set_ylabel('Power Spectral Density', fontsize=10)
        ax.set_title(CLASS_NAMES[class_idx], fontsize=12, color=COLORS[class_idx], fontweight='bold')
        ax.set_xlim(0, 45)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/psd_by_class.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir}/psd_by_class.png")
    
    # Figure 4: ERD/ERS (Event-Related Desynchronization/Synchronization)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle('Mu Band Power Over Time (Motor Cortex)\nEvent-Related Desynchronization', 
                 fontsize=12, fontweight='bold')
    
    for class_idx in range(4):
        ax = axes[class_idx]
        class_data = X[y == class_idx]
        
        # Compute time-varying mu power for motor channels
        time_powers = []
        window_size = 32  # ~200ms at 160Hz
        
        for trial in class_data[:100]:  # Sample 100 trials
            trial_power = []
            motor_signal = np.mean(trial[motor_channels], axis=0)
            
            for t in range(0, len(motor_signal) - window_size, window_size // 2):
                segment = motor_signal[t:t+window_size]
                freqs, psd = signal.welch(segment, fs=160, nperseg=window_size)
                mu_idx = (freqs >= 8) & (freqs <= 12)
                trial_power.append(np.mean(psd[mu_idx]))
            
            time_powers.append(trial_power)
        
        time_powers = np.array(time_powers)
        mean_power = np.mean(time_powers, axis=0)
        std_power = np.std(time_powers, axis=0)
        
        time_axis = np.arange(len(mean_power)) * (window_size / 2) / 160 * 1000  # ms
        
        ax.plot(time_axis, mean_power, color=COLORS[class_idx], linewidth=2)
        ax.fill_between(time_axis, mean_power - std_power, mean_power + std_power, 
                        color=COLORS[class_idx], alpha=0.3)
        ax.set_xlabel('Time (ms)', fontsize=10)
        ax.set_ylabel('Mu Power', fontsize=10)
        ax.set_title(CLASS_NAMES[class_idx], color=COLORS[class_idx], fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/erd_ers.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir}/erd_ers.png")
    
    print("\n  All visualizations complete!")


def create_method_comparison_figure(output_dir='visualizations'):
    """Create figure showing our pipeline."""
    Path(output_dir).mkdir(exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Pipeline stages
    stages = [
        ('Raw EEG\n64×656', '#e74c3c'),
        ('Bandpass\n4-40 Hz', '#3498db'),
        ('Euclidean\nAlignment', '#9b59b6'),
        ('Feature\nExtraction', '#2ecc71'),
        ('Deep\nEnsemble', '#f39c12'),
        ('Prediction\n4 Classes', '#1abc9c'),
    ]
    
    # Draw boxes
    box_width = 0.12
    spacing = 0.15
    start_x = 0.08
    
    for i, (label, color) in enumerate(stages):
        x = start_x + i * spacing
        rect = plt.Rectangle((x, 0.3), box_width, 0.4, 
                              facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(x + box_width/2, 0.5, label, ha='center', va='center', 
                fontsize=10, fontweight='bold', color='white')
        
        # Arrow
        if i < len(stages) - 1:
            ax.annotate('', xy=(x + box_width + 0.02, 0.5), xytext=(x + box_width + spacing - box_width - 0.02, 0.5),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2))
    
    # Ensemble detail
    ensemble_models = ['EEGNet', 'ATCNet', 'Conformer', 'STGNN', 'MixNet', 'CSP+SVM']
    for i, model in enumerate(ensemble_models):
        ax.text(0.68, 0.15 - i*0.03, f'• {model}', fontsize=8)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('NEXUS Pipeline: EEG Motor Imagery Classification', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/pipeline.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_dir}/pipeline.png")


if __name__ == '__main__':
    print("=" * 60)
    print("  EEG Topographic Visualizations")
    print("=" * 60)
    
    # Load data
    print("\nLoading data...")
    data_dir = Path('/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Training')
    
    # Label mapping
    label_map = {'left_hand': 0, 'right_hand': 1, 'both_hands': 2, 'both_feet': 3}
    
    X_list, y_list = [], []
    for x_file in sorted(data_dir.glob("X_train_*.npy"), key=lambda x: int(x.stem.split('_')[-1])):
        pid = x_file.stem.split('_')[-1]
        X = np.load(x_file)
        y_raw = np.load(data_dir / f"y_train_{pid}.npy", allow_pickle=True)
        y = np.array([label_map[str(l[0]) if hasattr(l, '__getitem__') else str(l.limb)] for l in y_raw])
        X_list.append(X)
        y_list.append(y)
    
    X = np.concatenate(X_list)
    y = np.concatenate(y_list)
    print(f"  Loaded: {X.shape[0]} trials, {X.shape[1]} channels, {X.shape[2]} samples")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    output_dir = '/Users/amar/Codes/Neurotrack/NEXUS/primary/visualizations'
    
    create_band_power_visualization(X, y, output_dir)
    create_method_comparison_figure(output_dir)
    
    print("\n" + "=" * 60)
    print("  Done! Visualizations saved to:", output_dir)
    print("=" * 60)
