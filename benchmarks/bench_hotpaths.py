#!/usr/bin/env python3
"""
Repeatable benchmark for NEXUS core signal-processing & feature-extraction hot paths.

Measures wall-clock median and IQR/spread across repeated runs for:
1. EuclideanAlignmentFixed (fit + transform)
2. CSPExtractor (fit + transform)
3. FrequencyFeatureExtractor (Welch PSD transform)
4. HjorthParameterExtractor (transform)
5. StatisticalFeatureExtractor (transform)
6. MiniRocketTransformer (transform)
"""

import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "primary"))

from utils.euclidean_alignment import EuclideanAlignmentFixed
from utils.features import (
    CSPExtractor,
    FrequencyFeatureExtractor,
    HjorthParameterExtractor,
    StatisticalFeatureExtractor,
)
from utils.rocket_features import MiniRocketTransformer


def bench(name, fn, runs=7, warmup=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    arr = np.array(times) * 1000.0  # ms
    med = float(np.median(arr))
    p25, p75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr = p75 - p25
    print(f"{name:40s} | runs={runs} | median={med:9.2f} ms | IQR={iqr:7.2f} ms (min={arr.min():.2f}, max={arr.max():.2f})")
    return med, iqr


def main():
    rng = np.random.default_rng(42)
    # Realistic EEG shape: 120 trials x 64 channels x 656 timepoints (160 Hz, ~4.1s)
    X_eeg = rng.standard_normal((120, 64, 656)).astype(np.float32)
    y_eeg = np.tile(np.arange(4), 30)

    # Smaller subset for Welch/Stats/Rocket so baseline finishes quickly
    X_mid = X_eeg[:40]
    X_rocket = rng.standard_normal((10, 16, 256)).astype(np.float32)

    print("=" * 95)
    print("NEXUS Core Hot-Path Benchmark")
    print(f"Shapes: X_eeg={X_eeg.shape}, X_mid={X_mid.shape}, X_rocket={X_rocket.shape}")
    print("=" * 95)

    # 1. Euclidean Alignment
    ea = EuclideanAlignmentFixed(reg=1e-4)
    bench("EuclideanAlignmentFixed.fit_transform", lambda: ea.fit_transform(X_eeg), runs=7)

    # 2. CSP
    csp = CSPExtractor(n_components=6)
    bench("CSPExtractor.fit_transform", lambda: csp.fit_transform(X_eeg, y_eeg), runs=7)

    # 3. FrequencyFeatureExtractor (Welch)
    freq = FrequencyFeatureExtractor(sampling_rate=160.0, method="welch")
    bench("FrequencyFeatureExtractor.transform", lambda: freq.transform(X_mid), runs=7)

    # 4. HjorthParameterExtractor
    hjorth = HjorthParameterExtractor()
    bench("HjorthParameterExtractor.transform", lambda: hjorth.transform(X_eeg), runs=7)

    # 5. StatisticalFeatureExtractor
    stat = StatisticalFeatureExtractor(n_segments=4)
    bench("StatisticalFeatureExtractor.transform", lambda: stat.transform(X_mid), runs=5)

    # 6. MiniRocketTransformer (transform only, pre-fitted with 30 kernels)
    rocket = MiniRocketTransformer(num_kernels=30, random_state=42)
    rocket.fit(X_rocket[:4])
    bench("MiniRocketTransformer.transform", lambda: rocket.transform(X_rocket), runs=5)


if __name__ == "__main__":
    main()
