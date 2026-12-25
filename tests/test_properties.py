"""
Property-based and regression tests for NEXUS core EEG pipelines.

Git bug-history note:
  `git log` contains 0 bug-fix commits (1 initial submission commit + 4 cleanup
  deletions). These Hypothesis property tests cover core mathematical invariants
  and regressions for bugs exposed during formal/invariant verification:
  - EuclideanAlignmentFixed: SPD preservation, whitening (~I), determinism
  - EEGPreprocessor / BandExtractor / ERDERSComputer: normalization & filter bounds
  - Feature extractors (CSP, Frequency, Hjorth, Statistical, MiniRocket): shape,
    finiteness, and vectorized equivalence
  - EnsembleClassifier: probability simplex conservation, permutation invariance,
    partial-failure re-normalization, weight validation, and stacking shape
  - split_train_val_indices: zero cross-subject leakage
"""

import sys
from pathlib import Path
import numpy as np
import pytest
from hypothesis import given, settings, assume, strategies as st

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "primary"))

from utils.euclidean_alignment import EuclideanAlignmentFixed
from utils.preprocessing import EEGPreprocessor, BandExtractor, ERDERSComputer
from utils.features import (
    CSPExtractor,
    FrequencyFeatureExtractor,
    HjorthParameterExtractor,
    StatisticalFeatureExtractor,
)
from utils.rocket_features import apply_kernel, MiniRocketTransformer


# ---------------------------------------------------------------------------
# Helpers / Strategies
# ---------------------------------------------------------------------------

def _make_eeg(seed: int, n_samples: int, n_channels: int, n_times: int, dtype=np.float32):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_times)).astype(dtype)


class _DummyProbModel:
    """Deterministic dummy classifier returning fixed probabilities."""

    def __init__(self, probs: np.ndarray, fail: bool = False):
        self._probs = np.asarray(probs, dtype=np.float64)
        self._fail = fail

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._fail:
            raise RuntimeError("Simulated model failure")
        return self._probs[: len(X)]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


# ---------------------------------------------------------------------------
# 1. Euclidean Alignment Properties
# ---------------------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    n_samples=st.integers(4, 16),
    n_channels=st.integers(3, 12),
    n_times=st.integers(32, 96),
    reg=st.floats(min_value=1e-5, max_value=1e-2),
)
def test_ea_spd_whitening_and_determinism(seed, n_samples, n_channels, n_times, reg):
    X = _make_eeg(seed, n_samples, n_channels, n_times, dtype=np.float64)

    ea1 = EuclideanAlignmentFixed(reg=reg)
    X_aligned1 = ea1.fit_transform(X)
    ea2 = EuclideanAlignmentFixed(reg=reg)
    X_aligned2 = ea2.fit_transform(X)

    # Determinism & shape/dtype preservation
    assert X_aligned1.shape == X.shape
    assert X_aligned1.dtype == X.dtype
    assert np.all(np.isfinite(X_aligned1))
    np.testing.assert_array_equal(X_aligned1, X_aligned2)

    # Reference matrix is symmetric positive definite (SPD)
    R = ea1.ref_matrix
    assert R.shape == (n_channels, n_channels)
    assert np.all(np.isfinite(R))
    np.testing.assert_allclose(R, R.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(R)
    assert np.all(eigvals > 0.0)

    # Whitened mean covariance of normalized trials approximates identity:
    # R @ (C + 2*reg*I) @ R = I => R @ C @ R = I - 2*reg * R^2
    mean = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True) + 1e-8
    X_norm = (X - mean) / std
    X_norm_aligned = ea1.transform(X_norm)
    aligned_mean_cov = np.matmul(
        X_norm_aligned, X_norm_aligned.transpose(0, 2, 1)
    ).mean(axis=0) / n_times
    expected = np.eye(n_channels) - 2.0 * reg * (R @ R)
    np.testing.assert_allclose(aligned_mean_cov, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Signal Preprocessing Invariants
# ---------------------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    n_epochs=st.integers(2, 8),
    n_channels=st.integers(2, 8),
    n_times=st.integers(64, 160),
)
def test_preprocessor_zscore_and_minmax_invariants(seed, n_epochs, n_channels, n_times):
    X = _make_eeg(seed, n_epochs, n_channels, n_times, dtype=np.float64)
    prep = EEGPreprocessor(sampling_rate=160.0)

    # Z-score: mean ~ 0, std ~ 1 per (epoch, channel)
    Xz = prep.normalize(X, method="zscore")
    assert Xz.shape == X.shape
    assert np.all(np.isfinite(Xz))
    np.testing.assert_allclose(Xz.mean(axis=2), 0.0, atol=1e-10)
    np.testing.assert_allclose(Xz.std(axis=2), 1.0, atol=1e-10)

    # Constant signal stays finite (no division by zero)
    X_const = np.full_like(X, 7.5)
    Xz_const = prep.normalize(X_const, method="zscore")
    assert np.all(np.isfinite(Xz_const))
    np.testing.assert_allclose(Xz_const, 0.0, atol=1e-12)

    # Min-max: strictly within [-1, 1]
    Xm = prep.normalize(X, method="minmax")
    assert Xm.shape == X.shape
    assert np.all(np.isfinite(Xm))
    assert np.min(Xm) >= -1.0 - 1e-12
    assert np.max(Xm) <= 1.0 + 1e-12


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    n_epochs=st.integers(2, 6),
    n_channels=st.integers(2, 6),
    n_times=st.integers(128, 256),
)
def test_preprocessor_filters_and_artifacts(seed, n_epochs, n_channels, n_times):
    X = _make_eeg(seed, n_epochs, n_channels, n_times, dtype=np.float32)
    prep = EEGPreprocessor(sampling_rate=160.0, artifact_threshold=50.0)

    X_proc = prep.process(X)
    assert X_proc.shape == X.shape
    assert np.all(np.isfinite(X_proc))

    # Deterministic
    np.testing.assert_array_equal(X_proc, prep.process(X))

    # Artifact detection boundary
    X_art = np.zeros_like(X)
    X_art[0, 0, 0] = 100.0  # exceeds threshold 50.0
    mask = prep.detect_artifacts(X_art)
    assert mask.shape == (n_epochs,)
    assert not mask[0]
    assert np.all(mask[1:])

    # BandExtractor relative power non-negative & finite
    be = BandExtractor(sampling_rate=160.0, bands={"mu": (8, 12), "beta": (14, 30)})
    powers = be.compute_band_power(X_proc, relative=True)
    for band_power in powers.values():
        assert band_power.shape == (n_epochs, n_channels)
        assert np.all(np.isfinite(band_power))
        assert np.all(band_power >= 0.0)

    # ERD/ERS shape & finiteness
    erd = ERDERSComputer(sampling_rate=160.0)
    erd_vals = erd.compute_erd_ers(X_proc, band="mu")
    assert erd_vals.shape == X.shape
    assert np.all(np.isfinite(erd_vals))


# ---------------------------------------------------------------------------
# 3. Feature Extractor Invariants & Vectorized Equivalence
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    n_times=st.integers(40, 120),
    kernel_len=st.sampled_from([7, 9, 11]),
    dilation=st.integers(1, 3),
    bias=st.floats(min_value=-2.0, max_value=2.0),
)
def test_rocket_apply_kernel_matches_reference(seed, n_times, kernel_len, dilation, bias):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n_times)
    w = rng.choice([-1.0, 0.0, 1.0, 2.0], size=kernel_len)
    w = w - w.mean()

    ppv, max_val = apply_kernel(x, w, dilation, bias)

    # Reference scalar loop
    out_len = n_times - (kernel_len - 1) * dilation
    if out_len <= 0:
        assert (ppv, max_val) == (0.0, 0.0)
    else:
        ref = np.array(
            [sum(w[j] * x[i + j * dilation] for j in range(kernel_len)) + bias for i in range(out_len)]
        )
        np.testing.assert_allclose(ppv, np.mean(ref > 0), atol=1e-12)
        np.testing.assert_allclose(max_val, np.max(ref), atol=1e-10)
        assert 0.0 <= ppv <= 1.0


def test_csp_odd_component_count_keeps_requested_filters():
    X = _make_eeg(0, 16, 8, 128, dtype=np.float32)
    y = np.tile(np.arange(4), 4)
    f = CSPExtractor(n_components=1).fit_transform(X, y)
    assert f.shape == (16, 4)


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_feature_extractors_shapes_and_finiteness(seed):
    X = _make_eeg(seed, 16, 8, 128, dtype=np.float32)
    y = np.tile(np.arange(4), 4)

    csp = CSPExtractor(n_components=4)
    f_csp = csp.fit_transform(X, y)
    assert f_csp.shape == (16, 4 * 4)
    assert np.all(np.isfinite(f_csp))

    freq = FrequencyFeatureExtractor(sampling_rate=160.0, method="welch")
    f_freq = freq.transform(X)
    assert f_freq.shape == (16, 8 * len(freq.bands))
    assert np.all(np.isfinite(f_freq))
    assert np.all(f_freq >= 0.0)

    hj = HjorthParameterExtractor()
    f_hj = hj.transform(X)
    assert f_hj.shape == (16, 8 * 3)
    assert np.all(np.isfinite(f_hj))
    assert np.all(f_hj >= 0.0)

    stat = StatisticalFeatureExtractor(n_segments=4)
    f_stat = stat.transform(X)
    assert f_stat.shape == (16, 8 * 4 * len(stat.features))
    assert np.all(np.isfinite(f_stat))

    mr = MiniRocketTransformer(num_kernels=8, random_state=seed)
    f_mr = mr.fit_transform(X)
    assert f_mr.shape == (16, 8 * 8)
    assert np.all(np.isfinite(f_mr))
    assert np.all((f_mr >= 0.0) & (f_mr <= 1.0))


# ---------------------------------------------------------------------------
# 4. Ensemble Probability Simplex, Permutation Invariance & Bug Regressions
# ---------------------------------------------------------------------------

def _ensemble_cls():
    """Import EnsembleClassifier (requires torch + sklearn)."""
    torch = pytest.importorskip("torch")
    _ = torch
    from models.ensemble import EnsembleClassifier
    return EnsembleClassifier


@settings(max_examples=30, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    n_models=st.integers(2, 6),
    n_samples=st.integers(2, 12),
    n_classes=st.integers(2, 6),
    voting=st.sampled_from(["soft", "weighted"]),
)
def test_ensemble_probability_simplex_and_permutation(seed, n_models, n_samples, n_classes, voting):
    EnsembleClassifier = _ensemble_cls()
    rng = np.random.default_rng(seed)

    # Generate valid probability simplex predictions per model
    raw = rng.exponential(scale=1.0, size=(n_models, n_samples, n_classes))
    probs_list = raw / raw.sum(axis=-1, keepdims=True)
    weights = rng.uniform(0.1, 5.0, size=n_models).tolist()

    models = [(f"m{i}", _DummyProbModel(probs_list[i])) for i in range(n_models)]
    ens = EnsembleClassifier(models, voting=voting, weights=weights, device="cpu")
    X_dummy = np.zeros((n_samples, 4, 8), dtype=np.float32)

    out = ens.predict_proba(X_dummy)
    assert out.shape == (n_samples, n_classes)
    assert np.all(np.isfinite(out))
    assert np.all(out >= -1e-12)
    assert np.all(out <= 1.0 + 1e-12)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-10)

    # Permutation invariance: permuting (models, weights) together gives identical probs
    perm = rng.permutation(n_models)
    models_perm = [models[i] for i in perm]
    weights_perm = [weights[i] for i in perm]
    ens_perm = EnsembleClassifier(models_perm, voting=voting, weights=weights_perm, device="cpu")
    out_perm = ens_perm.predict_proba(X_dummy)
    np.testing.assert_allclose(out, out_perm, atol=1e-10)


def test_ensemble_weighted_partial_failure_preserves_simplex():
    """Regression: failing model must not misalign weights or break sum(probs)==1."""
    EnsembleClassifier = _ensemble_cls()
    p0 = np.array([[0.9, 0.1], [0.2, 0.8]])
    p1 = np.array([[0.1, 0.9], [0.7, 0.3]])
    p2 = np.array([[0.5, 0.5], [0.5, 0.5]])

    models = [
        ("m0_fails", _DummyProbModel(p0, fail=True)),
        ("m1", _DummyProbModel(p1)),
        ("m2", _DummyProbModel(p2)),
    ]
    ens = EnsembleClassifier(models, voting="weighted", weights=[0.5, 0.3, 0.2], device="cpu")
    out = ens.predict_proba(np.zeros((2, 4, 8), dtype=np.float32))

    expected = (0.3 * p1 + 0.2 * p2) / (0.3 + 0.2)
    np.testing.assert_allclose(out, expected, atol=1e-12)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-12)


def test_ensemble_stacking_fails_clearly_when_a_model_fails():
    """Regression: a stacking ensemble must not feed a narrower feature matrix to the meta-learner."""
    EnsembleClassifier = _ensemble_cls()
    p = np.array([[0.9, 0.1], [0.2, 0.8]])
    models = [("m0", _DummyProbModel(p)), ("m1", _DummyProbModel(p, fail=True))]
    ens = EnsembleClassifier(models, voting="stacking", device="cpu")

    with pytest.raises(RuntimeError, match="Stacking needs every base model"):
        ens.predict_proba(np.zeros((2, 4, 8), dtype=np.float32))


def test_ensemble_rejects_invalid_weights():
    """Regression: negative, zero-sum, or mismatched weights must raise ValueError."""
    EnsembleClassifier = _ensemble_cls()
    p = np.array([[0.5, 0.5]])
    models = [("m0", _DummyProbModel(p)), ("m1", _DummyProbModel(p))]

    with pytest.raises(ValueError):
        EnsembleClassifier(models, voting="weighted", weights=[-0.5, 1.5], device="cpu")
    with pytest.raises(ValueError):
        EnsembleClassifier(models, voting="weighted", weights=[0.0, 0.0], device="cpu")
    with pytest.raises(ValueError):
        EnsembleClassifier(models, voting="weighted", weights=[1.0], device="cpu")


def test_ensemble_stacking_preserves_shape_and_simplex():
    """Regression: stacking predict_proba previously flattened meta_features via np.hstack."""
    EnsembleClassifier = _ensemble_cls()
    rng = np.random.default_rng(7)
    n_samples, n_classes = 20, 4
    raw1 = rng.exponential(size=(n_samples, n_classes))
    raw2 = rng.exponential(size=(n_samples, n_classes))
    p1 = raw1 / raw1.sum(axis=1, keepdims=True)
    p2 = raw2 / raw2.sum(axis=1, keepdims=True)
    y = np.tile(np.arange(n_classes), n_samples // n_classes)

    ens = EnsembleClassifier(
        [("m1", _DummyProbModel(p1)), ("m2", _DummyProbModel(p2))],
        voting="stacking",
        device="cpu",
    )
    X_dummy = np.zeros((n_samples, 4, 8), dtype=np.float32)
    ens.fit(X_dummy, y)
    out = ens.predict_proba(X_dummy)
    assert out.shape == (n_samples, n_classes)
    assert np.all(out >= 0.0)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. Subject-Split Leakage Prevention
# ---------------------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(
    n_subjects=st.integers(4, 15),
    epochs_per_subject=st.integers(2, 8),
    seed=st.integers(0, 10_000),
)
def test_subject_grouped_split_has_zero_leakage(n_subjects, epochs_per_subject, seed):
    pytest.importorskip("torch")
    from utils.data_loader import split_train_val_indices

    n_total = n_subjects * epochs_per_subject
    X = np.zeros((n_total, 4, 8), dtype=np.float32)
    y = np.arange(n_total) % 4
    pids = np.repeat(np.arange(n_subjects), epochs_per_subject)

    # GroupShuffleSplit
    tr, va = split_train_val_indices(X, y, val_split=0.25, participant_ids=pids, random_state=seed)
    assert set(tr).isdisjoint(set(va))
    assert set(pids[tr]).isdisjoint(set(pids[va]))
    assert len(tr) + len(va) == n_total

    # GroupKFold
    n_folds = min(4, n_subjects)
    tr_k, va_k = split_train_val_indices(
        X, y, n_folds=n_folds, fold_idx=0, participant_ids=pids, random_state=seed
    )
    assert set(tr_k).isdisjoint(set(va_k))
    assert set(pids[tr_k]).isdisjoint(set(pids[va_k]))
    assert len(tr_k) + len(va_k) == n_total


def test_find_latest_checkpoint_keeps_tasks_apart(tmp_path):
    """Regression: a newer challenge_* run must not be picked for the primary task."""
    import os
    from run import find_latest_checkpoint

    primary = tmp_path / "20260101_000000"
    challenge = tmp_path / "challenge_20260102_000000"
    primary.mkdir()
    challenge.mkdir()
    os.utime(primary, (1, 1))
    os.utime(challenge, (2, 2))

    assert find_latest_checkpoint(tmp_path, "primary") == str(primary)
    assert find_latest_checkpoint(tmp_path, "challenge") == str(challenge)
