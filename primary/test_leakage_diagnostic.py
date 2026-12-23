#!/usr/bin/env python3
"""Unit tests for the leakage diagnostic helpers. No PhysioNet required."""

import unittest
import numpy as np

from leakage_diagnostic import (
    CSPFixed,
    global_ea,
    leaked_split,
    make_subject_specific_eeg,
    per_subject_ea,
    subject_overlap,
)


class TestSplits(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.groups = np.repeat(np.arange(10), 20)
        self.y = rng.integers(0, 4, size=len(self.groups))

    def test_leaked_split_shares_subjects(self):
        train, val = leaked_split(self.y, test_size=0.2, seed=42)
        overlap = subject_overlap(self.groups, train, val)
        self.assertGreater(overlap, 0)

    def test_grouped_holdout_is_disjoint(self):
        from leakage_diagnostic import grouped_holdout

        train, val = grouped_holdout(self.groups, test_size=0.2, seed=42)
        self.assertEqual(subject_overlap(self.groups, train, val), 0)
        self.assertGreater(len(train), 0)
        self.assertGreater(len(val), 0)

    def test_group_kfold_folds_are_disjoint(self):
        from leakage_diagnostic import grouped_kfold

        for train, val in grouped_kfold(self.groups, n_splits=5):
            self.assertEqual(subject_overlap(self.groups, train, val), 0)


class TestEA(unittest.TestCase):
    def test_shapes(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(40, 8, 32)).astype(np.float32)
        groups = np.repeat(np.arange(8), 5)
        self.assertEqual(global_ea(X).shape, X.shape)
        self.assertEqual(per_subject_ea(X, groups).shape, X.shape)

    def test_per_subject_ea_is_local(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(20, 6, 16)).astype(np.float32)
        groups = np.array([0] * 10 + [1] * 10)
        X_mut = X.copy()
        X_mut[groups == 1] *= 5
        aligned = per_subject_ea(X_mut, groups)
        only_s0 = per_subject_ea(X_mut[groups == 0], groups[groups == 0])
        np.testing.assert_allclose(aligned[groups == 0], only_s0, atol=1e-5)


class TestCSPLeakageDemo(unittest.TestCase):
    def test_leaked_beats_grouped_when_patterns_are_subject_specific(self):
        X, y, groups = make_subject_specific_eeg(
            n_subjects=12, trials_per_class=8, n_channels=8, n_times=64, seed=0
        )
        train, val = leaked_split(y, test_size=0.25, seed=0)
        csp = CSPFixed(n_components=4, reg=1e-3)
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import accuracy_score

        def acc(tr, va):
            feat_tr = csp.fit(X[tr], y[tr]).transform(X[tr])
            feat_va = csp.transform(X[va])
            scaler = StandardScaler()
            clf = SVC(kernel="linear", C=1.0)
            clf.fit(scaler.fit_transform(feat_tr), y[tr])
            return accuracy_score(y[va], clf.predict(scaler.transform(feat_va)))

        leaked = acc(train, val)
        from leakage_diagnostic import grouped_holdout

        g_train, g_val = grouped_holdout(groups, test_size=0.25, seed=0)
        grouped = acc(g_train, g_val)
        self.assertGreater(leaked, 0.7)
        self.assertLess(grouped, leaked - 0.15)


if __name__ == "__main__":
    unittest.main()
