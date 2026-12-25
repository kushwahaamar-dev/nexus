#!/usr/bin/env python3
"""Leaked trial split vs subject-grouped split on PhysioNet EEGMMIDB.

This does not use the competition data. It runs on
the original ODC-BY PhysioNet motor-movement recordings: 4-class real movement
(left fist / right fist / both fists / both feet), which is the primary-task
analogue. Absolute accuracy is not the 76.66% number. The delta is.

CSP+SVM is the result. EEGNet is a second check, not an ensemble search.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FS = 160
N_TIMES = 656
N_CHANNELS = 64
LABELS = ("left_hand", "right_hand", "both_hands", "both_feet")
RUNS_LR = (3, 7, 11)  # T1 left fist, T2 right fist
RUNS_UD = (5, 9, 13)  # T1 both fists, T2 both feet
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
CACHE_NAME = "eegmmidb_real4class.npz"


def leaked_split(y, test_size=0.15, seed=42):
    idx = np.arange(len(y))
    train, val = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=seed
    )
    return train, val


def grouped_holdout(groups, test_size=0.2, seed=42):
    subjects = np.unique(groups)
    rng = np.random.default_rng(seed)
    subjects = rng.permutation(subjects)
    n_val = max(1, int(round(len(subjects) * test_size)))
    val_subj = subjects[:n_val]
    train = np.flatnonzero(~np.isin(groups, val_subj))
    val = np.flatnonzero(np.isin(groups, val_subj))
    return train, val


def grouped_kfold(groups, n_splits=5):
    dummy = np.zeros(len(groups))
    return list(GroupKFold(n_splits=n_splits).split(dummy, dummy, groups))


def subject_overlap(groups, train, val):
    return int(len(set(groups[train]) & set(groups[val])))


def trial_zscore(X):
    mu = X.mean(axis=2, keepdims=True)
    sd = X.std(axis=2, keepdims=True) + 1e-8
    return ((X - mu) / sd).astype(np.float32)


def _whitening_matrix(cov, reg=1e-4):
    n = cov.shape[0]
    cov = 0.5 * (cov + cov.T) + reg * np.eye(n, dtype=cov.dtype)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-8, None)
    W = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    return np.asarray(W.real, dtype=np.float32)


def _trial_covs(X):
    Xc = X - X.mean(axis=2, keepdims=True)
    n_t = X.shape[2]
    return np.einsum("nct,ndt->ncd", Xc, Xc) / n_t


def global_ea(X, reg=1e-4):
    covs = _trial_covs(X)
    W = _whitening_matrix(covs.mean(axis=0), reg=reg)
    return np.einsum("cd,ndt->nct", W, X).astype(np.float32)


def per_subject_ea(X, groups, reg=1e-4):
    out = np.empty_like(X)
    for g in np.unique(groups):
        idx = groups == g
        Xg = X[idx]
        W = _whitening_matrix(_trial_covs(Xg).mean(axis=0), reg=reg)
        out[idx] = np.einsum("cd,ndt->nct", W, Xg)
    return out.astype(np.float32)


def make_subject_specific_eeg(
    n_subjects=12,
    trials_per_class=8,
    n_channels=8,
    n_times=64,
    n_classes=4,
    seed=0,
):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_times, endpoint=False)
    wave = np.sin(2 * np.pi * 10 * t).astype(np.float32)
    Xs, ys, gs = [], [], []
    for s in range(n_subjects):
        patterns = rng.normal(size=(n_classes, n_channels)).astype(np.float32)
        for c in range(n_classes):
            for _ in range(trials_per_class):
                noise = rng.normal(scale=0.25, size=(n_channels, n_times)).astype(
                    np.float32
                )
                Xs.append(patterns[c][:, None] * wave + noise)
                ys.append(c)
                gs.append(s)
    return np.stack(Xs), np.asarray(ys), np.asarray(gs)


class CSPFixed:
    """Pairwise CSP, same idea as train_final_push.py."""

    def __init__(self, n_components=8, reg=1e-4):
        self.n_components = n_components
        self.reg = reg
        self.filters = {}

    def fit(self, X, y):
        classes = np.unique(y)
        n_channels = X.shape[1]
        n_each = max(1, min(self.n_components // 2, n_channels // 2))
        self.filters = {}
        for i, c1 in enumerate(classes):
            for c2 in classes[i + 1 :]:
                cov1 = _trial_covs(X[y == c1]).mean(axis=0)
                cov2 = _trial_covs(X[y == c2]).mean(axis=0)
                cov1 = cov1 + self.reg * np.eye(n_channels)
                cov2 = cov2 + self.reg * np.eye(n_channels)
                try:
                    from scipy.linalg import eigh

                    eigvals, eigvecs = eigh(cov1, cov1 + cov2)
                    order = np.argsort(eigvals)
                    selected = np.concatenate([order[:n_each], order[-n_each:]])
                    self.filters[(int(c1), int(c2))] = eigvecs[:, selected]
                except Exception:
                    self.filters[(int(c1), int(c2))] = np.eye(n_channels)[
                        :, : 2 * n_each
                    ]
        return self

    def transform(self, X):
        feats = []
        for W in self.filters.values():
            filtered = np.einsum("ct,ncs->nts", W, X)
            var = np.clip(filtered.var(axis=2), 1e-10, None)
            feats.append(np.log(var))
        return np.concatenate(feats, axis=1)


def evaluate_csp(X, y, train, val, n_components=8):
    Xtr = trial_zscore(X[train])
    Xva = trial_zscore(X[val])
    csp = CSPFixed(n_components=n_components, reg=1e-4)
    ftr = csp.fit(Xtr, y[train]).transform(Xtr)
    fva = csp.transform(Xva)
    scaler = StandardScaler()
    clf = SVC(kernel="rbf", C=10, gamma="scale")
    clf.fit(scaler.fit_transform(np.nan_to_num(ftr)), y[train])
    pred = clf.predict(scaler.transform(np.nan_to_num(fva)))
    return {
        "acc": float(accuracy_score(y[val], pred)),
        "balanced_acc": float(balanced_accuracy_score(y[val], pred)),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
    }


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def load_physionet_real4class(data_root: Path, max_subjects: int | None = None):
    cache_name = (
        CACHE_NAME
        if max_subjects is None
        else f"eegmmidb_real4class_s{max_subjects}.npz"
    )
    cache = data_root / cache_name
    if cache.exists():
        z = np.load(cache)
        print(f"Loaded cache {cache}  X={z['X'].shape}")
        return z["X"], z["y"], z["groups"]

    X_list, y_list, g_list = [], [], []
    subjects = range(1, 110 if max_subjects is None else (max_subjects + 1))
    for subj in subjects:
        try:
            n_added = _load_one_subject(subj, data_root, X_list, y_list, g_list)
            if n_added:
                print(f"  S{subj:03d}: {n_added} trials")
        except Exception as exc:
            print(f"  S{subj:03d}: skip ({type(exc).__name__}: {exc})")

    if not X_list:
        raise RuntimeError(
            f"No PhysioNet trials loaded from {data_root}. "
            "Wait for the download to finish, then rerun."
        )

    X = np.concatenate(X_list).astype(np.float32)
    y = np.concatenate(y_list)
    groups = np.concatenate(g_list)
    data_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, groups=groups)
    print(f"Cached {cache}  X={X.shape}  subjects={len(np.unique(groups))}")
    return X, y, groups


def _load_one_subject(subj, data_root, X_list, y_list, g_list):
    from mne import Epochs, concatenate_raws, events_from_annotations
    from mne.datasets import eegbci
    from mne.io import read_raw_edf

    added = 0
    for runs, mapping in (
        (RUNS_LR, {1: 0, 2: 1}),
        (RUNS_UD, {1: 2, 2: 3}),
    ):
        fnames = eegbci.load_data(
            subj, list(runs), path=data_root, update_path=False, verbose="error"
        )
        raws = [
            read_raw_edf(f, preload=True, stim_channel="auto", verbose="error")
            for f in fnames
        ]
        raw = concatenate_raws(raws)
        eegbci.standardize(raw)
        raw.pick("eeg")
        if raw.info["nchan"] < N_CHANNELS:
            return 0
        raw.pick(raw.ch_names[:N_CHANNELS])
        if raw.info["sfreq"] != FS:
            raw.resample(FS, verbose="error")
        raw.filter(4.0, 40.0, fir_design="firwin", verbose="error")
        events, _ = events_from_annotations(
            raw, event_id={"T1": 1, "T2": 2}, verbose="error"
        )
        if len(events) == 0:
            continue
        epochs = Epochs(
            raw,
            events,
            event_id={"T1": 1, "T2": 2},
            tmin=0.0,
            tmax=N_TIMES / FS,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            verbose="error",
        )
        data = epochs.get_data(copy=False)
        if data.shape[-1] < N_TIMES:
            continue
        data = data[:, :N_CHANNELS, :N_TIMES].astype(np.float32)
        codes = epochs.events[:, 2]
        labels = np.array([mapping[int(c)] for c in codes], dtype=np.int64)
        X_list.append(data)
        y_list.append(labels)
        g_list.append(np.full(len(labels), subj, dtype=np.int64))
        added += len(labels)
    return added


def train_eegnet(Xtr, ytr, Xva, yva, epochs=20, patience=6, seed=42, groups_tr=None):
    import sys
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    sys.path.insert(0, str(Path(__file__).parent))
    from models.eegnet import EEGNet

    # Epoch selection and early stopping use a slice of the training data, so
    # the evaluation fold is only scored once, at the end.
    if groups_tr is None:
        fit_idx, sel_idx = leaked_split(ytr, test_size=0.15, seed=seed)
    else:
        fit_idx, sel_idx = grouped_holdout(groups_tr, test_size=0.15, seed=seed)
    Xsel, ysel = Xtr[sel_idx], ytr[sel_idx]
    Xtr, ytr = Xtr[fit_idx], ytr[fit_idx]

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = EEGNet(
        n_channels=Xtr.shape[1],
        n_timepoints=Xtr.shape[2],
        n_classes=int(ytr.max()) + 1,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    train_loader = DataLoader(
        TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
        batch_size=32,
        shuffle=True,
    )
    Xva_t = torch.tensor(Xva, device=device)
    Xsel_t = torch.tensor(Xsel, device=device)
    ysel_t = torch.tensor(ysel, device=device)
    best_acc = -1.0
    best_state = None
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xsel_t).argmax(1)
            acc = float((pred == ysel_t).float().mean().cpu())
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"    eegnet epoch {epoch:02d}  sel_acc={acc:.3f}  best={best_acc:.3f}")
        if stale >= patience:
            print(f"    early stop at {epoch}")
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(1).cpu().numpy()
    return {
        "acc": float(accuracy_score(yva, pred)),
        "balanced_acc": float(balanced_accuracy_score(yva, pred)),
        "best_sel_acc": float(best_acc),
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "device": device,
    }


def _summarize_folds(folds):
    accs = [f["acc"] for f in folds]
    bals = [f["balanced_acc"] for f in folds]
    mean, std = _mean_std(accs)
    bmean, bstd = _mean_std(bals)
    return {
        "acc_mean": mean,
        "acc_std": std,
        "balanced_acc_mean": bmean,
        "balanced_acc_std": bstd,
        "folds": folds,
    }


def run_csp_suite(X, y, groups, n_splits):
    results = {}
    train, val = leaked_split(y, test_size=0.15, seed=42)
    overlap = subject_overlap(groups, train, val)
    print(f"\nCSP leaked split: train={len(train)} val={len(val)} subject_overlap={overlap}")

    t0 = time.time()
    results["leaked_no_ea"] = evaluate_csp(X, y, train, val)
    results["leaked_no_ea"]["subject_overlap"] = overlap
    print(f"  leaked, no EA:           {results['leaked_no_ea']['acc']:.4f}")

    X_global = global_ea(X)
    results["leaked_global_ea"] = evaluate_csp(X_global, y, train, val)
    results["leaked_global_ea"]["subject_overlap"] = overlap
    print(f"  leaked, global EA:       {results['leaked_global_ea']['acc']:.4f}")

    X_subj = per_subject_ea(X, groups)
    grouped_no, grouped_ea = [], []
    for fold_i, (tr, va) in enumerate(grouped_kfold(groups, n_splits=n_splits), start=1):
        ov = subject_overlap(groups, tr, va)
        assert ov == 0, ov
        r0 = evaluate_csp(X, y, tr, va)
        r1 = evaluate_csp(X_subj, y, tr, va)
        r0["subject_overlap"] = ov
        r1["subject_overlap"] = ov
        grouped_no.append(r0)
        grouped_ea.append(r1)
        print(
            f"  fold {fold_i}/{n_splits}  grouped no-EA={r0['acc']:.4f}  "
            f"per-subject EA={r1['acc']:.4f}"
        )

    results["grouped_no_ea"] = _summarize_folds(grouped_no)
    results["grouped_per_subject_ea"] = _summarize_folds(grouped_ea)
    results["seconds"] = round(time.time() - t0, 1)
    print(
        f"  grouped, no EA:          {results['grouped_no_ea']['acc_mean']:.4f} "
        f"± {results['grouped_no_ea']['acc_std']:.4f}"
    )
    print(
        f"  grouped, per-subject EA: {results['grouped_per_subject_ea']['acc_mean']:.4f} "
        f"± {results['grouped_per_subject_ea']['acc_std']:.4f}"
    )
    return results


def run_eegnet_suite(X, y, groups, epochs, n_splits):
    results = {}
    train, val = leaked_split(y, test_size=0.15, seed=42)
    overlap = subject_overlap(groups, train, val)
    print(f"\nEEGNet leaked split: train={len(train)} val={len(val)} subject_overlap={overlap}")
    X_global = trial_zscore(global_ea(X))
    t0 = time.time()
    results["leaked_global_ea"] = train_eegnet(
        X_global[train], y[train], X_global[val], y[val], epochs=epochs
    )
    results["leaked_global_ea"]["subject_overlap"] = overlap
    print(f"  leaked, global EA:       {results['leaked_global_ea']['acc']:.4f}")

    X_subj = trial_zscore(per_subject_ea(X, groups))
    folds = []
    for fold_i, (tr, va) in enumerate(grouped_kfold(groups, n_splits=n_splits), start=1):
        print(f"  grouped fold {fold_i}/{n_splits}")
        r = train_eegnet(
            X_subj[tr], y[tr], X_subj[va], y[va], epochs=epochs, groups_tr=groups[tr]
        )
        r["subject_overlap"] = subject_overlap(groups, tr, va)
        folds.append(r)
        print(f"    acc={r['acc']:.4f}")
    results["grouped_per_subject_ea"] = _summarize_folds(folds)
    results["seconds"] = round(time.time() - t0, 1)
    print(
        f"  grouped, per-subject EA: {results['grouped_per_subject_ea']['acc_mean']:.4f} "
        f"± {results['grouped_per_subject_ea']['acc_std']:.4f}"
    )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--csp-folds", type=int, default=5)
    parser.add_argument("--eegnet-folds", type=int, default=3)
    parser.add_argument("--eegnet-epochs", type=int, default=20)
    parser.add_argument("--skip-eegnet", action="store_true")
    parser.add_argument("--max-subjects", type=int, default=None)
    args = parser.parse_args()

    out = args.out or (Path(__file__).parent / "leakage_results" / "leakage_diagnostic.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    print("Loading PhysioNet EEGMMIDB (real movement, 4-class)...")
    X, y, groups = load_physionet_real4class(args.data_root, max_subjects=args.max_subjects)
    print(
        f"X={X.shape}  subjects={len(np.unique(groups))}  "
        f"class counts={np.bincount(y, minlength=4).tolist()}"
    )

    payload = {
        "dataset": "PhysioNet EEGMMIDB real-movement 4-class (runs 3,5,7,9,11,13)",
        "license": "ODC-BY 1.0",
        "note": (
            "Run on public PhysioNet data, not the competition data. "
            "Do not compare absolute accuracy to 76.66%. "
            "The leaked-vs-grouped delta is the result."
        ),
        "n_trials": int(len(y)),
        "n_subjects": int(len(np.unique(groups))),
        "n_channels": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "class_counts": {name: int(c) for name, c in zip(LABELS, np.bincount(y, minlength=4))},
        "claimed_validation_acc": 0.7666,
    }

    payload["csp_svm"] = run_csp_suite(X, y, groups, n_splits=args.csp_folds)
    leaked = payload["csp_svm"]["leaked_global_ea"]["acc"]
    grouped = payload["csp_svm"]["grouped_per_subject_ea"]["acc_mean"]
    payload["csp_svm"]["delta_leaked_minus_grouped"] = float(leaked - grouped)

    if not args.skip_eegnet:
        payload["eegnet"] = run_eegnet_suite(
            X, y, groups, epochs=args.eegnet_epochs, n_splits=args.eegnet_folds
        )
        payload["eegnet"]["delta_leaked_minus_grouped"] = float(
            payload["eegnet"]["leaked_global_ea"]["acc"]
            - payload["eegnet"]["grouped_per_subject_ea"]["acc_mean"]
        )

    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out}")
    print_table(payload)


def print_table(payload):
    csp = payload["csp_svm"]
    print("\n========== leaked vs grouped ==========")
    print(f"dataset: {payload['dataset']}")
    print(f"n={payload['n_trials']} trials, {payload['n_subjects']} subjects")
    print()
    print(f"{'condition':<32} {'acc':>8}")
    print(f"{'CSP leaked, no EA':<32} {csp['leaked_no_ea']['acc']:>8.4f}")
    print(f"{'CSP leaked, global EA (bug)':<32} {csp['leaked_global_ea']['acc']:>8.4f}")
    print(
        f"{'CSP grouped, no EA':<32} {csp['grouped_no_ea']['acc_mean']:>8.4f} "
        f"± {csp['grouped_no_ea']['acc_std']:.4f}"
    )
    print(
        f"{'CSP grouped, per-subject EA':<32} {csp['grouped_per_subject_ea']['acc_mean']:>8.4f} "
        f"± {csp['grouped_per_subject_ea']['acc_std']:.4f}"
    )
    print(f"{'CSP delta (leaked EA - grouped EA)':<32} {csp['delta_leaked_minus_grouped']:>8.4f}")
    if "eegnet" in payload:
        eeg = payload["eegnet"]
        print(f"{'EEGNet leaked, global EA':<32} {eeg['leaked_global_ea']['acc']:>8.4f}")
        print(
            f"{'EEGNet grouped, per-subject EA':<32} {eeg['grouped_per_subject_ea']['acc_mean']:>8.4f} "
            f"± {eeg['grouped_per_subject_ea']['acc_std']:.4f}"
        )
        print(
            f"{'EEGNet delta (leaked - grouped)':<32} {eeg['delta_leaked_minus_grouped']:>8.4f}"
        )
    print("=======================================")


if __name__ == "__main__":
    main()
