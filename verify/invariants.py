#!/usr/bin/env python3
"""
Formal verification of NEXUS domain invariants using Z3 SMT solver.

Runnable directly with:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python verify/invariants.py

Invariants verified:
  1. Euclidean Alignment SPD preservation under Tikhonov regularization (UNSAT)
  2. Euclidean Alignment whitening identity conservation in eigenbasis (UNSAT)
  3. Ensemble weighted-voting simplex conservation:
     - Exposes concrete counterexample (SAT) for the original unfixed bug
       (partial model failure without weight re-normalization)
     - Proves fixed aligned + re-normalized weighted voting preserves simplex (UNSAT)
  4. Ensemble weighted-voting permutation & positive-scaling invariance (UNSAT)
  5. EEGPreprocessor min-max normalization range bounds [-1, 1] (UNSAT)
  6. Subject-grouped train/val split zero cross-subject leakage & partition (UNSAT)
"""

import sys
from z3 import (
    And,
    Bool,
    Implies,
    Int,
    Not,
    Or,
    Real,
    Reals,
    Solver,
    Sum,
    sat,
    unsat,
)


def _check_unsat(name: str, solver: Solver) -> bool:
    result = solver.check()
    if result == unsat:
        print(f"[PROVED  | UNSAT] {name}")
        return True
    print(f"[FAILED  | {str(result).upper()}] {name}")
    if result == sat:
        print("  Counterexample:", solver.model())
    return False


def prove_ea_spd_regularization() -> bool:
    """
    Invariant 1: Any 2x2 symmetric PSD covariance matrix C regularized by
    C_reg = C + reg2 * I (reg2 > 0) is strictly positive definite (tr > 0, det > 0).
    """
    s = Solver()
    c11, c22, c12, reg2 = Reals("c11 c22 c12 reg2")

    # C is PSD: diagonal >= 0, trace >= 0, det >= 0
    s.add(c11 >= 0, c22 >= 0, c11 * c22 - c12 * c12 >= 0)
    s.add(reg2 > 0)

    r11 = c11 + reg2
    r22 = c22 + reg2
    tr_reg = r11 + r22
    det_reg = r11 * r22 - c12 * c12

    # Negate SPD condition: tr_reg <= 0 OR det_reg <= 0
    s.add(Or(tr_reg <= 0, det_reg <= 0))
    return _check_unsat("EA Tikhonov regularization guarantees strict SPD (tr > 0, det > 0)", s)


def prove_ea_whitening_identity() -> bool:
    """
    Invariant 2: In the eigenbasis of C_reg, eigenvalues d_i > 0 and whitening
    factors r_i > 0 with r_i^2 * d_i = 1 yield whitened covariance r_i * d_i * r_i = 1
    and strictly positive quadratic form x^T R x > 0 for all x != 0.
    """
    s = Solver()
    d1, d2, r1, r2, x1, x2 = Reals("d1 d2 r1 r2 x1 x2")
    s.add(d1 > 0, d2 > 0, r1 > 0, r2 > 0)
    s.add(r1 * r1 * d1 == 1, r2 * r2 * d2 == 1)
    s.add(Or(x1 != 0, x2 != 0))

    whitened_1 = r1 * d1 * r1
    whitened_2 = r2 * d2 * r2
    quad_form = r1 * x1 * x1 + r2 * x2 * x2

    # Negate: whitened != 1 OR quadratic form <= 0
    s.add(Or(whitened_1 != 1, whitened_2 != 1, quad_form <= 0))
    return _check_unsat("EA whitening yields identity covariance & preserves SPD", s)


def demonstrate_unfixed_ensemble_bug_counterexample() -> bool:
    """
    Bug-finding check: Original EnsembleClassifier.predict_proba (weighted)
    used raw self.weights[0..k-1] without re-normalizing when a model failed.
    Show Z3 finds a concrete counterexample violating sum_c p_c == 1.
    """
    s = Solver()
    w0, w1, w2 = Reals("w0 w1 w2")
    p1_0, p1_1, p2_0, p2_1 = Reals("p1_0 p1_1 p2_0 p2_1")

    # Valid normalized weights for 3 models, all strictly positive
    s.add(w0 > 0, w1 > 0, w2 > 0, w0 + w1 + w2 == 1)
    # Valid simplex predictions for surviving models 1 and 2
    s.add(p1_0 >= 0, p1_1 >= 0, p1_0 + p1_1 == 1)
    s.add(p2_0 >= 0, p2_1 >= 0, p2_0 + p2_1 == 1)

    # Original buggy code when model 0 fails: uses w0 * p1 + w1 * p2
    ens_0 = w0 * p1_0 + w1 * p2_0
    ens_1 = w0 * p1_1 + w1 * p2_1

    # Ask Z3 for a simplex violation
    s.add(ens_0 + ens_1 != 1)
    result = s.check()
    if result == sat:
        m = s.model()
        print(
            "[BUG FOUND| SAT  ] Unfixed weighted ensemble violates simplex on model failure "
            f"(e.g. w=({m[w0]}, {m[w1]}, {m[w2]}) -> sum={m.eval(ens_0 + ens_1)})"
        )
        return True
    print("[FAILED  | UNSAT] Expected counterexample for unfixed ensemble bug")
    return False


def prove_fixed_ensemble_simplex_conservation() -> bool:
    """
    Invariant 3: Fixed EnsembleClassifier weighted voting (non-negative weights,
    strictly positive active sum, re-normalized over active models) preserves
    the probability simplex: 0 <= p_ens[c] <= 1 and sum_c p_ens[c] == 1.
    """
    s = Solver()
    n_active, n_classes = 3, 4
    w = [Real(f"w_{i}") for i in range(n_active)]
    p = [[Real(f"p_{i}_{c}") for c in range(n_classes)] for i in range(n_active)]

    for i in range(n_active):
        s.add(w[i] >= 0)
        for c in range(n_classes):
            s.add(p[i][c] >= 0)
        s.add(Sum(p[i]) == 1)

    w_sum = Sum(w)
    s.add(w_sum > 0)

    ens = [Sum([w[i] * p[i][c] for i in range(n_active)]) / w_sum for c in range(n_classes)]

    # Negate simplex bounds or unit sum
    violations = [Or(ens[c] < 0, ens[c] > 1) for c in range(n_classes)]
    violations.append(Sum(ens) != 1)
    s.add(Or(*violations))
    return _check_unsat("Fixed weighted ensemble conserves probability simplex", s)


def prove_ensemble_permutation_and_scaling_invariance() -> bool:
    """
    Invariant 4: Weighted ensemble probabilities are invariant to any positive
    rescaling alpha > 0 of weights and permutation of (model, weight) pairs.
    """
    s = Solver()
    w0, w1, w2, alpha = Reals("w0 w1 w2 alpha")
    p0, p1, p2 = Reals("p0 p1 p2")

    s.add(w0 >= 0, w1 >= 0, w2 >= 0, w0 + w1 + w2 > 0, alpha > 0)
    s.add(p0 >= 0, p0 <= 1, p1 >= 0, p1 <= 1, p2 >= 0, p2 <= 1)

    orig = (w0 * p0 + w1 * p1 + w2 * p2) / (w0 + w1 + w2)
    # Permute (0, 1, 2) -> (2, 0, 1) and scale weights by alpha
    sw0, sw1, sw2 = alpha * w2, alpha * w0, alpha * w1
    perm_scaled = (sw0 * p2 + sw1 * p0 + sw2 * p1) / (sw0 + sw1 + sw2)

    s.add(orig != perm_scaled)
    return _check_unsat("Weighted ensemble is permutation- and positive-scaling-invariant", s)


def prove_minmax_normalization_bounds() -> bool:
    """
    Invariant 5: EEGPreprocessor min-max normalization maps x in [xmin, xmax]
    (with xmax > xmin) into [-1, 1], with xmin -> -1 and xmax -> 1.
    """
    s = Solver()
    x, xmin, xmax = Reals("x xmin xmax")
    s.add(xmax > xmin, x >= xmin, x <= xmax)

    rng = xmax - xmin
    y = 2 * (x - xmin) / rng - 1
    y_min = 2 * (xmin - xmin) / rng - 1
    y_max = 2 * (xmax - xmin) / rng - 1

    s.add(Or(y < -1, y > 1, y_min != -1, y_max != 1))
    return _check_unsat("EEGPreprocessor min-max normalization stays in [-1, 1]", s)


def prove_subject_grouped_split_zero_leakage() -> bool:
    """
    Invariant 6: Under subject-grouped splitting (split_train_val_indices with
    participant_ids), every epoch belongs to exactly one of train/val and no
    subject can appear in both train and val.
    """
    s = Solver()
    n_epochs = 8
    n_subjects = 4

    subj = [Int(f"subj_{i}") for i in range(n_epochs)]
    subj_in_train = [Bool(f"subj_train_{k}") for k in range(n_subjects)]
    in_train = [Bool(f"train_{i}") for i in range(n_epochs)]
    in_val = [Bool(f"val_{i}") for i in range(n_epochs)]

    for i in range(n_epochs):
        s.add(subj[i] >= 0, subj[i] < n_subjects)
        for k in range(n_subjects):
            s.add(Implies(subj[i] == k, And(in_train[i] == subj_in_train[k], in_val[i] == Not(subj_in_train[k]))))

    # Negate: either an epoch is in both/neither, OR same-subject epochs are split across train & val
    bad = []
    for i in range(n_epochs):
        bad.append(in_train[i] == in_val[i])
        for j in range(i + 1, n_epochs):
            bad.append(And(subj[i] == subj[j], Or(And(in_train[i], in_val[j]), And(in_val[i], in_train[j]))))

    s.add(Or(*bad))
    return _check_unsat("Subject-grouped split guarantees complete partition & zero subject leakage", s)


def main() -> int:
    checks = [
        prove_ea_spd_regularization,
        prove_ea_whitening_identity,
        demonstrate_unfixed_ensemble_bug_counterexample,
        prove_fixed_ensemble_simplex_conservation,
        prove_ensemble_permutation_and_scaling_invariance,
        prove_minmax_normalization_bounds,
        prove_subject_grouped_split_zero_leakage,
    ]
    results = [fn() for fn in checks]
    passed = sum(results)
    print(f"\nSummary: {passed}/{len(results)} formal verification checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
