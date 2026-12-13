"""Numerical checks of the course mathematics. These are VERIFICATIONS of the chapter's formulas, not empirical results.

1. The hand example of the plan: two unit keys, cross-talk 0.6 in the correlation memory, exact recall with the pseudo-inverse.
2. A professor-written exercise: Exercice 4 of the final exam, autumn 2021 (control-systems course, ANN part): three keys, three responses, M1 (correlation) and
   M2 (pseudo-inverse). Solved here in exact fractions as well as numerically. (The Chapter 2 slides are not available to us; this exercise comes from the exam PDF.)
3. The error-correction rule on one pair, and its convergence towards the pseudo-inverse memory.
4. Gram-Schmidt: the orthogonalized memory Q Q^T equals A A^+ (so it is not a separate new model).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from memory import (correlation_memory, cross_talk, error_correction_memory, gram, gram_schmidt, pseudo_inverse_memory)


def _frac_inverse(G: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(G)
    a = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(G)]
    for c in range(n):
        piv = next(r for r in range(c, n) if a[r][c] != 0)
        a[c], a[piv] = a[piv], a[c]
        d = a[c][c]
        a[c] = [x / d for x in a[c]]
        for r in range(n):
            if r != c and a[r][c] != 0:
                f = a[r][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c])]
    return [row[n:] for row in a]


def exact_pseudo_inverse_memory(A: list[list[int]], B: list[list[int]]) -> list[list[Fraction]]:
    """M2 = B (A^T A)^-1 A^T in exact fractions (valid when the columns of A are independent)."""
    p, q = len(A), len(A[0])
    At = [[Fraction(A[i][j]) for i in range(p)] for j in range(q)]
    G = [[sum(At[i][k] * Fraction(A[k][j]) for k in range(p)) for j in range(q)] for i in range(q)]
    Gi = _frac_inverse(G)
    Aplus = [[sum(Gi[i][k] * At[k][j] for k in range(q)) for j in range(p)] for i in range(q)]
    return [[sum(Fraction(B[i][k]) * Aplus[k][j] for k in range(q)) for j in range(p)] for i in range(len(B))]


def hand_example() -> dict:
    A = np.array([[1.0, 0.6], [0.0, 0.8], [0.0, 0.0]])          # a1 = (1,0,0), a2 = (0.6,0.8,0): unit length
    B = np.array([[1.0, 0.0], [0.0, 1.0]])                        # b1 = (1,0), b2 = (0,1)
    Mc, Mp = correlation_memory(A, B), pseudo_inverse_memory(A, B)
    return {"A": A.tolist(), "B": B.tolist(), "M_corr": Mc.tolist(), "M_pinv": Mp.tolist(), "corr_recall_a1": (Mc @ A[:, 0]).tolist(), "pinv_recall_a1": (Mp @ A[:, 0]).tolist(),
            "cross_talk_on_a1": cross_talk(A, B, 0).tolist(), "gram": gram(A).tolist(),
            "checks": {"unit_length": bool(np.allclose(np.linalg.norm(A, axis=0), 1)), "corr_recall_is_(1,0.6)": bool(np.allclose(Mc @ A[:, 0], [1, 0.6])),
                       "pinv_recall_is_exact": bool(np.allclose(Mp @ A, B)), "cross_talk_is_0.6": bool(np.allclose(cross_talk(A, B, 0), [0, 0.6]))}}


def exam_exercise_2021() -> dict:
    A = [[0, 0, 1], [1, 0, 0], [0, 1, 1], [0, 1, 0]]               # columns a1 = (0,1,0,0), a2 = (0,0,1,1), a3 = (1,0,1,0)
    B = [[-1, 0, 1], [0, 1, -1], [1, -1, 1]]                       # columns b1 = (-1,0,1), b2 = (0,1,-1), b3 = (1,-1,1)
    An, Bn = np.array(A, float), np.array(B, float)
    M1, M2 = correlation_memory(An, Bn), pseudo_inverse_memory(An, Bn)
    M2x = exact_pseudo_inverse_memory(A, B)
    return {"A": A, "B": B, "M1_correlation": M1.tolist(), "M2_pseudo_inverse": M2.tolist(), "M2_exact_fractions": [[str(x) for x in row] for row in M2x],
            "rank_A": int(np.linalg.matrix_rank(An)), "gram": gram(An).tolist(), "M1_recall": (M1 @ An).tolist(), "M2_recall": (M2 @ An).tolist(),
            "checks": {"A_has_independent_columns": bool(np.linalg.matrix_rank(An) == 3), "M2_recalls_B_exactly": bool(np.allclose(M2 @ An, Bn)),
                       "M1_does_not_recall_B": bool(not np.allclose(M1 @ An, Bn)), "exact_fractions_match_numeric": bool(np.allclose(np.array([[float(x) for x in r] for r in M2x]), M2))}}


def update_rule_check() -> dict:
    """On one stored pair with a unit-length key and eta = 1 the update makes the pair exact in one step; with eta = 0.5 it halves the error."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=5)
    a /= np.linalg.norm(a)
    b = rng.normal(size=3)
    M0 = rng.normal(size=(3, 5))
    out = {}
    for eta in (1.0, 0.5):
        M1 = M0 + eta * np.outer(b - M0 @ a, a)
        out[f"eta_{eta}"] = {"error_before": float(np.linalg.norm(b - M0 @ a)), "error_after": float(np.linalg.norm(b - M1 @ a)), "ratio": float(np.linalg.norm(b - M1 @ a) / np.linalg.norm(b - M0 @ a))}
    out["checks"] = {"eta_1_is_exact": bool(out["eta_1.0"]["error_after"] < 1e-12), "eta_0.5_halves_error": bool(abs(out["eta_0.5"]["ratio"] - 0.5) < 1e-12)}
    return out


def convergence_check() -> dict:
    """Auto-association with independent unit keys: error correction from M = 0 approaches the pseudo-inverse projector A A^+."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(12, 5))
    A /= np.linalg.norm(A, axis=0)
    M, hist = error_correction_memory(A, A, eta=0.5, max_epochs=5000, tol=1e-12)
    P = A @ np.linalg.pinv(A)
    return {"epochs": int(hist[-1, 0]), "final_training_error": float(hist[-1, 1]), "distance_to_pinv": float(np.linalg.norm(M - P)), "checks": {"converged": bool(hist[-1, 1] < 1e-10), "equals_pinv_projector": bool(np.linalg.norm(M - P) < 1e-8)}}


def gram_schmidt_check() -> dict:
    rng = np.random.default_rng(2)
    A = rng.normal(size=(10, 4))
    A /= np.linalg.norm(A, axis=0)
    Q = gram_schmidt(A)
    return {"orthonormal": bool(np.allclose(Q.T @ Q, np.eye(4))), "same_span_projector_as_pinv": bool(np.allclose(Q @ Q.T, A @ np.linalg.pinv(A))), "max_difference": float(np.abs(Q @ Q.T - A @ np.linalg.pinv(A)).max())}


def run_all() -> dict:
    out = {"hand_example": hand_example(), "exam_2021_exercise_4": exam_exercise_2021(), "update_rule": update_rule_check(), "convergence": convergence_check(), "gram_schmidt": gram_schmidt_check()}
    flat = []
    for k, v in out.items():
        flat += list(v["checks"].values()) if "checks" in v else [v["orthonormal"], v["same_span_projector_as_pinv"]]
    out["all_checks_pass"] = bool(all(flat))
    out["n_checks"] = len(flat)
    return out


if __name__ == "__main__":
    import json
    r = run_all()
    print(json.dumps({k: v for k, v in r.items() if k in ("all_checks_pass", "n_checks")}))
    e = r["exam_2021_exercise_4"]
    print("M1 =", e["M1_correlation"])
    print("M2 =", e["M2_exact_fractions"])
