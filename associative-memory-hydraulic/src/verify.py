"""Numerical checks of the course mathematics. These are VERIFICATIONS of the chapter's formulas, not empirical results.

1. The hand example of the plan: two unit keys, cross-talk 0.6 in the correlation memory, exact recall with the pseudo-inverse.
2. Chapter 2 of Professor Kanaan's course (Neural Networks, "Single-Layer Networks", course PDF), slides 15-18:
   * Exercise 3 (slide 17) with its PRINTED solution (slide 18): correlation memory M = B A^T, the response to the noisy key a3', and the two norms quoted on the slide.
     The slide's rounded numbers are the reference; the code is checked against them. These numbers are transcribed by us: they have NOT yet been compared with the original PDF (see QA_AUDIT.md).
   * Exercise 1 (slide 15): the pseudo-inverse memory of three independent keys and the response to the near-key a = [-0.2, -2.9, 1.1]. The PDF prints no solution for this one,
     so the values here are OUR computation (exact fractions agree with NumPy) and should be re-derived by hand before they are presented as the course's answer.
   Exercise 2 (slide 16, correlation memory, no printed solution) is not reproduced.
2b. Supplemental: Exercice 4 of the final exam, autumn 2021 (control-systems course, ANN part): three keys, three responses, M1 (correlation) and M2 (pseudo-inverse).
   Solved in exact fractions as well as numerically. It comes from the exam PDF, not from the Chapter 2 slides.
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


def chapter2_exercise_3() -> dict:
    """Chapter 2, slide 17 (Exercise 3) and slide 18 (its printed solution). Three UNIT keys of dimension 4, three responses of dimension 3; correlation memory M = B A^T and the
    response to the noisy key a3'. Slide 18 prints M to 3 decimals, M a3' to 4 decimals, and ||b3' - b3|| = 0.288, ||a3' - a3|| = 0.027."""
    r2, r7, r10 = np.sqrt(2), np.sqrt(7), np.sqrt(10)
    A = np.array([[1 / 2, 0, 1 / 2, 1 / r2], [0, -r7 / 3, 1 / 3, 1 / 3], [1 / 2, 1 / 6, 2 / 3, -r10 / 6]]).T          # columns a1, a2, a3
    B = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 0]], float)                                                              # columns b1 = (0,1,1), b2 = (1,1,0), b3 = (1,0,0)
    a3_noisy = np.array([1 / 2, 1 / 6, 2 / 3, -1 / 2])
    M = correlation_memory(A, B)
    b_noisy = M @ a3_noisy
    printed_M = np.array([[0.5, -0.715, 1, -0.194], [0.5, -0.882, 0.833, 1.04], [0.5, 0, 0.5, 0.707]])
    printed_b = np.array([0.8945, 0.1383, 0.2298])
    d_out, d_in = float(np.linalg.norm(b_noisy - B[:, 2])), float(np.linalg.norm(a3_noisy - A[:, 2]))
    # The slide's two norms mix two effects: b3' - b3 = (M a3 - b3) + M (a3' - a3) = [cross-talk already present for the CLEAN key] + [the input perturbation, mapped through M].
    clean_recall_error = float(np.linalg.norm(M @ A[:, 2] - B[:, 2]))             # ||M a3 - b3||: what the correlation memory gets wrong with NO noise at all
    perturbation_only = float(np.linalg.norm(M @ (a3_noisy - A[:, 2])))           # ||M (a3' - a3)||: only the effect of the noise
    perturbation_gain = perturbation_only / d_in                                  # how much M enlarges the perturbation itself (<= the largest singular value of M)
    from_rounded = printed_M @ a3_noisy        # slide 18 multiplies its ROUNDED 3-decimal matrix: that is where 0.8945 (exact arithmetic gives 0.8943) comes from
    return {"A": A.tolist(), "B": B.tolist(), "M_corr": M.tolist(), "response_to_noisy_a3": b_noisy.tolist(), "response_from_rounded_slide_M": from_rounded.tolist(),
            "noise_vector": (b_noisy - B[:, 2]).tolist(), "output_error": d_out, "input_error": d_in,
            "clean_recall_error": clean_recall_error, "perturbation_only_output": perturbation_only, "perturbation_gain": perturbation_gain, "total_to_input_ratio": d_out / d_in,
            "max_gain_of_M": float(np.linalg.norm(M, 2)),
            "printed_M": printed_M.tolist(), "printed_response": printed_b.tolist(), "gram": gram(A).tolist(),
            "checks": {"keys_have_unit_length": bool(np.allclose(np.linalg.norm(A, axis=0), 1)), "M_matches_slide_18": bool(np.allclose(M, printed_M, atol=6e-4)),
                       "response_matches_slide_18_to_3_decimals": bool(np.allclose(b_noisy, printed_b, atol=3e-4)),
                       "slide_response_is_its_rounded_M_times_a3'": bool(np.allclose(np.round(from_rounded, 4), printed_b, atol=1e-12)), "output_error_is_0.288": bool(round(d_out, 3) == 0.288),
                       "input_error_is_0.027": bool(round(d_in, 3) == 0.027), "keys_are_not_orthogonal": bool(not np.allclose(gram(A), np.eye(3))),
                       "total_error_is_clean_error_plus_perturbation": bool(np.allclose(b_noisy - B[:, 2], (M @ A[:, 2] - B[:, 2]) + M @ (a3_noisy - A[:, 2]))),
                       "perturbation_alone_is_smaller_than_the_total_error": bool(perturbation_only < d_out and perturbation_gain <= np.linalg.norm(M, 2) + 1e-12)}}


def chapter2_exercise_1() -> dict:
    """Chapter 2, slide 15 (Exercise 1): pseudo-inverse memory of three independent keys (A is 3 x 3 and invertible, so A^+ = A^-1) and the response to a = [-0.2, -2.9, 1.1], close to a3.
    The PDF prints NO solution: these values are our computation (exact fractions agree with NumPy) and must be re-derived by hand before being quoted as the course's answer."""
    A = [[1, -1, 0], [-1, 0, -3], [0, 2, 1]]                          # columns a1 = (1,-1,0), a2 = (-1,0,2), a3 = (0,-3,1)
    B = [[0, -4, 2], [-1, 0, 0], [0, 1, 0], [3, 0, -3]]               # columns b1 = (0,-1,0,3), b2 = (-4,0,1,0), b3 = (2,0,0,-3)
    An, Bn = np.array(A, float), np.array(B, float)
    M = pseudo_inverse_memory(An, Bn)
    Mx = exact_pseudo_inverse_memory(A, B)
    a = np.array([-0.2, -2.9, 1.1])
    resp = M @ a
    return {"A": A, "B": B, "M_pinv": M.tolist(), "M_exact_fractions": [[str(x) for x in row] for row in Mx], "rank_A": int(np.linalg.matrix_rank(An)), "det_A": float(np.linalg.det(An)),
            "response": resp.tolist(), "distance_to_b3": float(np.linalg.norm(resp - Bn[:, 2])), "input_distance_to_a3": float(np.linalg.norm(a - An[:, 2])),
            "checks": {"keys_are_independent": bool(np.linalg.matrix_rank(An) == 3), "M_recalls_B_exactly": bool(np.allclose(M @ An, Bn)),
                       "exact_fractions_match_numeric": bool(np.allclose(np.array([[float(x) for x in r] for r in Mx]), M))}}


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
    out = {"hand_example": hand_example(), "chapter2_exercise_3": chapter2_exercise_3(), "chapter2_exercise_1": chapter2_exercise_1(), "exam_2021_exercise_4": exam_exercise_2021(), "update_rule": update_rule_check(), "convergence": convergence_check(), "gram_schmidt": gram_schmidt_check()}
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
    e3 = r["chapter2_exercise_3"]
    print("Chapter 2, Exercise 3 (slides 17-18): response to a3' =", [round(x, 4) for x in e3["response_to_noisy_a3"]], "| output error %.3f, input error %.3f" % (e3["output_error"], e3["input_error"]))
    e1 = r["chapter2_exercise_1"]
    print("Chapter 2, Exercise 1 (slide 15, our computation): M =", e1["M_exact_fractions"], "| response to a =", [round(x, 4) for x in e1["response"]])
    e = r["exam_2021_exercise_4"]
    print("Exam 2021, Exercice 4: M1 =", e["M1_correlation"])
    print("Exam 2021, Exercice 4: M2 =", e["M2_exact_fractions"])
