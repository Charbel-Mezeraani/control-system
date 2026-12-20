"""Linear associative memories (Kanaan, Neural Networks, Chapter 2, single-layer networks), implemented from scratch with NumPy.

Notation (course): q stored pairs (a_k, b_k); A in R^(p x q) holds the stored keys as columns, B in R^(m x q) the stored responses, M in R^(m x p) the memory
matrix, and recall is the single linear step  b = M a.
    correlation memory     M_corr = B A^T        (for unit keys M_corr a_j = b_j + v_j with cross-talk v_j = sum_{k != j} b_k (a_k^T a_j); orthonormal keys make v_j = 0 and recall exact.
                                                  For general hetero-association v_j can still vanish if the responses b_k happen to cancel, so orthogonality is sufficient, not necessary)
    pseudo-inverse memory  M_pinv = B A^+        (M_pinv A = B for independent keys, and more generally whenever B kills the null space of A; auto-association B = A always does)
    error correction       M <- M + eta (b_k - M a_k) a_k^T, eta > 0, applied pair by pair (the chapter's iterative rule); for a key of squared length |a_k|^2 one update multiplies
                           that pair's residual by 1 - eta |a_k|^2, so a step is a contraction only for 0 < eta |a_k|^2 < 2 (for unit keys 0 < eta < 2)
Our auto-associative use stores signatures a_j and sets b_j = a_j.

Two extras are labelled as such: Gram-Schmidt/QR orthogonalization (a course alternative, shown to equal the pseudo-inverse projector) and a mask-aware
ridge recall (OUR extension, not a formula from the chapter): it solves for the stored-key mixture using only the observed coordinates of the cue.
"""
from __future__ import annotations

import numpy as np


def unit_columns(X: np.ndarray) -> np.ndarray:
    """Scale every column to unit length (the course's assumption for stored keys). A zero column is an error: it cannot be stored."""
    X = np.asarray(X, dtype=float)
    n = np.linalg.norm(X, axis=0)
    if np.any(n == 0):
        raise ValueError("a stored key has zero length")
    return X / n


def correlation_memory(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """M_corr = B A^T."""
    return np.asarray(B, float) @ np.asarray(A, float).T


# THREE different relative singular-value cutoffs appear in this project (each is a fraction of the largest singular value). They must not be confused:
PINV_DEFAULT_RCOND = 1e-15   # numpy.linalg.pinv with no rcond/rtol argument: singular values <= 1e-15 * sigma_1 are set to zero (documented default of NumPy 2.x)
EXACT_SPAN_RTOL = 1e-10      # OUR diagnostic tolerance (numerical_rank, the "rank-8" memory): far above rounding noise (~1e-15) and far below any genuine singular value of our keys (~1e-2)


def matrix_rank_default_rtol(shape) -> float:
    """The relative tolerance numpy.linalg.matrix_rank uses by default: max(p, q) * machine epsilon (about 6.2e-15 for a 28 x 9 matrix). It is NOT the pinv default."""
    return max(shape) * float(np.finfo(float).eps)


def numerical_rank(A: np.ndarray, rtol: float = EXACT_SPAN_RTOL) -> int:
    """Number of singular values of A larger than rtol * (largest singular value); the default rtol is our diagnostic tolerance EXACT_SPAN_RTOL, not a NumPy default."""
    s = np.linalg.svd(np.asarray(A, float), compute_uv=False)
    return int(np.sum(s > rtol * s[0]))


def pseudo_inverse_memory(A: np.ndarray, B: np.ndarray, rank: int | None = None) -> np.ndarray:
    """M_pinv = B A^+ (numpy.linalg.pinv; with independent columns A^+ = (A^T A)^-1 A^T, the chapter's formula; use that inverse-of-Gram formula only for independent columns).

    rank=None is the plain numpy.linalg.pinv: it sets singular values <= PINV_DEFAULT_RCOND (1e-15) times the largest to zero. This is the chapter baseline.
    rank=r keeps only the r largest singular values of A (a truncated pseudo-inverse, A^+_r = V_r S_r^-1 U_r^T). That is a numerical variation of ours, not a formula of the chapter."""
    A = np.asarray(A, float)
    if rank is None:
        Aplus = np.linalg.pinv(A)
    else:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        r = int(min(rank, len(s)))
        Aplus = (Vt[:r].T / s[:r]) @ U[:, :r].T
    return np.asarray(B, float) @ Aplus


def error_correction_memory(A: np.ndarray, B: np.ndarray, eta: float = 0.5, max_epochs: int = 2000, tol: float = 1e-10, M0: np.ndarray | None = None):
    """The chapter's iterative error correction, started from M = 0 unless M0 is given.

    One epoch visits the pairs k = 0..q-1 in this fixed order and applies  M <- M + eta (b_k - M a_k) a_k^T.  It stops when the training error ||B - M A||_F falls below `tol`
    or after `max_epochs`. Returns (M, history); history has one row per epoch: (epoch, training error, distance to the plain numpy pseudo-inverse memory,
    distance to the pseudo-inverse memory that keeps only the numerically non-zero singular values, i.e. > EXACT_SPAN_RTOL * the largest). The last two are equal when A is well conditioned.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    if eta <= 0:
        raise ValueError("eta must be positive")
    if eta * float(np.max(np.sum(A ** 2, axis=0))) >= 2.0:
        raise ValueError("eta * |a_k|^2 must be below 2 (for unit-length keys: 0 < eta < 2): a single update multiplies the pair's residual by 1 - eta |a_k|^2, so at 2 the residual only changes sign without shrinking, and above 2 it grows")
    p, q = A.shape
    M = np.zeros((B.shape[0], p)) if M0 is None else np.array(M0, float)
    target = pseudo_inverse_memory(A, B)
    target_span = pseudo_inverse_memory(A, B, rank=numerical_rank(A))

    def row(epoch):
        return (epoch, float(np.linalg.norm(B - M @ A)), float(np.linalg.norm(M - target)), float(np.linalg.norm(M - target_span)))

    hist = [row(0)]
    for epoch in range(1, max_epochs + 1):
        for k in range(q):
            M = M + eta * np.outer(B[:, k] - M @ A[:, k], A[:, k])
        hist.append(row(epoch))
        if hist[-1][1] < tol:
            break
    return M, np.array(hist)


def cross_talk(A: np.ndarray, B: np.ndarray, j: int) -> np.ndarray:
    """v_j = sum_{k != j} b_k (a_k^T a_j): what the correlation memory adds to b_j when the keys are not orthogonal (course pp. 8-9)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    g = A.T @ A[:, j]
    g[j] = 0.0
    return B @ g


def gram(A: np.ndarray) -> np.ndarray:
    """A^T A: the matrix whose off-diagonal entries are the key similarities (they are 0 for orthogonal keys)."""
    A = np.asarray(A, float)
    return A.T @ A


def mean_abs_similarity(A: np.ndarray) -> float:
    """Mean absolute cosine similarity between different stored keys."""
    A = unit_columns(A)
    G = np.abs(A.T @ A)
    q = G.shape[0]
    return float((G.sum() - np.trace(G)) / (q * (q - 1))) if q > 1 else 0.0


def gram_schmidt(A: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalization of the columns of A (course p. 10), via an unpivoted QR for numerical stability. Returns Q with Q^T Q = I.
    Q Q^T equals the projector A A^+ only when the columns of A are linearly independent: for dependent columns an unpivoted QR does not give a basis of the actual span."""
    Q, R = np.linalg.qr(np.asarray(A, float))
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s


def masked_ridge_recall(A: np.ndarray, X: np.ndarray, observed: np.ndarray, lam: float) -> np.ndarray:
    """OUR extension (not in the chapter). For cues X (p x n) whose coordinates `observed` (indices) are known, solve for the key mixture c that explains the observed part,
        c = (A_o^T A_o + lam I)^-1 A_o^T x_o,     and return the full reconstruction A c.
    A fixed memory matrix M treats a hidden coordinate as the value 0; this uses the mask instead."""
    A, X = np.asarray(A, float), np.asarray(X, float)
    Ao = A[observed]
    G = np.linalg.solve(Ao.T @ Ao + lam * np.eye(A.shape[1]), Ao.T)
    return A @ (G @ X[observed])
