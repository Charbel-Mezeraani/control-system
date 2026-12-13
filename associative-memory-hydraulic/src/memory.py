"""Linear associative memories (Kanaan, Neural Networks, Chapter 2, single-layer networks), implemented from scratch with NumPy.

Notation (course): q stored pairs (a_k, b_k); A in R^(p x q) holds the stored keys as columns, B in R^(m x q) the stored responses, M in R^(m x p) the memory
matrix, and recall is the single linear step  b = M a.
    correlation memory     M_corr = B A^T        (exact only when the keys are orthonormal; otherwise cross-talk v_j = sum_{k != j} b_k (a_k^T a_j))
    pseudo-inverse memory  M_pinv = B A^+        (exact clean recall, M_pinv A = B, when the keys are linearly independent)
    error correction       M <- M + eta (b_k - M a_k) a_k^T, eta > 0, applied pair by pair (the chapter's iterative rule)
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


def pseudo_inverse_memory(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """M_pinv = B A^+ (numpy.linalg.pinv; with independent columns A^+ = (A^T A)^-1 A^T)."""
    return np.asarray(B, float) @ np.linalg.pinv(np.asarray(A, float))


def error_correction_memory(A: np.ndarray, B: np.ndarray, eta: float = 0.5, max_epochs: int = 2000, tol: float = 1e-10, M0: np.ndarray | None = None):
    """The chapter's iterative error correction, started from M = 0 unless M0 is given.

    One epoch visits the pairs k = 0..q-1 in this fixed order and applies  M <- M + eta (b_k - M a_k) a_k^T.  It stops when the training error ||B - M A||_F falls below `tol`
    or after `max_epochs`. Returns (M, history) where history has one row per epoch: training error, and the distance to the pseudo-inverse memory.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    if eta <= 0:
        raise ValueError("eta must be positive")
    p, q = A.shape
    M = np.zeros((B.shape[0], p)) if M0 is None else np.array(M0, float)
    target = pseudo_inverse_memory(A, B)
    hist = [(0, float(np.linalg.norm(B - M @ A)), float(np.linalg.norm(M - target)))]
    for epoch in range(1, max_epochs + 1):
        for k in range(q):
            M = M + eta * np.outer(B[:, k] - M @ A[:, k], A[:, k])
        hist.append((epoch, float(np.linalg.norm(B - M @ A)), float(np.linalg.norm(M - target))))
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
    """Classical Gram-Schmidt orthonormalization of the columns of A (course p. 10), via QR for numerical stability. Returns Q with Q^T Q = I."""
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
