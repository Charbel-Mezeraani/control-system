"""A learned mask-specific linear memory readout: the chapter's error-correction rule applied to the OBSERVED -> HIDDEN parts of the stored associations (an exploratory comparison; NOT the live estimator).

For one known outage mask (observed coordinates O, hidden coordinates H) and the TRAIN-derived stored keys A = [a_1 ... a_q] (unit length, the same keys the rest of the project uses), each stored
pattern gives one association  u_k = a_k[O]  ->  v_k = a_k[H].  A single-layer weight matrix W (|H| x |O|, started from 0) is learned with the Chapter 2 error-correction rule

        W  <-  W + eta (v_k - W u_k) u_k^T ,     pairs visited k = 0 ... q-1 in a fixed order, one epoch = one pass.

At recall only the observed part of a cue is used:  z_H_hat = W z_O.  (The full-pattern memories of the project are auto-associative, B = A; this readout is the observed -> hidden relation
A_O -> A_H and is NOT B = A.)

Relation to the project's mask-aware ridge (src/memory.py::masked_ridge_recall), proved in tests/test_masked_learning.py:
  * ridge:    W_ridge = A_H (A_O^T A_O + lam I)^-1 A_O^T  (the estimate z_H_hat = A_H c with c = (A_O^T A_O + lam I)^-1 A_O^T z_O);
  * it is the exact minimizer of ||A_H - W A_O||_F^2 + lam ||W||_F^2, so training with that penalty to convergence gives the SAME readout, not a better one;
  * error correction from W = 0 without a penalty converges to the minimum-norm interpolant A_H A_O^+ (the lam -> 0 limit of ridge); stopping early acts as a regularizer of the same kind as lam.
So a difference between the learned readout and ridge can only come from the stopping point / learning dynamics, and equivalence is the expected outcome.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from data import feature_indices

# epochs at which the learned weights are recorded and offered to the validation-based stopping choice (a bounded, pre-fixed grid; 0 = the untrained readout, which outputs 0)
EPOCH_GRID = (0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200, 2000)


def masked_associations(A: np.ndarray, observed: np.ndarray, hidden: np.ndarray):
    """(U, V) = (A[O], A[H]): column k is the association u_k -> v_k from stored key k. Uses stored keys only (never a cue, never a hidden measurement)."""
    A = np.asarray(A, float)
    return A[observed], A[hidden]


def check_rate(U: np.ndarray, eta: float) -> None:
    """A single update multiplies pair k's residual by 1 - eta ||u_k||^2, so it is a contraction only for 0 < eta ||u_k||^2 < 2. This is a per-pair sanity check, NOT a proof that the whole
    training (or held-out recall) converges."""
    if eta <= 0:
        raise ValueError("eta must be positive")
    m = float(np.max(np.sum(np.asarray(U, float) ** 2, axis=0)))
    if eta * m >= 2.0:
        raise ValueError(f"eta * max_k ||u_k||^2 = {eta * m:.3g} must be below 2")


def train_error_correction(U: np.ndarray, V: np.ndarray, eta: float, epochs=EPOCH_GRID, record_all: bool = False):
    """Learn W from 0 by the error-correction rule. Returns (snapshots, train_error): snapshots maps every epoch in `epochs` (or every epoch if record_all) to a copy of W, and
    train_error[e] = ||V - W U||_F after epoch e (index 0 = untrained). Deterministic: fixed pair order, no randomness.
    A pair whose observed part u_k is exactly zero gives a zero update (the rule multiplies by u_k^T), so it is left out explicitly; nothing is rescaled."""
    U, V = np.asarray(U, float), np.asarray(V, float)
    check_rate(U, eta)
    q = U.shape[1]
    use = [k for k in range(q) if np.any(U[:, k] != 0.0)]
    W = np.zeros((V.shape[0], U.shape[0]))
    last = max(epochs)
    want = set(range(last + 1)) if record_all else set(epochs)
    snaps = {0: W.copy()} if 0 in want else {}
    err = [float(np.linalg.norm(V - W @ U))]
    for e in range(1, last + 1):
        for k in use:
            W += eta * np.outer(V[:, k] - W @ U[:, k], U[:, k])
        err.append(float(np.linalg.norm(V - W @ U)))
        if e in want:
            snaps[e] = W.copy()
    if not np.all(np.isfinite(W)):
        raise FloatingPointError("the learned readout is not finite")
    return snaps, np.array(err)


def ridge_readout(A: np.ndarray, observed: np.ndarray, hidden: np.ndarray, lam: float) -> np.ndarray:
    """W_ridge = A_H (A_O^T A_O + lam I)^-1 A_O^T, the matrix that masked_ridge_recall applies to the observed part of a cue (hidden rows only)."""
    A = np.asarray(A, float)
    Ao, Ah = A[observed], A[hidden]
    return Ah @ np.linalg.solve(Ao.T @ Ao + lam * np.eye(A.shape[1]), Ao.T)


def pinv_readout(A: np.ndarray, observed: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """The minimum-norm interpolant A_H A_O^+ (the lam -> 0 limit of ridge, and what unpenalized error correction converges to)."""
    A = np.asarray(A, float)
    return A[hidden] @ np.linalg.pinv(A[observed])


def penalized_gradient_readout(U: np.ndarray, V: np.ndarray, lam: float, steps: int = 200000, tol: float = 1e-13) -> np.ndarray:
    """Full-batch gradient descent from W = 0 on ||V - W U||_F^2 + lam ||W||_F^2 (the penalty that makes the learned readout equal ridge). Used only to demonstrate the equivalence."""
    U, V = np.asarray(U, float), np.asarray(V, float)
    L = 2.0 * (np.linalg.norm(U, 2) ** 2 + lam)                      # Lipschitz constant of the gradient
    W = np.zeros((V.shape[0], U.shape[0]))
    for _ in range(steps):
        g = 2.0 * ((W @ U - V) @ U.T + lam * W)
        W_new = W - g / L
        if np.linalg.norm(W_new - W) < tol:
            return W_new
        W = W_new
    return W


def recall(W: np.ndarray, cue: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Hidden standardized coordinates from the OBSERVED part of cues (p x n) only: W @ cue[observed]. Nothing at the hidden positions is read."""
    return W @ np.asarray(cue, float)[observed]


# ------------------------------------------------------------------------------------------------ validation-only selection (shared by the experiment and by the model bundle)
def k1_validation_cues(S):
    """The one-sensor subset of the shared validation cues: (mask index, hidden idx, observed idx, cue, hidden targets). 14 masks x noise 0 and 0.5."""
    pats = S.patterns(1)
    hid_of = [tuple(feature_indices(S.names, p)) for p in pats]
    out = []
    Zt = S.Z["val"].T
    for h, obs, X in S.validation_cues():
        if len(h) == 2:
            out.append((hid_of.index(tuple(h)), h, obs, X, Zt[h]))
    assert len(out) == 28
    return out


def fit_choice(S, etas) -> dict:
    """Validation-only selection. Returns the chosen (eta, epochs), ridge lambda re-tuned on the same cues, and the whole validation grid."""
    cues = k1_validation_cues(S)
    masks = {}
    for m, h, obs, X, Th in cues:
        masks.setdefault(m, (h, obs))
    snaps = {}                                                    # (eta, mask) -> {epoch: W}
    for eta in etas:
        for m, (h, obs) in masks.items():
            U, V = masked_associations(S.A, obs, h)
            snaps[(eta, m)] = train_error_correction(U, V, eta, EPOCH_GRID)[0]
    grid = []
    for eta in etas:
        for T in EPOCH_GRID:
            mse = float(np.mean([np.mean((snaps[(eta, m)][T] @ X[obs] - Th) ** 2) for m, h, obs, X, Th in cues]))
            grid.append({"eta": eta, "epochs": T, "val_mse": mse, "val_rmse": float(np.sqrt(mse))})
    best = min(grid, key=lambda g: (g["val_mse"], g["epochs"], g["eta"]))          # ties: fewer epochs, then smaller eta (deterministic)
    lam_rows = []
    for lam in S.cfg["ridge_lambda_grid"]:
        mse = float(np.mean([np.mean((ridge_readout(S.A, obs, h, lam) @ X[obs] - Th) ** 2) for m, h, obs, X, Th in cues]))
        lam_rows.append((mse, lam))
    lam_k1 = min(lam_rows)[1]
    return {"eta": best["eta"], "epochs": best["epochs"], "val_rmse_lms": best["val_rmse"], "lam_k1": lam_k1, "val_rmse_ridge_k1": float(np.sqrt(min(lam_rows)[0])), "grid": grid, "snaps": snaps}




def readout_weights(S, choice: dict) -> np.ndarray:
    """The selected readouts for every one-sensor mask, stacked in model sensor order: shape (14, 2, 26). They come from the stored TRAIN-derived keys only (the snapshots were trained in fit_choice)."""
    return np.stack([choice["snaps"][(choice["eta"], mi)][choice["epochs"]] for mi in range(len(S.patterns(1)))])


def learned_identity(A: np.ndarray, eta: float, epochs: int, W: np.ndarray) -> str:
    """A short reproducible identity of the trained readouts: the stored keys, the rule's settings and the weights themselves."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(A, float).tobytes())
    h.update(json.dumps({"rule": "error-correction", "eta": float(eta), "epochs": int(epochs)}).encode())
    h.update(np.ascontiguousarray(W, float).tobytes())
    return h.hexdigest()[:12]
