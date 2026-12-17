"""Data layer: the UCI 'Condition monitoring of hydraulic systems' cycles, per-sensor features, leakage-safe splits and the stored signatures.

Provenance: UCI Machine Learning Repository, dataset 447 (Helwig, Pignanelli, Schuetze), 2205 laboratory cycles of 60 s. Each sensor file has one row per cycle.
The dataset has no naturally missing values: every missing or noisy reading in our experiments is SIMULATED on held-out clean cycles.

Rules kept here: the scaler is fitted on TRAINING cycles only; splits are made before scaling and before choosing prototypes; the virtual sensors CE, CP, SE are
excluded from the missing-physical-sensor claim; a hidden sensor hides BOTH its mean and its standard deviation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PHYSICAL = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
VIRTUAL = ["CE", "CP", "SE"]
PROFILE_COLS = ["cooler", "valve", "pump", "accumulator", "stable"]


def read_matrix(path: str | Path) -> np.ndarray:
    """One sensor file: tab-separated, one row per cycle."""
    import pandas as pd
    return pd.read_csv(path, sep="\t", header=None, dtype=np.float64, engine="c").to_numpy()


def extract_features(raw_dir: str | Path, out_npz: str | Path, sensors: list[str] = PHYSICAL) -> dict:
    """Mean and standard deviation of every physical sensor in every cycle -> features X (n x 2*len(sensors)), plus the condition profile. Cached as .npz."""
    raw_dir = Path(raw_dir)
    prof = np.loadtxt(raw_dir / "profile.txt", dtype=float)
    cols, names = [], []
    for s in sensors:
        m = read_matrix(raw_dir / f"{s}.txt")
        if m.shape[0] != prof.shape[0]:
            raise ValueError(f"{s}.txt has {m.shape[0]} cycles but profile.txt has {prof.shape[0]}: the rows do not align")
        if not np.isfinite(m).all():
            raise ValueError(f"{s}.txt contains missing or non-finite values")
        cols += [m.mean(axis=1), m.std(axis=1)]
        names += [f"{s}_mean", f"{s}_std"]
    X = np.stack(cols, axis=1)
    np.savez_compressed(out_npz, X=X, names=np.array(names), profile=prof, sensors=np.array(sensors), samples=np.array([read_matrix(raw_dir / f"{s}.txt").shape[1] for s in sensors[:1]]))
    return {"cycles": int(X.shape[0]), "features": int(X.shape[1])}


def load_features(npz_path: str | Path) -> dict:
    z = np.load(npz_path, allow_pickle=False)
    return {"X": z["X"], "names": [str(n) for n in z["names"]], "profile": z["profile"], "sensors": [str(s) for s in z["sensors"]]}


def feature_indices(names: list[str], hidden_sensors) -> np.ndarray:
    """Indices of the features (mean and std) that belong to the hidden sensors."""
    hs = set(hidden_sensors)
    return np.array([i for i, n in enumerate(names) if n.rsplit("_", 1)[0] in hs], dtype=int)


# ------------------------------------------------------------------------------------------------ splits
def _fractions(ratios):
    tr, va, te = ratios
    if abs(tr + va + te - 1) > 1e-9:
        raise ValueError("split ratios must sum to 1")
    return tr, va, te


def split_random(pump: np.ndarray, seed: int, ratios=(0.6, 0.2, 0.2)) -> dict:
    """Ordinary cycle split, stratified by the pump-leakage state so every state appears in train, validation and test."""
    tr, va, te = _fractions(ratios)
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for state in np.unique(pump):
        idx = rng.permutation(np.flatnonzero(pump == state))
        n_tr, n_va = int(round(tr * len(idx))), int(round(va * len(idx)))
        parts["train"].append(idx[:n_tr])
        parts["val"].append(idx[n_tr:n_tr + n_va])
        parts["test"].append(idx[n_tr + n_va:])
    return {k: np.sort(np.concatenate(v)) for k, v in parts.items()}


def split_grouped(profile: np.ndarray, seed: int, ratios=(0.6, 0.2, 0.2)) -> dict:
    """Grouped split: whole operating conditions (cooler, valve, pump, accumulator) go to one part only, so a test cycle's exact condition never occurs in training.
    Each pump state is split separately so every pump state still occurs in all three parts."""
    tr, va, te = _fractions(ratios)
    rng = np.random.default_rng(seed)
    cond = [tuple(r[:4]) for r in profile]
    pump = profile[:, 2]
    parts = {"train": [], "val": [], "test": []}
    for state in np.unique(pump):
        groups = sorted({c for c, p in zip(cond, pump) if p == state})
        order = [groups[i] for i in rng.permutation(len(groups))]
        n = sum(1 for c, p in zip(cond, pump) if p == state)
        got = {"train": 0, "val": 0}
        assign = {}
        for g in order:
            size = sum(1 for c, p in zip(cond, pump) if c == g and p == state)
            if got["train"] < tr * n:
                assign[g] = "train"; got["train"] += size
            elif got["val"] < va * n:
                assign[g] = "val"; got["val"] += size
            else:
                assign[g] = "test"
        for i, (c, p) in enumerate(zip(cond, pump)):
            if p == state:
                parts[assign[c]].append(i)
    return {k: np.sort(np.array(v, dtype=int)) for k, v in parts.items()}


# ------------------------------------------------------------------------------------------------ scaling and stored signatures
class Standardizer:
    """Mean and standard deviation of each feature, fitted on TRAINING cycles only."""

    def fit(self, X_train: np.ndarray) -> "Standardizer":
        self.mean_ = X_train.mean(axis=0)
        self.std_ = X_train.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def inverse(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.std_ + self.mean_


def stored_signatures(Z_train: np.ndarray, pump_train: np.ndarray, k_per_state: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q = k_per_state x (number of pump states) representative TRAINING signatures: k-means centroids of the standardized training cycles of each pump state.
    Returns (P, state, size) with P of shape (p, q), the pre-normalization signatures (kept for the nearest-prototype baseline), and the number of training cycles in each cluster.

    Note for the mathematics: the scaler is fitted on the training cycles, so the cycle-weighted mean of the whole training set is 0, and a k-means centroid is the mean of its
    cluster. Hence sum_j size_j * P[:, j] = 0 if every centroid equals the mean of its final members (k-means stops at a tolerance, so this holds up to a small residual, which Setup.facts
    measures). For the unit-length keys A[:, j] = P[:, j] / |P[:, j]| the same relation reads sum_j size_j |P[:, j]| A[:, j] = 0: the weights are size_j |P_j|, not size_j.
    The stored signatures are therefore linearly DEPENDENT by construction (see Setup.facts)."""
    from sklearn.cluster import KMeans
    cols, states, sizes = [], [], []
    for state in np.unique(pump_train):
        Zs = Z_train[pump_train == state]
        k = min(k_per_state, len(Zs))
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Zs)
        counts = np.bincount(km.labels_, minlength=k)
        for c, n in zip(km.cluster_centers_, counts):
            cols.append(c)
            states.append(state)
            sizes.append(int(n))
    return np.stack(cols, axis=1), np.array(states), np.array(sizes)


def nearest_training_cycles(Z_train: np.ndarray, pump_train: np.ndarray, P: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real-cycle keys: for each stored centroid (column j of P, in order) the nearest TRAINING cycle of the same pump state (Euclidean distance in the standardized features)
    that no earlier column has taken. Returns (P_real, index), P_real of shape (p, q) with one actual training cycle per column and index the rows of Z_train used.
    Only training cycles are touched, so nothing about validation or test cycles can enter the stored keys."""
    taken: set[int] = set()
    cols, idx = [], []
    for j in range(P.shape[1]):
        cand = np.flatnonzero(pump_train == state[j])
        d = ((Z_train[cand] - P[:, j]) ** 2).sum(axis=1)
        for t in np.argsort(d, kind="stable"):
            if int(cand[t]) not in taken:
                taken.add(int(cand[t]))
                cols.append(Z_train[cand[t]])
                idx.append(int(cand[t]))
                break
        else:
            raise ValueError(f"no unused training cycle of pump state {state[j]} is left for stored key {j}")
    return np.stack(cols, axis=1), np.array(idx)


# ------------------------------------------------------------------------------------------------ simulated faults
def corrupt(Z: np.ndarray, hidden: np.ndarray, noise_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Cues (p x n) from clean standardized cycles Z (n x p): Gaussian noise of standard deviation `noise_sigma` (standardized units) on the observed features, and the hidden
    features set to 0 (the training mean after standardization: the fixed-matrix methods cannot tell a hidden reading from a normal one, which is why the mask is kept)."""
    X = Z.T.copy()
    if noise_sigma > 0:
        X += rng.normal(0.0, noise_sigma, size=X.shape)
    if len(hidden):
        X[hidden, :] = 0.0
    return X


def make_synthetic_raw(out: str | Path, cycles: int = 240, samples: int = 20, seed: int = 0) -> None:
    """A SYNTHETIC stand-in with the same file layout, for the unit tests only. It is never used for any reported result."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cooler, valve, pump, acc = rng.choice([3, 20, 100], cycles), rng.choice([100, 90, 80, 73], cycles), rng.choice([0, 1, 2], cycles), rng.choice([130, 115, 100, 90], cycles)
    stable = rng.choice([0, 1], cycles)
    np.savetxt(out / "profile.txt", np.stack([cooler, valve, pump, acc, stable], axis=1), fmt="%d", delimiter="\t")
    latent = np.stack([pump, (valve - 90) / 10, (cooler - 40) / 40, (acc - 110) / 20], axis=1).astype(float)
    for j, s in enumerate(PHYSICAL):
        w = rng.normal(size=4)
        level = latent @ w + rng.normal(0, 0.1, cycles)
        n = samples if s not in ("FS1", "FS2") else samples
        m = level[:, None] + rng.normal(0, 0.05 * (1 + j % 3), size=(cycles, n))
        np.savetxt(out / f"{s}.txt", m, fmt="%.5f", delimiter="\t")


def config_hash(cfg: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
