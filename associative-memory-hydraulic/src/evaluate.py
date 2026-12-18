"""Experiments: recovering simulated missing or noisy sensor readings with the chapter's linear associative memories, against honest baselines.

Protocol (fixed in config.json; see the note there: the repository history cannot show whether it was fixed before the test cycles were first looked at):
  * cycles are split into train / validation / test BEFORE scaling; the scaler and the stored signatures use training cycles only;
  * the stored signatures are k-means centroids of the standardized training cycles of each pump state (q = k_per_state x pump states); A = unit-length columns, B = A;
  * on held-out cycles, a hidden sensor hides BOTH its mean and its standard deviation; the fixed-matrix methods receive 0 for hidden features (the training mean);
  * every method sees exactly the same corrupted cues; the clean standardized vector is the target and is never used to build or choose anything;
  * errors are in standardized units: masked-feature RMSE and MAE (only for k >= 1 hidden sensors) and full-vector RMSE.
Methods: zero fill (training mean), nearest stored signature (using the observed coordinates), correlation memory B A^T, pseudo-inverse memory B A^+, the chapter's error-correction
memory, and (OUR extension, labelled) a mask-aware ridge recall whose lambda is tuned on validation cycles only.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from data import Standardizer, corrupt, feature_indices, nearest_training_cycles, split_grouped, split_random, stored_signatures
from memory import (EXACT_SPAN_RTOL, PINV_DEFAULT_RCOND, correlation_memory, error_correction_memory, gram, masked_ridge_recall, matrix_rank_default_rtol, mean_abs_similarity, numerical_rank,
                    pseudo_inverse_memory, unit_columns)

METHODS = ["zero_fill", "nearest_prototype", "correlation", "pseudo_inverse", "error_correction", "masked_ridge"]
LABELS = {"zero_fill": "Zero fill (training mean)", "nearest_prototype": "Nearest stored signature", "correlation": "Correlation memory B A^T", "pseudo_inverse": "Pseudo-inverse memory B A^+",
          "error_correction": "Error-correction memory", "masked_ridge": "Mask-aware ridge (our extension)"}


class Setup:
    """One seed, one split type, one number of stored signatures: everything fitted on training cycles only."""

    def __init__(self, feats: dict, cfg: dict, seed: int, split: str = "random", k_per_state: int | None = None, blend: float = 0.0, keys: str = "centroid"):
        """keys='centroid' (the main experiments): the stored signatures are k-means centroids of the training cycles of each pump state.
        keys='real_cycle' (key-choice comparison only): each centroid is replaced by the nearest unused real TRAINING cycle of the same pump state (data.nearest_training_cycles)."""
        self.feats, self.cfg, self.seed, self.keys, self.split = feats, cfg, seed, keys, split
        X, prof = feats["X"], feats["profile"]
        self.names, self.sensors = feats["names"], feats["sensors"]
        ratios = tuple(cfg["split_ratios"])
        self.idx = split_random(prof[:, 2], seed, ratios) if split == "random" else split_grouped(prof, seed, ratios)
        self.scaler = Standardizer().fit(X[self.idx["train"]])
        self.Z = {part: self.scaler.transform(X[ix]) for part, ix in self.idx.items()}
        self.pump = {part: prof[ix, 2] for part, ix in self.idx.items()}
        k = cfg["k_per_state"] if k_per_state is None else k_per_state
        P, self.state, self.sizes = stored_signatures(self.Z["train"], self.pump["train"], k, seed)
        self.key_rows = None                                     # rows of Z['train'] used as stored keys (real-cycle keys only)
        if keys == "real_cycle":
            P, self.key_rows = nearest_training_cycles(self.Z["train"], self.pump["train"], P, self.state)
        elif keys != "centroid":
            raise ValueError("keys must be 'centroid' or 'real_cycle'")
        if blend > 0:                                           # controlled similarity: pull every stored signature towards the common mean
            P = P * (1 - blend) + blend * P.mean(axis=1, keepdims=True)
        self.P = P                                               # pre-normalization signatures (nearest-signature baseline)
        self.A = unit_columns(P)                                 # stored keys, unit length
        self.M_corr = correlation_memory(self.A, self.A)
        self.M_pinv = pseudo_inverse_memory(self.A, self.A)
        self.M_ec, self.ec_history = error_correction_memory(self.A, self.A, eta=cfg["eta"], max_epochs=cfg["max_epochs"], tol=cfg["tol"])
        self.lam = None
        self.p, self.q = self.A.shape
        self._val_cues = None

    def facts(self) -> dict:
        s = np.linalg.svd(self.A, compute_uv=False)
        rel = s / s[0]
        mr_cut = matrix_rank_default_rtol(self.A.shape)                             # numpy.linalg.matrix_rank's default relative tolerance, max(p, q) * eps (about 6.2e-15)
        M_span = pseudo_inverse_memory(self.A, self.A, rank=numerical_rank(self.A))
        G = gram(self.A)
        off = G[~np.eye(self.q, dtype=bool)]
        return {"p": self.p, "q": self.q, "rank_A": int(np.linalg.matrix_rank(self.A)), "cond_A": float(s[0] / s[-1]), "mean_abs_similarity": mean_abs_similarity(self.A),
                "mean_signed_similarity": float(off.mean()), "min_signed_similarity": float(off.min()),
                "max_abs_similarity": float(np.abs(G - np.eye(self.q)).max()),
                "stored_key_recall_error": {"correlation": float(np.linalg.norm(self.M_corr @ self.A - self.A)), "pseudo_inverse": float(np.linalg.norm(self.M_pinv @ self.A - self.A)),
                                            "pseudo_inverse_numerical_rank": float(np.linalg.norm(M_span @ self.A - self.A)), "error_correction": float(np.linalg.norm(self.M_ec @ self.A - self.A))},
                "ec_epochs": int(self.ec_history[-1, 0]), "ec_final_training_error": float(self.ec_history[-1, 1]),
                "ec_distance_to_pinv": float(self.ec_history[-1, 2]), "ec_distance_to_pinv_numerical_rank": float(self.ec_history[-1, 3]),
                # numerical structure of the stored keys: they are dependent by construction (see data.stored_signatures), so "rank q" is decided by rounding noise
                # the three cutoffs, all relative to sigma_1: plain numpy pinv (rcond 1e-15), matrix_rank's default (max(p,q) eps), our diagnostic tolerance (1e-10)
                "sigma_rel": [float(x) for x in rel], "pinv_rcond": PINV_DEFAULT_RCOND, "matrix_rank_rtol": mr_cut, "diagnostic_rtol": EXACT_SPAN_RTOL,
                "sigma_min_over_pinv_rcond": float(rel[-1] / PINV_DEFAULT_RCOND), "sigma_min_over_matrix_rank_rtol": float(rel[-1] / mr_cut),
                "pinv_keeps": int(np.sum(rel > PINV_DEFAULT_RCOND)), "matrix_rank_keeps": int(np.sum(rel > mr_cut)), "numerical_rank": numerical_rank(self.A),
                "dependence_residual": float(np.linalg.norm(self.P @ self.sizes) / np.sum(self.sizes * np.linalg.norm(self.P, axis=0))), "cluster_sizes": [int(x) for x in self.sizes],
                "singleton_clusters": int(np.sum(self.sizes == 1)), "pinv_spurious_direction_norm": float(np.linalg.norm(self.M_pinv - M_span, 2)),
                "counts": {k: int(len(v)) for k, v in self.idx.items()}}

    def reconstruct(self, Zc: np.ndarray, hidden: np.ndarray, sigma: float, rng, methods=METHODS) -> dict:
        obs = np.setdiff1d(np.arange(self.p), hidden)
        X = corrupt(Zc, hidden, sigma, rng)
        out = {"zero_fill": X}
        if "nearest_prototype" in methods:
            d = ((X[obs][:, :, None] - self.P[obs][:, None, :]) ** 2).sum(axis=0)
            out["nearest_prototype"] = self.P[:, d.argmin(axis=1)]
        out["correlation"] = self.M_corr @ X
        out["pseudo_inverse"] = self.M_pinv @ X
        out["error_correction"] = self.M_ec @ X
        if "masked_ridge" in methods and self.lam is not None:
            out["masked_ridge"] = masked_ridge_recall(self.A, X, obs, self.lam)
        return out

    def patterns(self, k: int):
        return [() ] if k == 0 else list(itertools.combinations(self.sensors, k))

    def validation_cues(self) -> list:
        """The tuning set shared by EVERY candidate setting (lambda, singular-value cutoff): one- and two-sensor faults at noise 0 and 0.5 on VALIDATION cycles.
        Built once and cached, so each candidate is scored on identical noisy cues and identical hidden-sensor masks. Returns a list of (hidden, observed, cue)."""
        if self._val_cues is None:
            rng = np.random.default_rng(self.seed + 1000)
            cues = []
            for k in (1, 2):
                for sigma in (0.0, 0.5):
                    for pat in self.patterns(k):
                        h = feature_indices(self.names, pat)
                        cues.append((h, np.setdiff1d(np.arange(self.p), h), corrupt(self.Z["val"], h, sigma, rng)))
            self._val_cues = cues
        return self._val_cues

    def _validation_error(self, recall) -> float:
        """Mean squared error on the hidden features over the shared tuning set; recall(X, observed) -> reconstruction (p x n)."""
        Zt = self.Z["val"].T
        return float(np.mean([np.mean((recall(X, obs)[h] - Zt[h]) ** 2) for h, obs, X in self.validation_cues()]))

    def tune_lambda(self) -> float:
        """Mask-aware ridge lambda: chosen on VALIDATION cycles only. Every candidate is evaluated on the identical cues and masks (validation_cues)."""
        best, best_err = None, np.inf
        for lam in self.cfg["ridge_lambda_grid"]:
            e = self._validation_error(lambda X, obs, lam=lam: masked_ridge_recall(self.A, X, obs, lam))
            if e < best_err:
                best, best_err = lam, e
        self.lam = best
        return best

    def tune_rank(self, grid) -> int:
        """Truncated pseudo-inverse: the number of singular values to keep, chosen on VALIDATION cycles only, on the same shared cues as lambda."""
        best, best_err = None, np.inf
        for r in grid:
            M = pseudo_inverse_memory(self.A, self.A, rank=r)
            e = self._validation_error(lambda X, obs, M=M: M @ X)
            if e < best_err:
                best, best_err = r, e
        return best


def score(rec: np.ndarray, Zc: np.ndarray, hidden: np.ndarray) -> dict:
    err = rec - Zc.T
    out = {"full_rmse": float(np.sqrt(np.mean(err ** 2)))}
    if len(hidden):
        eh = err[hidden]
        out.update(masked_rmse=float(np.sqrt(np.mean(eh ** 2))), masked_mae=float(np.mean(np.abs(eh))), _sq=float(np.sum(eh ** 2)), _abs=float(np.sum(np.abs(eh))), _n=int(eh.size))
    return out


def evaluate(setup: Setup, part: str, k: int, sigma: float, seed_offset: int = 0, pats=None) -> dict:
    """Pool every (test cycle, hidden-sensor pattern) of `k` hidden sensors (or only the given patterns); return per-method pooled errors."""
    rng = np.random.default_rng(setup.seed * 7919 + 17 + seed_offset)
    Zc = setup.Z[part]
    acc = {m: {"sq": 0.0, "abs": 0.0, "n": 0, "full_sq": 0.0, "full_n": 0} for m in METHODS}
    for pat in (setup.patterns(k) if pats is None else pats):
        h = feature_indices(setup.names, pat)
        for m, rec in setup.reconstruct(Zc, h, sigma, rng).items():
            err = rec - Zc.T
            a = acc[m]
            a["full_sq"] += float(np.sum(err ** 2)); a["full_n"] += err.size
            if len(h):
                a["sq"] += float(np.sum(err[h] ** 2)); a["abs"] += float(np.sum(np.abs(err[h]))); a["n"] += int(err[h].size)
    rows = {}
    for m, a in acc.items():
        if a["full_n"] == 0:
            continue
        rows[m] = {"full_rmse": float(np.sqrt(a["full_sq"] / a["full_n"])), "masked_rmse": float(np.sqrt(a["sq"] / a["n"])) if a["n"] else None,
                   "masked_mae": float(a["abs"] / a["n"]) if a["n"] else None}
    return rows


def masked_rmse_for_memory(S: Setup, M: np.ndarray, part: str, k: int, sigma: float) -> float:
    """Pooled hidden-feature RMSE of a plain linear memory M (p x p) over every k-sensor pattern, on exactly the cues that evaluate() uses (same RNG seeding and order)."""
    rng = np.random.default_rng(S.seed * 7919 + 17)
    Zc = S.Z[part]
    sq = n = 0
    for pat in S.patterns(k):
        h = feature_indices(S.names, pat)
        e = (M @ corrupt(Zc, h, sigma, rng))[h] - Zc.T[h]
        sq += float(np.sum(e ** 2)); n += e.size
    return float(np.sqrt(sq / n))


def cutoff_experiment(S: Setup, rank_grid) -> list:
    """Singular-value cutoff of the pseudo-inverse memory B A^+ (a numerical variation, NOT a chapter formula). The plain numpy pseudo-inverse is the chapter baseline and is
    reported unchanged; each candidate keeps only the r largest singular values of A. The rank is chosen on VALIDATION cycles (the same shared cues as lambda); test errors are
    reported for every candidate, so the whole curve is visible and nothing is hidden behind the selection."""
    chosen = S.tune_rank(rank_grid)
    rows = []
    for r in [None] + list(rank_grid):
        M = pseudo_inverse_memory(S.A, S.A, rank=r)
        rows.append({"seed": S.seed, "variant": "chapter_pinv" if r is None else f"rank_{r}", "rank_requested": np.nan if r is None else r,
                     "rank_kept": int(np.linalg.matrix_rank(M, tol=0.5)), "val_rmse": float(np.sqrt(S._validation_error(lambda X, obs, M=M: M @ X))),
                     "test_k1": masked_rmse_for_memory(S, M, "test", 1, 0.0), "test_k2": masked_rmse_for_memory(S, M, "test", 2, 0.0),
                     "test_k1_noise0.5": masked_rmse_for_memory(S, M, "test", 1, 0.5), "selected": r is not None and r == chosen})
    return rows


def run_experiments(feats: dict, cfg: dict, log=print) -> dict:
    recs, facts, cutoff_rows = [], [], []

    def add(exp, seed, split, k, sigma, q, extra, rows):
        for m, r in rows.items():
            recs.append({"experiment": exp, "seed": seed, "split": split, "k_hidden": k, "sigma": sigma, "q": q, "method": m, **extra, **r})

    for seed in cfg["seeds"]:
        log(f"seed {seed}: main experiment (random split)")
        S = Setup(feats, cfg, seed, "random")
        S.tune_lambda()
        facts.append({"seed": seed, "split": "random", "lambda": S.lam, **S.facts()})
        for k in cfg["main_missing"]:
            add("main", seed, "random", k, 0.0, S.q, {}, evaluate(S, "test", k, 0.0))
        cutoff_rows += cutoff_experiment(S, cfg["pinv_rank_grid"])
        for pat in S.patterns(1):                                # which sensors are hardest to recover
            add("per_sensor", seed, "random", 1, 0.0, S.q, {"sensor": pat[0]}, evaluate(S, "test", 1, 0.0, pats=[pat]))
        for sigma in cfg["noise_levels"]:
            for k in (0, 1):
                add("noise", seed, "random", k, sigma, S.q, {}, evaluate(S, "test", k, sigma))
        # the number of stored signatures
        for kps in cfg["q_sweep_k_per_state"]:
            Sq = Setup(feats, cfg, seed, "random", k_per_state=kps)
            Sq.tune_lambda()
            f = Sq.facts()
            add("q_sweep", seed, "random", 1, 0.0, Sq.q, {"mean_similarity": f["mean_abs_similarity"], "cond_A": f["cond_A"]}, evaluate(Sq, "test", 1, 0.0))
        # controlled key similarity
        for t in cfg["similarity_blend"]:
            Sb = Setup(feats, cfg, seed, "random", blend=t)
            Sb.tune_lambda()
            f = Sb.facts()
            add("similarity", seed, "random", 1, 0.0, Sb.q, {"blend": t, "mean_similarity": f["mean_abs_similarity"], "cond_A": f["cond_A"]}, evaluate(Sb, "test", 1, 0.0))
        # grouped operating conditions
        log(f"seed {seed}: grouped split")
        G = Setup(feats, cfg, seed, "grouped")
        G.tune_lambda()
        facts.append({"seed": seed, "split": "grouped", "lambda": G.lam, **G.facts()})
        for k in cfg["main_missing"]:
            add("grouped", seed, "grouped", k, 0.0, G.q, {}, evaluate(G, "test", k, 0.0))
    df = pd.DataFrame(recs)

    # learning curves (seed 0): the chapter's error-correction rule for several learning rates
    S0 = Setup(feats, cfg, cfg["seeds"][0], "random")
    curves = {}
    for eta in cfg["eta_grid"]:
        _, h = error_correction_memory(S0.A, S0.A, eta=eta, max_epochs=cfg["max_epochs"], tol=cfg["tol"])
        curves[str(eta)] = h.tolist()
    S0.tune_lambda()
    fail = failure_case(S0)
    return {"records": df, "cutoff": pd.DataFrame(cutoff_rows), "facts": facts, "curves": curves, "failure": fail, "gram": gram(S0.A).tolist(), "names": S0.names, "sensors": S0.sensors, "lambda_seed0": S0.lam,
            "counts_by_pump": {part: {int(s): int((S0.pump[part] == s).sum()) for s in np.unique(S0.pump[part])} for part in S0.pump}}


def failure_case(S: Setup) -> dict:
    """The (test cycle, one hidden sensor) where the nearest stored signature beats the pseudo-inverse memory by the most, plus how often that happens."""
    rng = np.random.default_rng(12345)
    Zc = S.Z["test"]
    M_span = pseudo_inverse_memory(S.A, S.A, rank=numerical_rank(S.A))     # the same memory without the rounding-noise direction
    worst = {"gap": -np.inf}
    wins = wins_span = total = 0
    for pat in S.patterns(1):
        h = feature_indices(S.names, pat)
        rec = S.reconstruct(Zc, h, 0.0, rng)
        rec_span = M_span @ rec["zero_fill"]                                 # zero_fill is the cue itself
        e_pinv = np.sqrt(np.mean((rec["pseudo_inverse"][h] - Zc.T[h]) ** 2, axis=0))
        e_span = np.sqrt(np.mean((rec_span[h] - Zc.T[h]) ** 2, axis=0))
        e_near = np.sqrt(np.mean((rec["nearest_prototype"][h] - Zc.T[h]) ** 2, axis=0))
        wins += int(np.sum(e_near < e_pinv)); wins_span += int(np.sum(e_near < e_span)); total += len(e_pinv)
        i = int(np.argmax(e_pinv - e_near))
        if e_pinv[i] - e_near[i] > worst["gap"]:
            worst = {"gap": float(e_pinv[i] - e_near[i]), "cycle_in_test": i, "sensor": pat[0], "hidden_features": [S.names[j] for j in h], "clean": Zc.T[h, i].tolist(),
                     "pseudo_inverse": rec["pseudo_inverse"][h, i].tolist(), "nearest_prototype": rec["nearest_prototype"][h, i].tolist(), "zero_fill": rec["zero_fill"][h, i].tolist(),
                     "pseudo_inverse_numerical_rank": rec_span[h, i].tolist(), "rmse_pinv": float(e_pinv[i]), "rmse_nearest": float(e_near[i]), "rmse_pinv_numerical_rank": float(e_span[i]),
                     "rmse_zero_fill": float(np.sqrt(np.mean(Zc.T[h, i] ** 2))),
                     "norm_cue": float(np.linalg.norm(rec["zero_fill"][:, i])), "norm_pinv_output": float(np.linalg.norm(rec["pseudo_inverse"][:, i])),
                     "norm_clean": float(np.linalg.norm(Zc.T[:, i]))}
    worst["median_norm_test_cycle"] = float(np.median(np.linalg.norm(Zc, axis=1)))
    worst["nearest_beats_pinv_share"] = wins / total
    worst["nearest_beats_pinv_numerical_rank_share"] = wins_span / total
    return worst


PAIRS = [("pseudo_inverse", "nearest_prototype"), ("error_correction", "pseudo_inverse"), ("masked_ridge", "nearest_prototype"), ("masked_ridge", "pseudo_inverse"),
         ("pseudo_inverse", "correlation"), ("pseudo_inverse", "zero_fill"), ("nearest_prototype", "zero_fill"), ("correlation", "zero_fill")]


def paired_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-seed paired differences (method A minus method B; negative = A has the smaller error). With 5 seeds this is a description of consistency, not a significance test."""
    rows = []
    cases = [("main", "random", 1, 0.0, "masked_rmse"), ("main", "random", 2, 0.0, "masked_rmse"), ("main", "random", 0, 0.0, "full_rmse"), ("main", "random", 1, 0.0, "full_rmse"),
             ("grouped", "grouped", 1, 0.0, "masked_rmse"), ("grouped", "grouped", 2, 0.0, "masked_rmse"), ("noise", "random", 1, 1.0, "masked_rmse"), ("noise", "random", 0, 1.0, "full_rmse")]
    for exp, split, k, sigma, metric in cases:
        d = df[(df.experiment == exp) & (df.split == split) & (df.k_hidden == k) & (df.sigma == sigma)]
        wide = d.pivot_table(index="seed", columns="method", values=metric)
        for a, b in PAIRS:
            if a in wide and b in wide:
                diff = (wide[a] - wide[b]).to_numpy()
                rows.append({"experiment": exp, "split": split, "k_hidden": k, "sigma": sigma, "metric": metric, "A": a, "B": b, "mean_diff_A_minus_B": float(diff.mean()),
                             "std_diff": float(diff.std(ddof=1)), "seeds_where_A_is_better": int((diff < 0).sum()), "n_seeds": int(len(diff))})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across seeds of every error measure."""
    keys = ["experiment", "split", "k_hidden", "sigma", "q", "method"] + [c for c in ("blend", "sensor") if c in df]
    g = df.groupby(keys, dropna=False)
    out = g[["masked_rmse", "masked_mae", "full_rmse"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    for c in ("mean_similarity", "cond_A"):
        if c in df:
            out[c] = g[c].mean()
    return out.reset_index()
