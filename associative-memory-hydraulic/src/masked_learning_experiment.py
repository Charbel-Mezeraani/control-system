"""EXPLORATORY comparison: the learned mask-specific error-correction readout (src/masked_learning.py) against the project's mask-aware ridge and the Chapter 2 memories.

    python src/masked_learning_experiment.py          # about 5-10 minutes; writes results/masked_learning_*.csv/json and results/figures/masked_learning_curve.png

Protocol (the same as the main experiments; nothing in the old pipeline is changed):
  * seeds, ordinary and grouped splits, scaler, nine stored patterns / unit keys A, test cues and noise draws are exactly those of evaluate.evaluate() (same random stream and mask order); the learned
    readout, ridge and every Chapter 2 memory are scored on the SAME cues, all 14 one-sensor masks, hidden coordinates = the sensor's mean and std;
  * the learned readout for each mask is trained from W = 0 on the nine stored TRAIN-derived associations A[O] -> A[H]; its learning rate (config eta_grid) and stopping epoch (a fixed grid) are chosen on
    VALIDATION cycles only, one choice per seed and split, on the one-sensor subset of the shared validation cues (Setup.validation_cues: the same cycles, masks and noise draws that the ridge lambda search
    uses). The project's ridge lambda (tuned on the one- and two-sensor cues) is kept as the baseline, and ridge is also re-tuned on exactly the one-sensor subset ("ridge_k1") so that both candidates
    are selected on identical validation problems;
  * test targets are used only to score, after the choice is frozen; these test cohorts were already used by earlier experiments, so everything here is exploratory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import corrupt, feature_indices, load_features  # noqa: E402
from evaluate import Setup  # noqa: E402
from masked_learning import EPOCH_GRID, fit_choice, masked_associations, pinv_readout, recall, ridge_readout, train_error_correction  # noqa: E402
from selective import calibrate_threshold, nearest_score  # noqa: E402

RES = ROOT / "results"
PRESSURE_FLOOR = -1.01325                      # the project's assumed post-hoc floor (src/recovery.py); used only to count how many estimates policy v2 would flag
BASELINES = ["zero_fill", "nearest_prototype", "correlation", "pseudo_inverse", "error_correction", "masked_ridge"]
NEW = ["ridge_k1", "lms_selected", "lms_converged"]
ALL_METHODS = BASELINES + NEW


def _floor_flag(sensor: str, mean_phys: np.ndarray) -> np.ndarray:
    return (mean_phys < PRESSURE_FLOOR) if sensor.startswith("PS") else np.zeros(mean_phys.shape, bool)


def test_cases(S: Setup, ch: dict, sigma: float, want_cases: bool = False):
    """Score every method on the test cues exactly as evaluate.evaluate() builds them. Returns pooled squared error per method, per-sensor errors and (optionally) the per-case table."""
    rng = np.random.default_rng(S.seed * 7919 + 17)
    Zc = S.Z["test"]
    pats = S.patterns(1)
    pooled = {m: {"sq": 0.0, "n": 0} for m in ALL_METHODS}
    per_sensor, cases, diffs = [], [], {"sq_diff": 0.0, "sq_ridge": 0.0, "n": 0}
    stored_err = {k: [] for k in ("lms_selected", "ridge_all", "ridge_k1", "lms_converged")}
    for mi, pat in enumerate(pats):
        h = feature_indices(S.names, pat)
        obs = np.setdiff1d(np.arange(S.p), h)
        rec = S.reconstruct(Zc, h, sigma, rng)
        X = rec["zero_fill"]
        pred = {m: rec[m][h] for m in BASELINES}
        W_lms = ch["snaps"][(ch["eta"], mi)][ch["epochs"]]
        W_conv = ch["snaps"][(ch["eta"], mi)][max(EPOCH_GRID)]
        pred["ridge_k1"] = ridge_readout(S.A, obs, h, ch["lam_k1"]) @ X[obs]
        pred["lms_selected"] = recall(W_lms, X, obs)
        pred["lms_converged"] = recall(W_conv, X, obs)
        truth = Zc.T[h]
        for m, p_ in pred.items():
            e = p_ - truth
            pooled[m]["sq"] += float(np.sum(e ** 2)); pooled[m]["n"] += e.size
        if sigma == 0.0:
            U, V = masked_associations(S.A, obs, h)
            stored_err["lms_selected"].append(np.linalg.norm(V - W_lms @ U)); stored_err["lms_converged"].append(np.linalg.norm(V - W_conv @ U))
            stored_err["ridge_all"].append(np.linalg.norm(V - ridge_readout(S.A, obs, h, S.lam) @ U)); stored_err["ridge_k1"].append(np.linalg.norm(V - ridge_readout(S.A, obs, h, ch["lam_k1"]) @ U))
        diffs["sq_diff"] += float(np.sum((pred["lms_selected"] - pred["ridge_k1"]) ** 2)); diffs["sq_ridge"] += float(np.sum(pred["ridge_k1"] ** 2)); diffs["n"] += pred["ridge_k1"].size
        if sigma == 0.0:
            for m in ("masked_ridge", "ridge_k1", "lms_selected", "nearest_prototype", "pseudo_inverse"):
                per_sensor.append({"sensor": pat[0], "method": m, "rmse": float(np.sqrt(np.mean((pred[m] - truth) ** 2)))})
            if want_cases:
                score = nearest_score(S.P, X, obs)
                std_i = [i for i, j in enumerate(h) if S.names[j].endswith("_std")][0]
                mean_i = 1 - std_i
                for m in ("masked_ridge", "ridge_k1", "lms_selected", "lms_converged", "nearest_prototype"):
                    est_phys_std = pred[m][std_i] * S.scaler.std_[h[std_i]] + S.scaler.mean_[h[std_i]]
                    est_phys_mean = pred[m][mean_i] * S.scaler.std_[h[mean_i]] + S.scaler.mean_[h[mean_i]]
                    cases.append({"method": m, "sensor": pat[0], "score": score, "sq": np.sum((pred[m] - truth) ** 2, axis=0), "std_phys": est_phys_std,
                                  "finite": np.all(np.isfinite(pred[m]), axis=0), "floor_flag": _floor_flag(pat[0], est_phys_mean)})
    pooled = {m: float(np.sqrt(v["sq"] / v["n"])) for m, v in pooled.items()}
    return pooled, per_sensor, cases, diffs, {k: float(np.mean(v)) for k, v in stored_err.items() if v}


def gate_rows(S: Setup, cases: list, seed: int, split: str) -> list:
    """Gate-alone and runtime-policy (v2) behaviour of each estimator on the same cases. The gate score uses only the observed cue and the stored patterns: it is the same for every estimator."""
    tau = calibrate_threshold(S, S.cfg["gate"]["target_accept_fraction"])
    bad_line = S.cfg["gate"]["bad_case_rmse"]
    rows = []
    for m in sorted({c["method"] for c in cases}):
        cs = [c for c in cases if c["method"] == m]
        score = np.concatenate([c["score"] for c in cs]); sq = np.concatenate([c["sq"] for c in cs])
        std = np.concatenate([c["std_phys"] for c in cs]); fin = np.concatenate([c["finite"] for c in cs]); fl = np.concatenate([c["floor_flag"] for c in cs])
        rmse = np.sqrt(sq / 2.0)
        gate_ok = score <= tau
        v1_ok = fin & (std >= 0)
        v2_ok = v1_ok & ~fl
        acc_v2 = gate_ok & v2_ok
        bad = rmse > bad_line
        n = len(rmse)
        rows.append({"seed": seed, "split": split, "method": m, "n_cases": n, "tau": tau, "hidden_rmse_all": float(np.sqrt(sq.sum() / (2 * n))),
                     "gate_accept_rate": float(gate_ok.mean()), "rmse_gate_accepted": float(np.sqrt(sq[gate_ok].sum() / (2 * gate_ok.sum()))), "rmse_gate_flagged": float(np.sqrt(sq[~gate_ok].sum() / (2 * (~gate_ok).sum()))),
                     "large_errors": int(bad.sum()), "large_errors_passing_gate": int((bad & gate_ok).sum()),
                     "negative_std_rate": float(((~(std >= 0)) & fin).mean()), "nonfinite_rate": float((~fin).mean()), "below_floor_rate": float(fl.mean()),
                     "runtime_v2_accept_rate": float(acc_v2.mean()), "rmse_runtime_v2_accepted": float(np.sqrt(sq[acc_v2].sum() / (2 * acc_v2.sum()))) if acc_v2.any() else np.nan,
                     "large_errors_passing_runtime_v2": int((bad & acc_v2).sum())})
    return rows


def main() -> int:
    feats = load_features(ROOT / "data" / "processed" / "features.npz")
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    etas = cfg["eta_grid"]
    summary, per_sensor_rows, gate, select_rows, grid_rows, equiv_rows = [], [], [], [], [], []
    curve_rows = []
    for split in ("random", "grouped"):
        for seed in cfg["seeds"]:
            S = Setup(feats, cfg, seed, split)
            S.tune_lambda()
            ch = fit_choice(S, etas)
            print(f"seed {seed} {split}: eta {ch['eta']}, epochs {ch['epochs']}, ridge lambda (k=1,2 cues) {S.lam}, (k=1 cues) {ch['lam_k1']}")
            select_rows.append({"seed": seed, "split": split, "eta": ch["eta"], "epochs": ch["epochs"], "val_rmse_lms": ch["val_rmse_lms"], "lambda_project": S.lam, "lambda_k1": ch["lam_k1"], "val_rmse_ridge_k1": ch["val_rmse_ridge_k1"]})
            grid_rows += [{"seed": seed, "split": split, **g} for g in ch["grid"]]
            for sigma in cfg["noise_levels"]:
                pooled, ps, cases, diffs, stored = test_cases(S, ch, sigma, want_cases=(sigma == 0.0))
                for m, v in pooled.items():
                    summary.append({"seed": seed, "split": split, "sigma": sigma, "method": m, "masked_rmse": v})
                if sigma == 0.0:
                    per_sensor_rows += [{"seed": seed, "split": split, **r} for r in ps]
                    gate += gate_rows(S, cases, seed, split)
                    equiv_rows.append({"seed": seed, "split": split, "rms_prediction_difference_lms_vs_ridge_k1": float(np.sqrt(diffs["sq_diff"] / diffs["n"])),
                                       "rms_ridge_k1_prediction": float(np.sqrt(diffs["sq_ridge"] / diffs["n"])), **{f"stored_association_error_{k}": v for k, v in stored.items()}})
            if split == "random" and seed == cfg["seeds"][0]:                      # learning curves for one representative mask (TS3), every epoch
                pats = S.patterns(1)
                mi = pats.index(("TS3",))
                h = feature_indices(S.names, ("TS3",))
                obs = np.setdiff1d(np.arange(S.p), h)
                U, V = masked_associations(S.A, obs, h)
                snaps, tr = train_error_correction(U, V, ch["eta"], EPOCH_GRID, record_all=True)
                Xv = corrupt(S.Z["val"], h, 0.0, np.random.default_rng(0))
                Tv = S.Z["val"].T[h]
                v_ridge = float(np.sqrt(np.mean((ridge_readout(S.A, obs, h, S.lam) @ Xv[obs] - Tv) ** 2)))
                v_ridge1 = float(np.sqrt(np.mean((ridge_readout(S.A, obs, h, ch["lam_k1"]) @ Xv[obs] - Tv) ** 2)))
                v_pinv = float(np.sqrt(np.mean((pinv_readout(S.A, obs, h) @ Xv[obs] - Tv) ** 2)))
                for e, W in snaps.items():
                    curve_rows.append({"epoch": e, "train_error": float(tr[e]), "val_rmse": float(np.sqrt(np.mean((W @ Xv[obs] - Tv) ** 2))), "eta": ch["eta"], "selected_epochs": ch["epochs"],
                                       "val_rmse_ridge_project": v_ridge, "val_rmse_ridge_k1": v_ridge1, "val_rmse_pinv_interpolant": v_pinv})
    df = pd.DataFrame(summary)
    df.to_csv(RES / "masked_learning_runs.csv", index=False)
    agg = df.groupby(["split", "sigma", "method"])["masked_rmse"].agg(["mean", "std"]).reset_index()
    agg.to_csv(RES / "masked_learning_summary.csv", index=False)
    pd.DataFrame(per_sensor_rows).groupby(["split", "sensor", "method"])["rmse"].mean().reset_index().to_csv(RES / "masked_learning_per_sensor.csv", index=False)
    pd.DataFrame(gate).to_csv(RES / "masked_learning_gate.csv", index=False)
    pd.DataFrame(select_rows).to_csv(RES / "masked_learning_selection.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(RES / "masked_learning_validation_grid.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(RES / "masked_learning_curve.csv", index=False)
    pd.DataFrame(equiv_rows).to_csv(RES / "masked_learning_equivalence.csv", index=False)
    print(agg[(agg.sigma == 0.0)].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
