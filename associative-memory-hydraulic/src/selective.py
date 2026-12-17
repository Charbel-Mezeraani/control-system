"""Accept/flag gate for recovered sensor features, and the key-choice comparison. Design fixed in EXPERIMENT_PLAN.md and config.json before these scores were computed.

The question: when a known sensor is missing, can the SAME stored patterns also tell us that the cue is unlike anything stored, before the estimate is offered to a (proposed,
never tested) supervisory system?

Score (needs no hidden value and no label): the root-mean-square distance, over the OBSERVED features only, between the cue and its nearest stored pattern P (the pre-normalization
centroids that the nearest-signature baseline also uses). Large score = unfamiliar cue. One threshold per setup is the 80th percentile of that score over VALIDATION cycles with one hidden
sensor and no noise; it is then applied unchanged to every test condition. Nothing is searched on test cycles.

Every case is one (test cycle, hidden-sensor mask) pair; the cues are exactly those evaluate.evaluate() builds (same random stream, same mask order), so every number here refers to the same
test cases and masks as the main experiment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate as ev
from data import corrupt, feature_indices
from evaluate import METHODS, Setup


def nearest_score(P: np.ndarray, X: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Per cue (column of X, p x n): the RMS difference over the `observed` coordinates to the nearest column of P. Uses only the cue and the stored patterns."""
    d = ((X[observed][:, :, None] - P[observed][:, None, :]) ** 2).mean(axis=0)        # n x q mean squared difference per observed feature
    return np.sqrt(d.min(axis=1))


def calibrate_threshold(S: Setup, target: float) -> float:
    """The `target` quantile of the score over VALIDATION cycles with every single-sensor mask and no noise. Test cycles are never touched."""
    rng = np.random.default_rng(0)                                                    # unused: sigma = 0 draws nothing
    scores = []
    for pat in S.patterns(1):
        h = feature_indices(S.names, pat)
        obs = np.setdiff1d(np.arange(S.p), h)
        scores.append(nearest_score(S.P, corrupt(S.Z["val"], h, 0.0, rng), obs))
    return float(np.quantile(np.concatenate(scores), target))


def case_table(S: Setup, part: str, k: int, sigma: float, seed_offset: int = 0, pats=None) -> dict:
    """One row per (cycle, mask): the gate score and, for every method, the summed squared and absolute error over the hidden features.
    Same random stream and mask order as evaluate.evaluate(), so the cues are identical to the main experiment's."""
    rng = np.random.default_rng(S.seed * 7919 + 17 + seed_offset)
    Zc = S.Z[part]
    pat_list = S.patterns(k) if pats is None else pats
    tab = {"score": [], "cycle": [], "pat": [], "n_hidden": 2 * k, "patterns": ["+".join(p) for p in pat_list], "sq": {}, "ab": {}}
    for pi, pat in enumerate(pat_list):
        h = feature_indices(S.names, pat)
        obs = np.setdiff1d(np.arange(S.p), h)
        rec = S.reconstruct(Zc, h, sigma, rng)
        tab["score"].append(nearest_score(S.P, rec["zero_fill"], obs))              # zero_fill is the cue itself
        tab["cycle"].append(np.arange(Zc.shape[0]))
        tab["pat"].append(np.full(Zc.shape[0], pi))
        for m, r in rec.items():
            err = r[h] - Zc.T[h]
            tab["sq"].setdefault(m, []).append((err ** 2).sum(axis=0))
            tab["ab"].setdefault(m, []).append(np.abs(err).sum(axis=0))
    for key in ("score", "cycle", "pat"):
        tab[key] = np.concatenate(tab[key])
    for m in list(tab["sq"]):
        tab["sq"][m], tab["ab"][m] = np.concatenate(tab["sq"][m]), np.concatenate(tab["ab"][m])
    return tab


def _rmse(sq: np.ndarray, nh: int) -> float:
    return float(np.sqrt(sq.sum() / (nh * len(sq)))) if len(sq) else float("nan")


def _mae(ab: np.ndarray, nh: int) -> float:
    return float(ab.sum() / (nh * len(ab))) if len(ab) else float("nan")


def _auroc(score: np.ndarray, bad: np.ndarray) -> float:
    """Probability that a bad case has a larger score than a good one (ties count half): 0.5 = the score carries no information."""
    nb, ng = int(bad.sum()), int((~bad).sum())
    if nb == 0 or ng == 0:
        return float("nan")
    r = pd.Series(score).rank().to_numpy()
    return float((r[bad].sum() - nb * (nb + 1) / 2) / (nb * ng))


def gate_metrics(tab: dict, tau: float, bad_rmse: float, draws: int, rng: np.random.Generator) -> dict:
    """Accept a case when score <= tau. Per method: errors of accepted and flagged cases, the tail, how many bad cases (per-case hidden RMSE > bad_rmse) are caught, and the two references
    of the same size: a random subset (mean of `draws` draws) and an oracle that accepts the cases with the smallest true error (an unreachable bound)."""
    nh, score = tab["n_hidden"], tab["score"]
    acc = score <= tau
    n, n_acc = len(score), int(acc.sum())
    subsets = [rng.choice(n, size=n_acc, replace=False) for _ in range(draws)] if 0 < n_acc < n else []
    out = {}
    for m, sq in tab["sq"].items():
        ab = tab["ab"][m]
        pc = np.sqrt(sq / nh)                                                         # per-case hidden-feature RMSE
        bad = pc > bad_rmse
        out[m] = {"accepted_frac": n_acc / n, "n_cases": n, "rmse_all": _rmse(sq, nh), "mae_all": _mae(ab, nh),
                  "rmse_acc": _rmse(sq[acc], nh), "mae_acc": _mae(ab[acc], nh), "rmse_flag": _rmse(sq[~acc], nh), "mae_flag": _mae(ab[~acc], nh),
                  "p95_acc": float(np.quantile(pc[acc], 0.95)) if n_acc else float("nan"), "p95_flag": float(np.quantile(pc[~acc], 0.95)) if n_acc < n else float("nan"),
                  "bad_rate_all": float(bad.mean()), "bad_rate_acc": float(bad[acc].mean()) if n_acc else float("nan"),
                  "bad_flagged_share": float((bad & ~acc).sum() / bad.sum()) if bad.any() else float("nan"),
                  "rmse_random_acc": float(np.mean([_rmse(sq[s], nh) for s in subsets])) if subsets else _rmse(sq[acc], nh),
                  "rmse_oracle_acc": _rmse(np.sort(sq)[:n_acc], nh),
                  "spearman": float(np.corrcoef(pd.Series(score).rank().to_numpy(), pd.Series(pc).rank().to_numpy())[0, 1]), "auroc": _auroc(score, bad)}
    return out


def risk_coverage(tab: dict, grid) -> list:
    """Hidden-feature RMSE of the accepted set when the `g` fraction of cases with the smallest score is accepted (and, as a bound, the `g` fraction with the smallest true error)."""
    nh, order = tab["n_hidden"], np.argsort(tab["score"], kind="stable")
    rows = []
    for m, sq in tab["sq"].items():
        best = np.sort(sq)
        for g in grid:
            c = max(1, int(np.ceil(g * len(sq))))
            rows.append({"method": m, "coverage": g, "rmse_score_order": _rmse(sq[order][:c], nh), "rmse_oracle_order": _rmse(best[:c], nh)})
    return rows


def per_sensor(tab: dict, tau: float) -> list:
    """For one hidden sensor: accepted fraction and hidden-feature RMSE (all, accepted, flagged) of every method, sensor by sensor."""
    nh, acc, rows = tab["n_hidden"], tab["score"] <= tau, []
    for pi, name in enumerate(tab["patterns"]):
        sel = tab["pat"] == pi
        for m, sq in tab["sq"].items():
            rows.append({"sensor": name, "method": m, "accepted_frac": float(acc[sel].mean()), "rmse_all": _rmse(sq[sel], nh), "rmse_acc": _rmse(sq[sel & acc], nh), "rmse_flag": _rmse(sq[sel & ~acc], nh)})
    return rows


def _case_report(S: Setup, tab: dict, tau: float, cycle: int, sensor: str) -> dict:
    """Where one particular (test cycle, sensor) case sits: its score, the threshold, the decision, and every method's error on it."""
    pi = tab["patterns"].index(sensor)
    row = int(np.flatnonzero((tab["pat"] == pi) & (tab["cycle"] == cycle))[0])
    pct = float((tab["score"] < tab["score"][row]).mean())
    return {"cycle_in_test": int(cycle), "sensor": sensor, "score": float(tab["score"][row]), "threshold": tau, "accepted": bool(tab["score"][row] <= tau), "score_percentile_among_test_cases": pct,
            "rmse": {m: float(np.sqrt(sq[row] / tab["n_hidden"])) for m, sq in tab["sq"].items()}}


def _spectrum_facts(f: dict) -> dict:
    keep = ("p", "q", "rank_A", "numerical_rank", "pinv_keeps", "matrix_rank_keeps", "cond_A", "sigma_rel", "mean_abs_similarity", "mean_signed_similarity", "max_abs_similarity",
            "stored_key_recall_error", "ec_epochs", "ec_final_training_error", "ec_distance_to_pinv", "ec_distance_to_pinv_numerical_rank", "dependence_residual", "singleton_clusters")
    return {k: f[k] for k in keep}


def run_selective(feats: dict, cfg: dict, failure: dict | None = None, log=print) -> dict:
    """Experiment A (gate, centroid keys) and Experiment B (real-cycle keys) on the five ordinary and five grouped setups. Returns data frames and dicts for results.json."""
    g = cfg["gate"]
    rng = np.random.default_rng(2024)
    gate_rows, main_rows, sensor_rows, rc_rows, facts = [], [], [], [], []
    ps4 = {}
    for seed in cfg["seeds"]:
        for split in ("random", "grouped"):
            for keys in cfg["key_ablation"]["keys"]:
                S = Setup(feats, cfg, seed, split, keys=keys)
                S.tune_lambda()
                tau = calibrate_threshold(S, g["target_accept_fraction"])
                facts.append({"seed": seed, "split": split, "keys": keys, "lambda": S.lam, "threshold": tau, **_spectrum_facts(S.facts())})
                log(f"seed {seed} {split} keys={keys}: threshold {tau:.3f}")
                for k in cfg["main_missing"]:
                    for m, r in ev.evaluate(S, "test", k, 0.0).items():
                        main_rows.append({"seed": seed, "split": split, "keys": keys, "k_hidden": k, "method": m, **r})
                for k, sigma in g["conditions"]:
                    tab = case_table(S, "test", k, sigma)
                    base = {"seed": seed, "split": split, "keys": keys, "k_hidden": k, "sigma": sigma, "threshold": tau}
                    for m, r in gate_metrics(tab, tau, g["bad_case_rmse"], g["random_draws"], rng).items():
                        gate_rows.append({**base, "method": m, **r})
                    for r in risk_coverage(tab, g["coverage_grid"]):
                        rc_rows.append({**base, **r})
                    if k == 1 and sigma == 0.0:
                        for r in per_sensor(tab, tau):
                            sensor_rows.append({"seed": seed, "split": split, "keys": keys, **r})
                        if seed == cfg["seeds"][0] and split == "random" and failure is not None:
                            ps4[keys] = _case_report(S, tab, tau, failure["cycle_in_test"], failure["sensor"])
    return {"gate": pd.DataFrame(gate_rows), "key_main": pd.DataFrame(main_rows), "per_sensor": pd.DataFrame(sensor_rows), "risk_coverage": pd.DataFrame(rc_rows), "facts": facts, "ps4_case": ps4}


def summarize_gate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across seeds of every gate metric."""
    keys = ["split", "keys", "k_hidden", "sigma", "method"]
    cols = [c for c in df.columns if c not in keys + ["seed", "threshold", "n_cases"]]
    out = df.groupby(keys)[cols + ["threshold", "n_cases"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def demo_case_data(feats: dict, cfg: dict, failure: dict) -> dict:
    """Everything the offline demo needs for ONE held-out case (seed 0, ordinary split): the cue, the truth, every method's full prediction and error, the gate decision, and the same for the
    real-cycle keys. The PS4 failure case of the report is the main case; a typical accepted case (the accepted case whose pseudo-inverse error is closest to the accepted median) is the contrast.
    Saved to a file so the demo needs no retraining and no data download."""
    seed, g = cfg["seeds"][0], cfg["gate"]
    sets = {}
    for keys in cfg["key_ablation"]["keys"]:
        S = Setup(feats, cfg, seed, "random", keys=keys)
        S.tune_lambda()
        sets[keys] = (S, calibrate_threshold(S, g["target_accept_fraction"]))
    S0, tau0 = sets["centroid"]
    tab0 = case_table(S0, "test", 1, 0.0)
    acc = tab0["score"] <= tau0
    pc = np.sqrt(tab0["sq"]["pseudo_inverse"] / tab0["n_hidden"])
    med = np.median(pc[acc])
    typical = int(np.flatnonzero(acc)[np.argmin(np.abs(pc[acc] - med))])
    cases = {"ps4_failure": (failure["cycle_in_test"], failure["sensor"]), "typical_accepted": (int(tab0["cycle"][typical]), tab0["patterns"][int(tab0["pat"][typical])])}
    out = {"seed": seed, "split": "random", "names": S0.names, "cases": {}}
    for label, (cyc, sensor) in cases.items():
        h = feature_indices(S0.names, [sensor])
        obs = np.setdiff1d(np.arange(S0.p), h)
        entry = {"cycle_in_test": cyc, "sensor": sensor, "hidden_features": [S0.names[i] for i in h], "keys": {}}
        for keys, (S, tau) in sets.items():
            Zc = S.Z["test"][cyc:cyc + 1]
            rec = S.reconstruct(Zc, h, 0.0, np.random.default_rng(0))
            cue = rec["zero_fill"][:, 0]
            score = float(nearest_score(S.P, rec["zero_fill"], obs)[0])
            d = ((cue[obs][:, None] - S.P[obs]) ** 2).mean(axis=0)
            f = S.facts()
            ts = case_table(S, "test", 1, 0.0)["score"]
            edges = np.linspace(0.0, float(np.ceil(ts.max() * 10) / 10), 41)
            entry["keys"][keys] = {"score_hist": {"edges": edges.tolist(), "counts": np.histogram(ts, bins=edges)[0].tolist()}, "threshold": tau, "score": score, "accepted": bool(score <= tau), "nearest_stored_pattern": int(np.argmin(d)),
                                   "truth_hidden": [float(Zc[0, i]) for i in h], "cue": [float(x) for x in cue], "truth": [float(x) for x in Zc[0]],
                                   "prediction": {m: [float(x) for x in r[:, 0]] for m, r in rec.items() if m != "zero_fill"},
                                   "rmse_hidden": {m: float(np.sqrt(np.mean((r[h, 0] - Zc[0, h]) ** 2))) for m, r in rec.items()},
                                   "singular_values_rel": f["sigma_rel"], "numerical_rank": f["numerical_rank"], "mean_abs_similarity": f["mean_abs_similarity"], "max_abs_similarity": f["max_abs_similarity"],
                                   "cross_talk_correlation_recall_error": f["stored_key_recall_error"]["correlation"], "pinv_recall_error": f["stored_key_recall_error"]["pseudo_inverse"],
                                   "gram": gram_of(S)}
        out["cases"][label] = entry
    return out


def gram_of(S: Setup) -> list:
    return (S.A.T @ S.A).tolist()
