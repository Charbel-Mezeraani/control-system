"""10-second window pilot, exactly as fixed in PILOT_10S_PLAN.md (written before any pilot number existed).

    python src/pilot_windows.py             # builds data/processed/windows10s.npz from the raw files (about 1-2 minutes), evaluates, writes results/pilot10s_*.csv and pilot10s_verdict.json

Windows: each 60 s cycle -> six non-overlapping 10 s windows -> mean and std per physical sensor (28 features per window; window STATISTICS, not waveforms). The split is made at the CYCLE level
before the windows are formed, so all six windows of a cycle share one partition. Scaler, stored keys: training windows. lambda and the gate threshold: validation windows. Test windows evaluate.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import PHYSICAL, Standardizer, feature_indices, read_matrix, split_grouped, split_random, stored_signatures  # noqa: E402
from memory import masked_ridge_recall, unit_columns  # noqa: E402
from recovery import RecoveryModel, recover  # noqa: E402
from selective import nearest_score  # noqa: E402

RAW = ROOT / "data" / "raw" / "extracted"
CACHE = ROOT / "data" / "processed" / "windows10s.npz"
SEEDS = [0, 1, 2, 3, 4]
N_WIN = 6
UNITS = {**{f"PS{i}": "bar" for i in range(1, 7)}, "EPS1": "W", "FS1": "l/min", "FS2": "l/min", **{f"TS{i}": "degC" for i in range(1, 5)}, "VS1": "mm/s"}


def build_windows() -> dict:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return {"X": z["X"], "names": [str(n) for n in z["names"]], "profile": z["profile"], "samples": z["samples"]}
    prof = np.loadtxt(RAW / "profile.txt", dtype=float)
    cols, names, samples = [], [], []
    for s in PHYSICAL:
        m = read_matrix(RAW / f"{s}.txt")
        assert m.shape[0] == len(prof) and m.shape[1] % N_WIN == 0 and np.isfinite(m).all(), s
        w = m.reshape(len(prof), N_WIN, m.shape[1] // N_WIN)
        cols += [w.mean(axis=2), w.std(axis=2)]                       # population std (ddof=0), as the 60 s features
        names += [f"{s}_mean", f"{s}_std"]
        samples.append(m.shape[1] // N_WIN)
        print(f"  {s}: {m.shape[1]} samples per cycle -> {m.shape[1] // N_WIN} per 10 s window", flush=True)
    X = np.stack(cols, axis=2)                                         # cycles x windows x 28
    np.savez_compressed(CACHE, X=X, names=np.array(names), profile=prof, samples=np.array(samples))
    return {"X": X, "names": names, "profile": prof, "samples": np.array(samples)}


def run_split(W: dict, seed: int, split: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    X, names, prof = W["X"], W["names"], W["profile"]
    idx = split_random(prof[:, 2], seed, tuple(cfg["split_ratios"])) if split == "random" else split_grouped(prof, seed, tuple(cfg["split_ratios"]))   # CYCLE-level split
    flat = {p: X[ix].reshape(-1, X.shape[2]) for p, ix in idx.items()}                    # windows of a cycle stay together, in cycle order
    cyc = {p: np.repeat(ix, N_WIN) for p, ix in idx.items()}
    pump = {p: np.repeat(prof[ix, 2], N_WIN) for p, ix in idx.items()}
    sc = Standardizer().fit(flat["train"])
    Z = {p: sc.transform(v) for p, v in flat.items()}
    P, _, _ = stored_signatures(Z["train"], pump["train"], cfg["k_per_state"], seed)
    A = unit_columns(P)
    sensors = list(PHYSICAL)
    masks = {s: feature_indices(names, [s]) for s in sensors}

    def cue_of(z, h):
        c = z.T.copy()
        c[h] = 0.0
        return c

    best, best_e = None, np.inf                                                                 # lambda on validation windows: one hidden sensor, no noise
    for lam in cfg["ridge_lambda_grid"]:
        e = np.mean([np.mean((masked_ridge_recall(A, cue_of(Z["val"], h), np.setdiff1d(np.arange(28), h), lam)[h] - Z["val"].T[h]) ** 2) for h in masks.values()])
        if e < best_e:
            best, best_e = lam, e
    lam = best
    scores_val = np.concatenate([nearest_score(P, cue_of(Z["val"], h), np.setdiff1d(np.arange(28), h)) for h in masks.values()])
    tau = float(np.quantile(scores_val, cfg["gate"]["target_accept_fraction"]))
    rows = []
    for s, h in masks.items():
        obs = np.setdiff1d(np.arange(28), h)
        cue = cue_of(Z["test"], h)
        truth = Z["test"].T[h]                                                                   # 2 x n
        est = {"ridge": masked_ridge_recall(A, cue, obs, lam)[h], "zero_fill": np.zeros_like(truth)}
        d = ((cue[obs][:, :, None] - P[obs][:, None, :]) ** 2).sum(axis=0)
        est["nearest"] = P[:, d.argmin(axis=1)][h]
        score = nearest_score(P, cue, obs)
        std_phys = est["ridge"][1] * sc.std_[h[1]] + sc.mean_[h[1]]
        base = {"seed": seed, "split": split, "sensor": s, "cycle": cyc["test"], "score": score, "accepted_gate": score <= tau,
                "invalid": ~np.isfinite(est["ridge"]).all(axis=0) | (std_phys < 0)}
        for m, e in est.items():
            err = e - truth
            base[f"sq_{m}"] = (err ** 2).sum(axis=0)
            base[f"phys_mean_{m}"] = err[0] * sc.std_[h[0]]
            base[f"phys_std_{m}"] = err[1] * sc.std_[h[1]]
        rows.append(pd.DataFrame(base))
    info = {"seed": seed, "split": split, "lambda": lam, "threshold": tau, "n_test_windows": int(len(Z["test"])), "n_test_cycles": int(len(idx["test"])), "n_train_windows": int(len(Z["train"])),
            "n_val_windows": int(len(Z["val"]))}
    model = RecoveryModel(names=list(names), sensors=sensors, mean=sc.mean_.copy(), std=sc.std_.copy(), A=A, P=P, lam=float(lam), tau=tau,
                          meta={"seed": seed, "split": split, "keys": "centroid", "max_validated_missing": 2, "k_per_state": cfg["k_per_state"], "eta": cfg["eta"], "max_epochs": cfg["max_epochs"], "tol": cfg["tol"], "counts": {}})
    return pd.concat(rows, ignore_index=True), info, model, flat["test"]


def main() -> int:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    print("building / loading the 10 s windows", flush=True)
    W = build_windows()
    assert W["X"].shape == (2205, N_WIN, 28), W["X"].shape
    print(f"windows: {W['X'].shape[0] * N_WIN} = {W['X'].shape[0]} cycles x {N_WIN}, 28 features each", flush=True)
    frames, infos, model0, test0 = [], [], None, None
    for split in ("random", "grouped"):
        for seed in SEEDS:
            df, info, model, test = run_split(W, seed, split, cfg)
            frames.append(df)
            infos.append(info)
            if split == "random" and seed == 0:
                model0, test0 = model, test
            print(f"  {split} seed {seed}: lambda {info['lambda']}, threshold {info['threshold']:.3f}, test windows {info['n_test_windows']} ({info['n_test_cycles']} cycles)", flush=True)
    D = pd.concat(frames, ignore_index=True)
    out = ROOT / "results"
    # ---- per seed / split metrics
    rows = []
    for (split, seed), g in D.groupby(["split", "seed"]):
        n = len(g)
        acc = g.accepted_gate & ~g.invalid
        r = {"split": split, "seed": seed, "n_cases": n}
        for m in ("zero_fill", "nearest", "ridge"):
            r[f"rmse_{m}"] = float(np.sqrt(g[f"sq_{m}"].sum() / (2 * n)))
        r.update(rmse_ridge_accepted=float(np.sqrt(g.sq_ridge[acc].sum() / (2 * acc.sum()))), rmse_ridge_flagged=float(np.sqrt(g.sq_ridge[~acc].sum() / (2 * (~acc).sum()))),
                 gate_accept_rate=float(g.accepted_gate.mean()), accept_rate=float(acc.mean()), invalid_rate=float(g.invalid.mean()))
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(out / "pilot10s_summary.csv", index=False)
    # ---- per-sensor physical-unit errors, ordinary split, seeds pooled
    o = D[D.split == "random"]
    sens = []
    for s, g in o.groupby("sensor"):
        r = {"sensor": s, "unit": UNITS[s]}
        for m in ("zero_fill", "nearest", "ridge"):
            r[f"rmse_mean_{m}"] = float(np.sqrt((g[f"phys_mean_{m}"] ** 2).mean()))
            r[f"rmse_std_{m}"] = float(np.sqrt((g[f"phys_std_{m}"] ** 2).mean()))
        sens.append(r)
    SEN = pd.DataFrame(sens)
    SEN.to_csv(out / "pilot10s_sensors.csv", index=False)
    # ---- cycle-level bootstrap of the pooled ridge-minus-best-baseline RMSE difference (ordinary split)
    rng = np.random.default_rng(0)
    boots = []
    per_seed = {}
    for seed in SEEDS:
        g = o[o.seed == seed]
        base = "zero_fill" if S[(S.split == "random") & (S.seed == seed)].rmse_zero_fill.iloc[0] <= S[(S.split == "random") & (S.seed == seed)].rmse_nearest.iloc[0] else "nearest"
        c = g.groupby("cycle")[["sq_ridge", f"sq_{base}"]].sum()
        per_seed[seed] = (c.sq_ridge.to_numpy(), c[f"sq_{base}"].to_numpy(), int(g.groupby("cycle").size().iloc[0]), base)
    for _ in range(2000):
        d = []
        for seed in SEEDS:
            a, b, n_per_cycle, _ = per_seed[seed]
            i = rng.integers(0, len(a), len(a))
            d.append(np.sqrt(a[i].sum() / (2 * n_per_cycle * len(a))) - np.sqrt(b[i].sum() / (2 * n_per_cycle * len(a))))
        boots.append(np.mean(d))
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    # ---- timing: the complete per-window path (features of the 13 observed sensors from raw 10 s samples already in memory + recover())
    names = W["names"]
    h = model0.missing_features("PS4")[1]
    sample_cycle = int(np.random.default_rng(1).integers(0, 2205))
    raw_win = {s: np.random.default_rng(2).normal(size=int(n)) for s, n in zip(PHYSICAL, W["samples"]) if s != "PS4"}

    def path():
        cue = np.full(28, np.nan)
        for i, nm in enumerate(names):
            sname, kind = nm.rsplit("_", 1)
            if sname in raw_win:
                cue[i] = raw_win[sname].mean() if kind == "mean" else raw_win[sname].std()
        return recover(model0, cue, "PS4")
    ts = []
    for _ in range(300):
        t0 = time.perf_counter(); path(); ts.append((time.perf_counter() - t0) * 1e3)
    # ---- check the vectorized evaluation against the real recover() on test windows of the first split
    x_phys = test0[:200]
    chk = 0.0
    g0 = D[(D.split == "random") & (D.seed == 0) & (D.sensor == "PS4")].reset_index(drop=True)
    for i in range(200):
        res = recover(model0, np.where(np.isin(np.arange(28), h), np.nan, x_phys[i]), "PS4")
        chk = max(chk, abs(float(((model0.to_standardized(res.repaired)[h] - (x_phys[i][h] - model0.mean[h]) / model0.std[h]) ** 2).sum()) - float(g0.sq_ridge[i])))
    # ---- verdict
    R_ = S[S.split == "random"]
    G_ = S[S.split == "grouped"]
    best_base = np.minimum(R_.rmse_zero_fill, R_.rmse_nearest)
    c1_seeds = int((R_.rmse_ridge <= 0.9 * best_base).sum())
    c1 = c1_seeds >= 4 and hi < 0
    c2_n = int((SEN.rmse_mean_ridge < SEN.rmse_mean_zero_fill).sum())
    c2 = c2_n >= 10
    c3 = int((R_.rmse_ridge_accepted < R_.rmse_ridge_flagged).sum()) >= 4 and int((G_.rmse_ridge_accepted < G_.rmse_ridge_flagged).sum()) >= 4
    c4 = float(R_.invalid_rate.mean()) < 0.03
    c5 = float(np.median(ts)) < 0.01 * 10_000
    verdict = {"criteria": {"1_ridge_10pct_below_best_baseline_in_4of5_and_bootstrap_excludes_zero": {"seeds_meeting": c1_seeds, "bootstrap_95ci_ridge_minus_best_baseline": [lo, hi], "pass": bool(c1)},
                            "2_ridge_beats_zero_fill_in_physical_mean_rmse_for_10_of_14_sensors": {"sensors_meeting": c2_n, "pass": bool(c2)},
                            "3_accepted_below_flagged_in_4of5_seeds_both_splits": {"pass": bool(c3)},
                            "4_invalid_output_rate_below_3pct": {"mean_invalid_rate_ordinary": float(R_.invalid_rate.mean()), "pass": bool(c4)},
                            "5_complete_path_below_1pct_of_the_window": {"median_ms": float(np.median(ts)), "window_ms": 10000, "pass": bool(c5)}},
               "GO": bool(c1 and c2 and c3 and c4 and c5), "vectorized_vs_recover_max_abs_diff": chk, "windows": int(W["X"].shape[0] * N_WIN), "split_info": infos,
               "ordinary_means": {k: float(R_[k].mean()) for k in ("rmse_zero_fill", "rmse_nearest", "rmse_ridge", "rmse_ridge_accepted", "rmse_ridge_flagged", "gate_accept_rate", "invalid_rate")},
               "grouped_means": {k: float(G_[k].mean()) for k in ("rmse_zero_fill", "rmse_nearest", "rmse_ridge", "rmse_ridge_accepted", "rmse_ridge_flagged", "gate_accept_rate", "invalid_rate")}}
    (out / "pilot10s_verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(json.dumps({k: verdict[k] for k in ("criteria", "GO", "vectorized_vs_recover_max_abs_diff", "ordinary_means", "grouped_means")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
