"""How the accept/flag threshold is calibrated WITHOUT any hidden test reading, and proof that it is. Writes results/gate_calibration.json.

    python src/gate_calibration.py          # about 30 seconds; needs data/processed/features.npz (python src/prepare.py)

For every seed and split type it records what the calibration used (counts of training, validation and test cycles, the number of validation scores, the 80% quantile) and what the threshold
does on the test cycles. For seed 0 (ordinary split) it also stores the histograms of the validation scores and of the test scores, and three checks:
  1. the threshold does not change when the TEST cycles are replaced by random numbers (calibrate_threshold never reads them);
  2. the threshold does not change when the hidden values of the VALIDATION cycles are replaced by random numbers (the score reads observed coordinates only, so the truth of the hidden
     sensor never enters the threshold);
  3. the gate score of a test case does not change when the hidden sensor's true value is replaced (the score is a function of the cue and the stored patterns only).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import corrupt, feature_indices, load_features  # noqa: E402
from evaluate import Setup  # noqa: E402
from selective import calibrate_threshold, nearest_score  # noqa: E402


def val_scores(S: Setup) -> np.ndarray:
    """The scores calibrate_threshold takes its quantile of: every validation cycle x every single-sensor mask, no noise."""
    rng = np.random.default_rng(0)
    out = []
    for pat in S.patterns(1):
        h = feature_indices(S.names, pat)
        out.append(nearest_score(S.P, corrupt(S.Z["val"], h, 0.0, rng), np.setdiff1d(np.arange(S.p), h)))
    return np.concatenate(out)


def test_scores(S: Setup) -> np.ndarray:
    rng = np.random.default_rng(0)
    out = []
    for pat in S.patterns(1):
        h = feature_indices(S.names, pat)
        out.append(nearest_score(S.P, corrupt(S.Z["test"], h, 0.0, rng), np.setdiff1d(np.arange(S.p), h)))
    return np.concatenate(out)


def main() -> int:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    feats = load_features(ROOT / "data" / "processed" / "features.npz")
    frac = cfg["gate"]["target_accept_fraction"]
    rows = []
    for split in ("random", "grouped"):
        for seed in cfg["seeds"]:
            S = Setup(feats, cfg, seed, split)
            S.tune_lambda()
            tau = calibrate_threshold(S, frac)
            v, t = val_scores(S), test_scores(S)
            rows.append({"split": split, "seed": seed, "n_train": len(S.idx["train"]), "n_val": len(S.idx["val"]), "n_test": len(S.idx["test"]), "n_masks": len(S.patterns(1)), "n_val_scores": int(len(v)),
                         "lambda": S.lam, "tau": tau, "val_accept": float((v <= tau).mean()), "test_accept": float((t <= tau).mean()), "val_median": float(np.median(v)), "val_p95": float(np.quantile(v, 0.95)),
                         "test_median": float(np.median(t)), "test_p95": float(np.quantile(t, 0.95)), "test_max": float(t.max()), "stored_pattern_sizes": [int(x) for x in S.sizes]})
    out = {"target_accept_fraction": frac, "rows": rows}

    # ------------------------------------------------------------------ the checks, seed 0, ordinary split
    S = Setup(feats, cfg, 0, "random")
    S.tune_lambda()
    tau = calibrate_threshold(S, frac)
    v, t = val_scores(S), test_scores(S)
    edges = np.linspace(0.0, 5.5, 56)
    out["seed0_random"] = {"tau": tau, "edges": edges.tolist(), "val_counts": np.histogram(v, bins=edges)[0].tolist(), "test_counts": np.histogram(t, bins=edges)[0].tolist(),
                           "val_above_last_edge": int((v > edges[-1]).sum()), "test_above_last_edge": int((t > edges[-1]).sum())}

    rng = np.random.default_rng(99)
    S.Z["test"] = rng.normal(size=S.Z["test"].shape) * 50.0                      # 1. garbage test cycles
    tau_test_garbage = calibrate_threshold(S, frac)
    S2 = Setup(feats, cfg, 0, "random")
    S2.tune_lambda()
    Zval = S2.Z["val"].copy()                                                      # 2. garbage in the hidden coordinates of the validation cycles
    rng2 = np.random.default_rng(98)
    scores = []
    for pat in S2.patterns(1):
        h = feature_indices(S2.names, pat)
        obs = np.setdiff1d(np.arange(S2.p), h)
        Zg = Zval.copy()
        Zg[:, h] = rng2.normal(size=(Zg.shape[0], len(h))) * 1e3
        scores.append(nearest_score(S2.P, Zg.T, obs))                              # the cue now carries garbage at the hidden coordinates; the score must not read them
    tau_val_garbage = float(np.quantile(np.concatenate(scores), frac))
    i, h = 5, feature_indices(S2.names, ["PS4"])                                  # 3. one test case: change the hidden truth, the score is unchanged
    obs = np.setdiff1d(np.arange(S2.p), h)
    a = S2.Z["test"][i].copy()
    b = a.copy()
    b[h] = [123.0, -77.0]
    s_a, s_b = float(nearest_score(S2.P, a[:, None], obs)[0]), float(nearest_score(S2.P, b[:, None], obs)[0])
    out["checks"] = {"tau": tau, "tau_with_garbage_test_cycles": tau_test_garbage, "tau_with_garbage_hidden_validation_values": tau_val_garbage, "score_with_true_hidden": s_a, "score_with_other_hidden": s_b,
                     "all_equal": bool(tau == tau_test_garbage and abs(tau - tau_val_garbage) < 1e-12 and s_a == s_b)}
    assert out["checks"]["all_equal"], out["checks"]
    (ROOT / "results" / "gate_calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote results/gate_calibration.json; checks:", out["checks"])
    for r in rows[:1] + rows[5:6]:
        print(r["split"], r["seed"], "val/test cycles", r["n_val"], r["n_test"], "scores", r["n_val_scores"], "tau", round(r["tau"], 4), "test accept", round(r["test_accept"], 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
