"""The step-by-step trace of ONE held-out measured cycle through the recovery chain, computed with the project's own code and checked against recover().

    python report/walkthrough.py            # prints the trace of both live examples (TS3 accepted, PS4 flagged)

Every number the report's worked example and the technical defense guide quote comes from trace(); it re-does the arithmetic of recover() step by step (standardize, ridge solve, estimate,
physical units, score, validity checks, decision) and asserts that the result equals what the real recover() returns, so the explanation can never drift away from the program.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from recovery import UNITS, RecoveryModel, cycle_cue, recover  # noqa: E402
from selective import nearest_score  # noqa: E402

BUNDLE = ROOT / "results" / "live_demo_bundle.npz"
RAW_DIR = ROOT / "data" / "raw" / "extracted"
SAMPLES_PER_CYCLE = {"PS": 6000, "EPS": 6000, "FS": 600, "TS": 60, "VS": 60}      # 100 Hz, 100 Hz, 10 Hz, 1 Hz, 1 Hz over 60 s (UCI documentation)
CASES = {"TS3": (405, "TS3"), "PS4": (0, "PS4")}


def load():
    z = np.load(BUNDLE, allow_pickle=False)
    return RecoveryModel.from_arrays(z), np.array(z["heldout_X"], float), np.array(z["heldout_ids"]), np.array(z["heldout_profile"])


def samples_per_cycle(sensor: str) -> int:
    return SAMPLES_PER_CYCLE["EPS" if sensor.startswith("EPS") else sensor[:2]]


def trace(model: RecoveryModel, X: np.ndarray, cycle: int, sensor: str) -> dict:
    """Re-do recover() step by step for held-out test cycle `cycle` with `sensor` missing and return every intermediate quantity."""
    x_full = X[cycle]
    sensors, h = model.missing_features(sensor)
    obs = np.setdiff1d(np.arange(model.p), h)
    cue = cycle_cue(x_full, h)                                   # step 2: the outage (NaN at the missing features)
    z = (cue[obs] - model.mean[obs]) / model.std[obs]            # step 3: standardize with the TRAINING mean and std
    Ao, Ah = model.A[obs], model.A[h]
    G = Ao.T @ Ao
    c = np.linalg.solve(G + model.lam * np.eye(model.A.shape[1]), Ao.T @ z)      # step 5: the mixture of stored patterns that explains the observed part
    est_z = Ah @ c                                               # step 6: what those patterns say about the hidden coordinates
    est = est_z * model.std[h] + model.mean[h]                   # step 7: back to physical units
    d = ((z[:, None] - model.P[obs]) ** 2).mean(axis=0)          # step 8: gate score = RMS distance to the nearest stored pattern over the observed coordinates
    j = int(np.argmin(d))
    score = float(np.sqrt(d[j]))
    res = recover(model, cue, sensor)                            # the real thing
    # ---- the trace must equal the program
    assert np.allclose(est, [res.estimates[0].mean, res.estimates[0].std], rtol=0, atol=1e-12), "traced estimate differs from recover()"
    assert abs(score - res.score) < 1e-12, "traced gate score differs from recover()"
    assert abs(float(nearest_score(model.P, np.where(np.isnan(cue), 0.0, (cue - model.mean) / model.std)[:, None], obs)[0]) - score) < 1e-12
    truth = x_full[h]
    zt = (truth - model.mean[h]) / model.std[h]
    return {"cycle": cycle, "sensor": sensor, "unit": UNITS[sensor], "h": h, "obs": obs, "names": model.names, "cue": cue, "z_obs": z, "c": c, "est_z": est_z, "est": est, "truth": truth, "truth_z": zt,
            "score": score, "nearest_j": j, "d_all": np.sqrt(d), "tau": model.tau, "lam": model.lam, "status": res.status, "reasons": res.reasons, "res": res,
            "rmse": float(np.sqrt(np.mean((est_z - zt) ** 2))), "c_norm": float(np.linalg.norm(c)), "c_sum": float(c.sum()), "c_max": float(np.abs(c).max()),
            "fit_rmse_obs": float(np.sqrt(np.mean((Ao @ c - z) ** 2))), "n_obs": int(len(obs)), "q": int(model.A.shape[1]),
            "min_eig_G": float(np.linalg.eigvalsh(G)[0]), "eig_G": np.linalg.eigvalsh(G)}


def main():
    model, X, ids, prof = load()
    np.set_printoptions(precision=3, suppress=True, linewidth=140)
    for label, (cyc, s) in CASES.items():
        t = trace(model, X, cyc, s)
        print(f"==== {label}: test cycle {cyc} (dataset cycle {ids[cyc]}), missing {s}")
        print("observed features:", t["n_obs"], " stored patterns:", t["q"], " lambda:", t["lam"], " tau:", round(t["tau"], 4))
        print("c =", t["c"], "\n  sum c =", round(t["c_sum"], 3), " ||c|| =", round(t["c_norm"], 3), " max|c| =", round(t["c_max"], 3), " observed-part fit RMSE =", round(t["fit_rmse_obs"], 3))
        print("eig(A_o^T A_o):", t["eig_G"])
        print("est_z =", t["est_z"], " est =", t["est"], t["unit"], " truth =", t["truth"], " truth_z =", t["truth_z"])
        print("score =", round(t["score"], 4), " nearest pattern =", t["nearest_j"], " distances to all 9 =", t["d_all"])
        print("status", t["status"], t["reasons"], " rmse", round(t["rmse"], 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
