"""Audit of the RUNTIME recovery path (src/recovery.py::recover) against the saved benchmark, one hidden sensor, no noise, test cycles only.

    python src/recovery_audit.py            # writes results/recovery_audit.csv and prints the comparison with results/summary.csv and results/gate_summary.csv

Every (test cycle, sensor) case goes through the real recover() call (cue with NaN for the missing sensor, mask by name). We report what the runtime path does, including its failures:
the fraction of cases whose output is invalid (non-finite, or a negative standard deviation in physical units) and the FLAG reasons. The hidden-feature RMSE is the benchmark's
metric (standardized units, mean and std of the hidden sensor), computed from the runtime estimate over every case with a finite estimate (invalid cases are counted, not dropped); the saved benchmark numbers are NOT rewritten. The runtime path copies observed
readings through, so its FULL-vector error is a different (smaller) quantity than the benchmark's full reconstruction error and is reported under its own name.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import load_features  # noqa: E402
from evaluate import Setup  # noqa: E402
from recovery import POLICY_V1, POLICY_V2, RANGE_REASON, RecoveryModel, cycle_cue, recover  # noqa: E402


def audit_setup(S: Setup, bad_rmse: float) -> dict:
    model = RecoveryModel.from_setup(S)
    Xp = S.feats["X"][S.idx["test"]]
    rows = []
    for sensor in S.sensors:
        _, h = model.missing_features(sensor)
        for i in range(len(Xp)):
            cue = cycle_cue(Xp[i], h)
            r = recover(model, cue, sensor, policy=POLICY_V2)                      # the current decision policy
            r1 = recover(model, cue, sensor, policy=POLICY_V1)                     # the same model and threshold under the first policy (a real call, not a re-parse of reasons)
            est = np.array([r.estimates[0].mean, r.estimates[0].std]) if r.estimates else np.full(2, np.nan)
            zt = (Xp[i][h] - model.mean[h]) / model.std[h]
            err = (est - Xp[i][h]) / model.std[h]
            finite = r.score is not None and bool(np.isfinite(est).all())
            valid = finite and r.estimates[0].std >= 0                         # an impossible negative std is an invalid output, but its numeric error still counts below
            full = np.zeros(model.p)                                            # the runtime path's repaired vector vs the measured cycle, standardized
            if r.repaired is not None:
                full = (r.repaired - Xp[i]) / model.std
            est_mean = r.estimates[0].mean if r.estimates else np.nan
            rows.append({"sensor": sensor, "cycle": i, "status": r.status, "status_before_mean_check": r1.status, "range_flag": any(RANGE_REASON in x for x in r.reasons),
                         "neg_mean": bool(finite and est_mean < 0), "neg_std": bool(finite and r.estimates[0].std < 0),
                         "score": r.score, "invalid": not valid, "finite": finite, "sq": float(np.sum(err ** 2)) if finite else np.nan,
                         "full_sq_runtime": float(np.sum(full ** 2)) if r.repaired is not None else np.nan, "reasons": "; ".join(r.reasons), "zt_abs": float(np.abs(zt).max())})
    df = pd.DataFrame(rows)
    ok = df.finite                                                              # RMSE over every case with a finite estimate: negative-std cases are NOT dropped
    pc = np.sqrt(df.sq / 2)
    bad = (pc > bad_rmse) & ok
    acc = df.status == "ACCEPT"
    accb = df.status_before_mean_check == "ACCEPT"                              # runtime ACCEPT before the post-hoc pressure-floor check
    gate_acc = df.score.le(model.tau)
    return {"model_id": model.model_id, "policy_before": POLICY_V1, "policy_after": POLICY_V2, "n_cases": len(df), "threshold": model.tau, "lambda": model.lam, "invalid_output_rate": float(df.invalid.mean()), "nonfinite_rate": float((~df.finite).mean()), "gate_accepted_but_invalid": float((gate_acc & df.invalid).mean()), "accept_rate": float(acc.mean()),
            "gate_accept_rate": float(gate_acc.mean()), "hidden_rmse_all": float(np.sqrt(df.sq[ok].sum() / (2 * ok.sum()))),
            "hidden_rmse_accepted": float(np.sqrt(df.sq[ok & acc].sum() / (2 * (ok & acc).sum()))) if (ok & acc).any() else np.nan,
            "hidden_rmse_flagged": float(np.sqrt(df.sq[ok & ~acc].sum() / (2 * (ok & ~acc).sum()))) if (ok & ~acc).any() else np.nan,
            "bad_rate_all": float(bad.sum() / ok.sum()), "bad_flagged_share": float((bad & ~acc).sum() / bad.sum()) if bad.any() else np.nan,
            "flag_reasons_negative_std": int(df.reasons.str.contains("impossible (negative)", regex=False).sum()), "flag_reasons_nonfinite": int(df.reasons.str.contains("not finite|non-finite").sum()),
            "full_vector_rmse_runtime_repaired": float(np.sqrt(np.nanmean(df.full_sq_runtime) / model.p)),
            # ---- separated categories (post-hoc, exploratory): gate-only acceptance, runtime ACCEPT before / after the pressure-floor check, and each kind of bad output on its own
            "negative_std_rate": float(df.neg_std.mean()), "negative_mean_rate": float(df.neg_mean.mean()), "implausible_mean_flag_rate": float(df.range_flag.mean()),
            "accept_rate_before_mean_check": float(accb.mean()), "moved_accept_to_flag_by_mean_check": float((accb & ~acc).mean()),
            "n_negative_mean": int(df.neg_mean.sum()), "n_negative_mean_accepted_before": int((df.neg_mean & accb).sum()), "n_negative_mean_accepted_after": int((df.neg_mean & acc).sum()),
            "n_moved_accept_to_flag": int((accb & ~acc).sum()), "n_accept_before": int(accb.sum()), "n_accept_after": int(acc.sum()),
            "hidden_rmse_accepted_before_mean_check": float(np.sqrt(df.sq[ok & accb].sum() / (2 * (ok & accb).sum()))) if (ok & accb).any() else np.nan,
            "hidden_rmse_flagged_before_mean_check": float(np.sqrt(df.sq[ok & ~accb].sum() / (2 * (ok & ~accb).sum()))) if (ok & ~accb).any() else np.nan,
            "bad_flagged_share_before_mean_check": float((bad & ~accb).sum() / bad.sum()) if bad.any() else np.nan,
            "hidden_rmse_moved_cases": float(np.sqrt(df.sq[ok & accb & ~acc].sum() / (2 * (ok & accb & ~acc).sum()))) if (ok & accb & ~acc).any() else np.nan}


def main() -> int:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    feats = load_features(ROOT / "data" / "processed" / "features.npz")
    out = []
    for split in ("random", "grouped"):
        for seed in cfg["seeds"]:
            S = Setup(feats, cfg, seed, split)
            S.tune_lambda()
            out.append({"seed": seed, "split": split, **audit_setup(S, cfg["gate"]["bad_case_rmse"])})
            print(f"seed {seed} {split}: accept {out[-1]['accept_rate']:.3f}, invalid {out[-1]['invalid_output_rate']:.4f}, hidden RMSE {out[-1]['hidden_rmse_all']:.3f}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "results" / "recovery_audit.csv", index=False)
    mean = df.drop(columns="seed").groupby("split").mean(numeric_only=True)
    summ = pd.read_csv(ROOT / "results" / "summary.csv")
    gate = pd.read_csv(ROOT / "results" / "gate_summary.csv")
    print("\nmean over 5 seeds, runtime path (one hidden sensor, no noise):")
    print(mean.T.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nsaved benchmark for comparison (results/summary.csv, results/gate_summary.csv):")
    for split in ("random", "grouped"):
        exp = "main" if split == "random" else "grouped"
        s = summ[(summ.experiment == exp) & (summ.k_hidden == 1) & (summ.method == "masked_ridge") & (summ.split == split)]
        g = gate[(gate.split == split) & (gate["keys"] == "centroid") & (gate.k_hidden == 1) & (gate.sigma == 0.0) & (gate.method == "masked_ridge")]
        print(f"  {split}: hidden RMSE {s.masked_rmse_mean.iloc[0]:.4f}; gate accepted {g.accepted_frac_mean.iloc[0]:.4f}, RMSE accepted {g.rmse_acc_mean.iloc[0]:.4f} / flagged {g.rmse_flag_mean.iloc[0]:.4f}, "
              f"bad cases flagged {g.bad_flagged_share_mean.iloc[0]:.4f}")
    print("\nSince the post-hoc pressure-floor check (noticed by examining test outcomes; exploratory) the runtime ACCEPT also requires every estimated pressure mean to be at least PRESSURE_FLOOR_BAR.\n"
          "The *_before_mean_check columns and accept_rate_before_mean_check give the runtime path WITHOUT that check; gate_accept_rate is the gate alone; negative_std_rate, negative_mean_rate,\n"
          "implausible_mean_flag_rate and nonfinite_rate are separate categories (one case can be in several). hidden_rmse_all and gate_accept_rate still reproduce the saved benchmark.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
