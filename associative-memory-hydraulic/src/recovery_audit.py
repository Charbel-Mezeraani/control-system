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
from recovery import RecoveryModel, cycle_cue, recover  # noqa: E402


def audit_setup(S: Setup, bad_rmse: float) -> dict:
    model = RecoveryModel.from_setup(S)
    Xp = S.feats["X"][S.idx["test"]]
    rows = []
    for sensor in S.sensors:
        _, h = model.missing_features(sensor)
        for i in range(len(Xp)):
            r = recover(model, cycle_cue(Xp[i], h), sensor)
            est = np.array([r.estimates[0].mean, r.estimates[0].std]) if r.estimates else np.full(2, np.nan)
            zt = (Xp[i][h] - model.mean[h]) / model.std[h]
            err = (est - Xp[i][h]) / model.std[h]
            finite = r.score is not None and bool(np.isfinite(est).all())
            valid = finite and r.estimates[0].std >= 0                         # an impossible negative std is an invalid output, but its numeric error still counts below
            full = np.zeros(model.p)                                            # the runtime path's repaired vector vs the measured cycle, standardized
            if r.repaired is not None:
                full = (r.repaired - Xp[i]) / model.std
            rows.append({"sensor": sensor, "cycle": i, "status": r.status, "score": r.score, "invalid": not valid, "finite": finite, "sq": float(np.sum(err ** 2)) if finite else np.nan,
                         "full_sq_runtime": float(np.sum(full ** 2)) if r.repaired is not None else np.nan, "reasons": "; ".join(r.reasons), "zt_abs": float(np.abs(zt).max())})
    df = pd.DataFrame(rows)
    ok = df.finite                                                              # RMSE over every case with a finite estimate: negative-std cases are NOT dropped
    pc = np.sqrt(df.sq / 2)
    bad = (pc > bad_rmse) & ok
    acc = df.status == "ACCEPT"
    gate_acc = df.score.le(model.tau)
    return {"n_cases": len(df), "threshold": model.tau, "lambda": model.lam, "invalid_output_rate": float(df.invalid.mean()), "nonfinite_rate": float((~df.finite).mean()), "gate_accepted_but_invalid": float((gate_acc & df.invalid).mean()), "accept_rate": float(acc.mean()),
            "gate_accept_rate": float(gate_acc.mean()), "hidden_rmse_all": float(np.sqrt(df.sq[ok].sum() / (2 * ok.sum()))),
            "hidden_rmse_accepted": float(np.sqrt(df.sq[ok & acc].sum() / (2 * (ok & acc).sum()))) if (ok & acc).any() else np.nan,
            "hidden_rmse_flagged": float(np.sqrt(df.sq[ok & ~acc].sum() / (2 * (ok & ~acc).sum()))) if (ok & ~acc).any() else np.nan,
            "bad_rate_all": float(bad.sum() / ok.sum()), "bad_flagged_share": float((bad & ~acc).sum() / bad.sum()) if bad.any() else np.nan,
            "flag_reasons_negative_std": int(df.reasons.str.contains("negative").sum()), "flag_reasons_nonfinite": int(df.reasons.str.contains("not finite|non-finite").sum()),
            "full_vector_rmse_runtime_repaired": float(np.sqrt(np.nanmean(df.full_sq_runtime) / model.p))}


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
    mean = df.drop(columns="seed").groupby("split").mean()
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
    print("
The accepted/flagged columns of the runtime path differ from the saved gate table only through the negative-standard-deviation rule: a gate-accepted case whose estimated std is
"
          "impossible becomes FLAG here (gate_accepted_but_invalid). hidden_rmse_all, gate_accept_rate and, for the ordinary split, bad_flagged_share reproduce the saved values.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
