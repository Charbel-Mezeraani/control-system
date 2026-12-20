"""DIAGNOSTIC (post-hoc, exploratory): negative estimated MEANS of the runtime recover(). Writes results/negative_mean_diagnostic.json.

    python src/negative_mean_check.py        # about 1 minute; needs data/processed/features.npz

Why it exists: examining test outcomes we noticed that the ridge estimate of PS4's mean is often negative, and that such cases could receive the runtime ACCEPT. The dataset documentation gives
no valid range for PS4 (only "Pressure, bar") and does not say whether it is a gauge or an absolute sensor; in the raw data no sample of any sensor is negative and PS4 is exactly 0.0 for all 6000
samples in 1,238 of 2,205 cycles, but that is an observation about this data, not a physical limit. Decision policy v2 therefore adds an ASSUMPTION-based screen, not a guaranteed limit:
recovery.PRESSURE_FLOOR_BAR = -1.01325 bar assumes a gauge sensor at standard atmosphere (a perfect vacuum). A gauge sensor references the local ambient pressure, which varies, and an
absolute sensor cannot be below 0, so estimates between the floor and 0 are NOT excluded. "Before" below = policy v1 (no floor), "after" = policy v2, both real recover() calls on the same model.

Per split (ordinary / grouped, five seeds, one hidden sensor, no noise, test cycles; the cases of src/recovery_audit.py) and per sensor it counts: cases, negative-mean estimates, those with runtime
ACCEPT BEFORE the floor check (= every reason other than the floor reason absent), those still ACCEPT AFTER it, and the split by band (below the floor / between the floor and 0).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_features  # noqa: E402
from evaluate import Setup  # noqa: E402
from recovery import POLICY_V1, POLICY_V2, PRESSURE_FLOOR_BAR, RecoveryModel, cycle_cue, recover  # noqa: E402


def main() -> int:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    feats = load_features(ROOT / "data" / "processed" / "features.npz")
    names, X = feats["names"], feats["X"]
    means_nonneg = {s: float(X[:, names.index(f"{s}_mean")].min()) for s in feats["sensors"]}
    assert all(v >= 0 for v in means_nonneg.values()), "a sensor mean is negative in the data: the diagnostic's premise fails"
    out = {"floor_bar": PRESSURE_FLOOR_BAR, "policy_before": POLICY_V1, "policy_after": POLICY_V2, "premise_min_measured_mean_per_sensor": means_nonneg, "splits": {}}
    keys = ("n", "negative_mean", "negative_mean_accept_before_floor_check", "negative_mean_accept_after_floor_check", "below_floor", "below_floor_accept_before", "between_floor_and_zero", "between_accept_before")
    for split in ("random", "grouped"):
        by_sensor = {s: dict.fromkeys(keys, 0) for s in feats["sensors"]}
        for seed in cfg["seeds"]:
            S = Setup(feats, cfg, seed, split)
            S.tune_lambda()
            model = RecoveryModel.from_setup(S)
            Xt = X[S.idx["test"]]
            for sensor in S.sensors:
                _, h = model.missing_features(sensor)
                b = by_sensor[sensor]
                for i in range(len(Xt)):
                    cue = cycle_cue(Xt[i], h)
                    r = recover(model, cue, sensor, policy=POLICY_V2)
                    r1 = recover(model, cue, sensor, policy=POLICY_V1)
                    b["n"] += 1
                    m = r.estimates[0].mean if r.estimates else np.nan
                    if not m < 0:
                        continue
                    acc_before = r1.status == "ACCEPT"
                    b["negative_mean"] += 1
                    b["negative_mean_accept_before_floor_check"] += acc_before
                    b["negative_mean_accept_after_floor_check"] += r.status == "ACCEPT"
                    if m < PRESSURE_FLOOR_BAR:
                        b["below_floor"] += 1
                        b["below_floor_accept_before"] += acc_before
                    else:
                        b["between_floor_and_zero"] += 1
                        b["between_accept_before"] += acc_before
        tot = {k: sum(b[k] for b in by_sensor.values()) for k in keys}
        out["splits"][split] = {"totals": tot, "by_sensor": by_sensor}
        p = by_sensor["PS4"]
        print(split, "PS4 cases", p["n"], "negative mean", p["negative_mean"], "ACCEPT before the floor check", p["negative_mean_accept_before_floor_check"], "after", p["negative_mean_accept_after_floor_check"],
              "| below floor", p["below_floor"], "(accepted before:", p["below_floor_accept_before"], ") between floor and 0:", p["between_floor_and_zero"], "(accepted:", p["between_accept_before"], ")", flush=True)
    (ROOT / "results" / "negative_mean_diagnostic.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote results/negative_mean_diagnostic.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
