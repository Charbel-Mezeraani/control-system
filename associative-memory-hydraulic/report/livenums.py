"""Numbers shared by the report and the slides that are not in the older result files: the runtime audit, the latency from the saved demo transcript, the two live examples computed by
running the real recover() on the saved bundle, and the PS4 zero-state analysis. Each is checked against the saved benchmark before it is used."""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import resultdata as R  # noqa: E402
from claims import G, cell, check, noise, qs_near, qs_pinv, qs_ridge, smax  # noqa: E402
from recovery import RecoveryModel, cycle_cue, recover  # noqa: E402

ROOT = R.ROOT

# ------------------------------------------------------------------------------------------------ numbers that are not in the older result files
AUD = __import__("pandas").read_csv(ROOT / "results" / "recovery_audit.csv")
aud = AUD.groupby("split").mean(numeric_only=True)
for split, exp in (("random", "main"), ("grouped", "grouped")):
    check(abs(aud.loc[split, "hidden_rmse_all"] - cell(exp, "masked_ridge", "masked_rmse", k=1)) < 1e-6, f"the runtime audit's hidden-feature RMSE equals the saved ridge benchmark ({split})")
    check(abs(aud.loc[split, "gate_accept_rate"] - G(split, "masked_ridge", "accepted_frac")) < 1e-6, f"the runtime audit's gate acceptance equals the saved gate table ({split})")
check((aud.nonfinite_rate == 0).all() and (aud.invalid_output_rate > 0).all(), "the runtime audit has no non-finite estimates but a nonzero rate of negative standard deviations")
check((aud.accept_rate < aud.gate_accept_rate).all(), "rejecting negative standard deviations lowers the acceptance rate")
tx_t = (ROOT / "results" / "live_demo_transcript_typical_accepted.txt").read_text(encoding="utf-8")
LAT_INF = float(re.search(r"median of \d+ calls ([0-9.]+) ms", tx_t).group(1))
LAT_PREP = float(re.search(r"median ([0-9.]+) ms", tx_t).group(1))

z = np.load(ROOT / "results" / "live_demo_bundle.npz", allow_pickle=False)
MODEL = RecoveryModel.from_arrays(z)
HELD = z["heldout_X"]
LIVE = {}
for label, (cyc, sensor) in {"TS3": (405, "TS3"), "PS4": (0, "PS4")}.items():
    h = MODEL.missing_features(sensor)[1]
    res = recover(MODEL, cycle_cue(HELD[cyc], h), sensor)
    e = res.estimates[0]
    zt = (HELD[cyc][h] - MODEL.mean[h]) / MODEL.std[h]
    LIVE[label] = {"res": res, "est": e, "truth": HELD[cyc][h], "rmse": float(np.sqrt(np.mean((MODEL.to_standardized(res.repaired)[h] - zt) ** 2)))}
    saved = R.DEMO["cases"]["typical_accepted" if label == "TS3" else "ps4_failure"]["keys"]["centroid"]
    check(abs(res.score - saved["score"]) < 1e-9 and (res.status == "ACCEPT") == saved["accepted"] and abs(LIVE[label]["rmse"] - saved["rmse_hidden"]["masked_ridge"]) < 1e-9, f"the live {label} example reproduces the saved demo case")
check(LIVE["TS3"]["res"].status == "ACCEPT" and LIVE["PS4"]["res"].status == "FLAG" and LIVE["PS4"]["truth"][0] == 0.0 and LIVE["PS4"]["truth"][1] == 0.0, "TS3 is accepted, PS4 is flagged, and the measured PS4 mean and std are exactly zero")

PS4 = json.loads((ROOT / "results" / "ps4_zero_state.json").read_text(encoding="utf-8"))
check(0.5 < PS4["share_zero"] < 0.6 and PS4["by_cooler"]["100"]["share_zero"] == 0.0 and PS4["by_cooler"]["20"]["share_zero"] > 0.8 and PS4["mean_zero_but_std_not"] == 0, "PS4 is exactly zero in more than half of all cycles, never at full cooler efficiency, and mean and std are zero together")
check(PS4["cells"]["nonzero_accepted"]["rmse"] > 2 * PS4["cells"]["zero_accepted"]["rmse"] and PS4["cells"]["zero_flagged"]["rmse"] > PS4["cells"]["zero_accepted"]["rmse"] and PS4["cells"]["nonzero_flagged"]["rmse"] > PS4["cells"]["nonzero_accepted"]["rmse"],
      "accepted PS4 cases with a non-zero truth have more than twice the error of accepted zero-truth cases, and flagged cases are worse than accepted in both groups")
check(abs(PS4["cells"]["zero_accepted"]["n"] + PS4["cells"]["zero_flagged"]["n"] + PS4["cells"]["nonzero_accepted"]["n"] + PS4["cells"]["nonzero_flagged"]["n"] - sum(f["counts"]["test"] for f in R.FACTS_ALL if f["split"] == "random")) == 0, "the PS4 groups cover every ordinary-split test cycle of the five seeds")
check(qs_ridge[15] < qs_ridge[9] and qs_near[15] < qs_near[9] and qs_pinv[15] > qs_pinv[9] and noise[smax]["masked_ridge"] > noise[smax]["nearest_prototype"] and noise[0.5]["masked_ridge"] < noise[0.5]["nearest_prototype"],
      "ridge and nearest pattern improve from q = 9 to 15 while the pseudo-inverse worsens; ridge beats nearest at sigma 0.5 but not at the largest sigma")



# ------------------------------------------------------------------------------------------------ large errors passing the gate (ridge, one hidden sensor, no noise) and the negative-mean diagnostic
def _large(split):
    d = R.gate_seeds(split, "centroid", 1, 0.0, "masked_ridge")
    bad = d.bad_rate_all * d.n_cases
    fl = d.bad_flagged_share * bad
    return {"n": int(d.n_cases.sum()), "bad": int(round(bad.sum())), "share": float(d.bad_flagged_share.mean()), "pooled": float(fl.sum() / bad.sum())}


LG = {sp_: _large(sp_) for sp_ in ("random", "grouped")}
NM_RAW = json.loads((ROOT / "results" / "negative_mean_diagnostic.json").read_text(encoding="utf-8"))
NM = {sp_: NM_RAW["splits"][sp_]["by_sensor"]["PS4"] for sp_ in ("random", "grouped")}
NMT = {sp_: NM_RAW["splits"][sp_]["totals"] for sp_ in ("random", "grouped")}
FLOOR = NM_RAW["floor_bar"]
GCAL = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
SEEDS_ = len(R.CFG["seeds"])
MOVED = {sp_: int(round(aud.loc[sp_, "n_moved_accept_to_flag"] * SEEDS_)) for sp_ in ("random", "grouped")}
check(all(b["negative_mean"] == 0 for sp_ in ("random", "grouped") for sn, b in NM_RAW["splits"][sp_]["by_sensor"].items() if sn != "PS4") and NM["random"]["negative_mean"] > 0, "only PS4 ever gets a negative mean estimate")
check(abs(FLOOR + 1.01325) < 1e-12, "the assumed floor is minus one standard atmosphere")
check(all(MOVED[sp_] == NM[sp_]["below_floor_accept_before"] for sp_ in MOVED), "the post-hoc pressure check moves exactly the PS4 estimates below the floor that the runtime had accepted")
check(all(NM[sp_]["negative_mean_accept_after_floor_check"] == NM[sp_]["between_accept_before"] for sp_ in MOVED), "after the check, the accepted negative-mean estimates are exactly those between the floor and 0")
check(abs(aud.loc["random", "bad_flagged_share_before_mean_check"] - LG["random"]["share"]) < 1e-9 and abs(1 - LG["random"]["share"] - 0.382) < 0.001 and LG["random"]["bad"] == 814 and LG["random"]["n"] == 30940,
      "ordinary split: the runtime ACCEPT before the pressure check and the gate alone flag the same 61.8% of the 814 large errors among 30,940 cases")
check(aud.loc["grouped", "bad_flagged_share_before_mean_check"] > LG["grouped"]["share"], "grouped split: the validity rules flag a few more large errors than the gate alone")
check((aud.nonfinite_rate == 0).all() and (aud.negative_std_rate > 0).all() and (aud.negative_std_rate == aud.invalid_output_rate).all(), "non-finite estimates are 0% and the invalid outputs are exactly the negative standard deviations")
check((aud.accept_rate < aud.accept_rate_before_mean_check).all() and (aud.hidden_rmse_moved_cases > aud.hidden_rmse_accepted_before_mean_check).all(), "the pressure check lowers acceptance and moves cases whose error is above the accepted average")
check(GCAL["checks"]["all_equal"], "the threshold does not depend on test cycles or on hidden values (gate_calibration.json)")
