"""Numbers and claim checks shared by the report builders. Every qualitative claim is asserted against results/ before any text is written (resultdata.check).
Importing this module runs all checks and exposes the variables the builders use."""
import numpy as np

import resultdata as R
from resultdata import NAME, cell, check, f3, paired, pm


def pct(x, d=0):
    return f"{x:.{d}%}"


# ---------------------------------------------------------------------------------------------------------------- numbers and claims
FAIL = R.FAIL
K = R.CFG["k_per_state"]
q0 = R.F0["q"]
m1 = {m: cell("main", m, "masked_rmse", k=1) for m in R.METHODS}
m2 = {m: cell("main", m, "masked_rmse", k=2) for m in R.METHODS}
f0 = {m: cell("main", m, "full_rmse", k=0) for m in R.METHODS}
f2 = {m: cell("main", m, "full_rmse", k=2) for m in R.METHODS}
p_pn1 = paired("main", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")
p_pn2 = paired("main", 2, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")
p_rn1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "nearest_prototype")
p_rp1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "pseudo_inverse")
p_ep1 = paired("main", 1, 0.0, "masked_rmse", "error_correction", "pseudo_inverse")
p_cz1 = paired("main", 1, 0.0, "masked_rmse", "correlation", "zero_fill")
check(p_pn1["wins"] == 0 and p_pn2["wins"] == 0, "the pseudo-inverse memory is worse than the nearest stored signature on the hidden sensors in every seed")
check(p_rn1["wins"] == R.SEEDS and p_rp1["wins"] == R.SEEDS, "the mask-aware ridge is better than the nearest signature and the pseudo-inverse in every seed")
check(p_ep1["wins"] == R.SEEDS, "error correction is better than the pseudo-inverse in every seed")
check(p_cz1["wins"] == 0 and m1["correlation"] > m1["zero_fill"], "the correlation memory is worse than zero fill")
check(m1["pseudo_inverse"] < m1["zero_fill"] and m1["nearest_prototype"] < m1["zero_fill"], "memories and the baseline beat zero fill")
check(f0["zero_fill"] == 0.0, "with nothing hidden and no noise, copying the cue has zero error")

noise = {s: {m: cell("noise", m, "masked_rmse", k=1, sigma=s) for m in R.METHODS} for s in R.CFG["noise_levels"]}
noise0 = {s: {m: cell("noise", m, "full_rmse", k=0, sigma=s) for m in R.METHODS} for s in R.CFG["noise_levels"]}
smax = max(R.CFG["noise_levels"])
check(noise[smax]["pseudo_inverse"] > noise[0.0]["pseudo_inverse"] and (noise[smax]["pseudo_inverse"] - noise[0.0]["pseudo_inverse"]) > 2 * (noise[smax]["nearest_prototype"] - noise[0.0]["nearest_prototype"]),
      "noise hurts the pseudo-inverse memory more than the nearest signature")
check(noise0[smax]["pseudo_inverse"] < noise0[smax]["zero_fill"], "the pseudo-inverse memory removes part of the noise")
best_denoisers = sorted((m for m in R.METHODS if m not in ("zero_fill", "correlation")), key=lambda m: noise0[smax][m])[:2]
check(set(best_denoisers) == {"masked_ridge", "nearest_prototype"} and abs(noise0[smax]["masked_ridge"] - noise0[smax]["nearest_prototype"]) < 0.005,
      "with nothing hidden at the largest noise, the mask-aware ridge and the nearest signature are within 0.005 of each other and lowest")
check(f2["error_correction"] < f2["zero_fill"] < f2["pseudo_inverse"] and f2["pseudo_inverse"] - f2["error_correction"] < 0.01, "with two hidden sensors the whole-vector errors of the memories are about the zero-fill error")

qs = sorted(set(R.S[R.S.experiment == "q_sweep"].q))
qs_pinv = {q: cell("q_sweep", "pseudo_inverse", "masked_rmse", k=1, q=q) for q in qs}
qs_near = {q: cell("q_sweep", "nearest_prototype", "masked_rmse", k=1, q=q) for q in qs}
qs_ridge = {q: cell("q_sweep", "masked_ridge", "masked_rmse", k=1, q=q) for q in qs}
qs_corr = {q: cell("q_sweep", "correlation", "masked_rmse", k=1, q=q) for q in qs}
best_q_pinv = min(qs_pinv, key=qs_pinv.get)
check(qs_pinv[max(qs)] > qs_pinv[best_q_pinv] + 0.1 and best_q_pinv < max(qs), "the pseudo-inverse memory gets worse when q grows")
check(qs_corr[max(qs)] > qs_corr[9] > 1.0, "the correlation memory gets worse with more stored patterns")
check(max(qs) < R.F0["p"], "the largest q stays below p, so A A^+ never reaches the identity")

blends = R.CFG["similarity_blend"]
sim_pinv = [cell("similarity", "pseudo_inverse", "masked_rmse", k=1, blend=b) for b in blends]
sim_near = [cell("similarity", "nearest_prototype", "masked_rmse", k=1, blend=b) for b in blends]
sim_corr = [cell("similarity", "correlation", "masked_rmse", k=1, blend=b) for b in blends]
sim_ec = [cell("similarity", "error_correction", "masked_rmse", k=1, blend=b) for b in blends]
sim_x = [R.S[(R.S.experiment == "similarity") & (R.S.blend == b) & (R.S.method == "pseudo_inverse")].mean_similarity.iloc[0] for b in blends]
check(max(sim_pinv) - min(sim_pinv) < 0.05, "the computed pseudo-inverse errors stay close across key similarities")
check(all(a < b for a, b in zip(sim_near, sim_near[1:])), "the nearest-signature baseline gets worse as the keys become similar")
check(min(sim_corr) > 1.0, "the correlation memory stays bad at every similarity")

# grouped holdout: the comparison is made with means, per-seed counts and the paired spread (not with 'never')
GM = ("zero_fill", "nearest_prototype", "pseudo_inverse", "masked_ridge")
gr = {(m, k): (cell("main", m, "masked_rmse", k=k), cell("grouped", m, "masked_rmse", k=k)) for m in GM for k in (1, 2)}
check(all(g > r for r, g in gr.values()), "on average every method has the larger hidden-feature error on the grouped holdout")


def seeds_grouped_higher(m, k):
    a = R.RAW[(R.RAW.experiment == "main") & (R.RAW.k_hidden == k) & (R.RAW.sigma == 0.0) & (R.RAW.method == m)].set_index("seed").masked_rmse
    g = R.RAW[(R.RAW.experiment == "grouped") & (R.RAW.k_hidden == k) & (R.RAW.sigma == 0.0) & (R.RAW.method == m)].set_index("seed").masked_rmse
    return int((g > a).sum()), a, g


gh = {m: seeds_grouped_higher(m, 1)[0] for m in GM}
check(min(gh.values()) < R.SEEDS and min(gh.values()) >= 1, "the grouped holdout is harder on average but not in every seed for every method")
pg = {k: paired("grouped", k, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype") for k in (1, 2)}
check(pg[1]["wins"] == 1 and pg[2]["wins"] == 0, "grouped: the plain pseudo-inverse beats the nearest signature in 1 of 5 seeds with one hidden sensor and 0 of 5 with two")
GSIZES = [f["counts"]["test"] for f in sorted((f for f in R.FACTS_ALL if f["split"] == "grouped"), key=lambda f: f["seed"])]
check(len(GSIZES) == R.SEEDS and GSIZES == [429, 344, 244, 387, 265], "the grouped test cohorts have the sizes quoted in the audit")

ps = R.S[R.S.experiment == "per_sensor"]
pin = ps[ps.method == "pseudo_inverse"].set_index("sensor").masked_rmse_mean.sort_values()
near = ps[ps.method == "nearest_prototype"].set_index("sensor").masked_rmse_mean
easy, hard = list(pin.index[:3]), list(pin.index[-3:])
near_wins = [s for s in pin.index if near[s] < pin[s]]
pinv_wins = [s for s in pin.index if pin[s] < near[s]]
check(len(near_wins) >= 5 and len(pinv_wins) >= 3, "the per-sensor picture is mixed")

ec_h = R.RES["curves"]
curve_final = {e: (h[-1][0], h[-1][1], h[-1][2], h[-1][3]) for e, h in ec_h.items()}
MAXE, TOL = R.CFG["max_epochs"], R.CFG["tol"]
check(R.F0["ec_epochs"] == MAXE and R.F0["ec_final_training_error"] > TOL, "error correction with eta = 0.5 stops at the epoch limit without reaching the tolerance")
check(ec_h["1.0"][-1][0] < MAXE and ec_h["1.0"][-1][1] < TOL, "error correction with eta = 1 reaches the tolerance before the epoch limit")

# numerical structure of the stored keys, and the truncated pseudo-inverse (our numerical variation)
ALL = R.FACTS_ALL
check(all(f["rank_A"] == f["q"] and f["numerical_rank"] == f["q"] - 1 for f in ALL), "numpy reports rank q while the numerical rank is q - 1, in every run")
check(all(f["pinv_keeps"] == f["q"] and f["matrix_rank_keeps"] == f["q"] for f in ALL), "both numpy cutoffs (pinv rcond 1e-15 and matrix_rank max(p,q) eps) keep the rounding-level singular value in every run")
check(all(f["dependence_residual"] < 1e-8 for f in ALL), "the stored signatures are dependent by construction (weighted sum is zero) in every run")
check(all(0.9 < f["pinv_spurious_direction_norm"] < 1.1 for f in ALL), "the plain pseudo-inverse differs from the rank q - 1 projector by one direction of norm about 1")
chap_ps = R.CUT[R.CUT.variant == "chapter_pinv"].set_index("seed").test_k1
r8_ps = R.CUT[R.CUT.variant == "rank_8"].set_index("seed").test_k1
sel_ps, sel_ranks = R.cut_selected(), [int(x) for x in R.cut_selected("rank_kept")]
near_ps, ridge_ps = R.main_per_seed("nearest_prototype"), R.main_per_seed("masked_ridge")
chap_k1, rank8_k1 = float(chap_ps.mean()), float(r8_ps.mean())
n_r8 = int((r8_ps < chap_ps).sum()); n_sel_chap = int((sel_ps < chap_ps).sum()); n_sel_near = int((sel_ps < near_ps).sum()); n_sel_ridge = int((sel_ps < ridge_ps).sum())
check(abs(chap_k1 - m1["pseudo_inverse"]) < 1e-9, "the cutoff experiment's chapter pseudo-inverse row equals the main table")
check(n_r8 == R.SEEDS and n_sel_chap == R.SEEDS, "removing the rounding-noise direction, and the validation-chosen truncation, lower the error in every seed")
check(sel_ps.mean() > m1["masked_ridge"], "the mask-aware ridge is still better than the truncated pseudo-inverse")
check(abs(m1["error_correction"] - rank8_k1) < 0.01, "error correction after 2000 epochs is within 0.01 of the rank q - 1 pseudo-inverse")
check(FAIL["norm_pinv_output"] < FAIL["norm_cue"] and FAIL["rmse_pinv_numerical_rank"] > 1.0 and FAIL["norm_cue"] > 2 * FAIL["median_norm_test_cycle"],
      "in the PS4 failure the projection does not increase the norm, removing the rounding direction does not remove the failure, and the cycle is far from typical")

# ---- the accept/flag gate (Experiment A of EXPERIMENT_PLAN.md)
G = lambda split, m, metric, k=1, sigma=0.0, keys="centroid", stat="mean": R.gate(split, keys, k, sigma, m, metric, stat)   # noqa: E731
GATE_M = ["pseudo_inverse", "error_correction", "nearest_prototype", "masked_ridge"]
for split in ("random", "grouped"):
    for k in (1, 2):
        for m in GATE_M:
            d = R.gate_seeds(split, "centroid", k, 0.0, m)
            check(bool(((d.rmse_acc < d.rmse_flag) & (d.rmse_acc < d.rmse_random_acc)).all()), f"gate: accepted error is below both the flagged error and a random subset in every seed ({split}, k={k}, {m})")
            check(abs(float(d.accepted_frac.mean()) - R.CFG["gate"]["target_accept_fraction"]) < 0.04, f"gate: accepted fraction near the 80% validation target ({split}, k={k})")
GP = "pseudo_inverse"
gain_vs_oracle = (G("random", GP, "rmse_all") - G("random", GP, "rmse_acc")) / (G("random", GP, "rmse_all") - G("random", GP, "rmse_oracle_acc"))
check(0.3 < gain_vs_oracle < 0.7, "the gate reaches roughly half of the improvement an oracle of the same size reaches")
check(G("random", GP, "auroc") < 0.65 and G("random", GP, "spearman") < 0.25, "the score ranks individual plain-pseudo-inverse errors only weakly")
check(G("random", GP, "bad_rate_acc") > 0.02, "a few percent of accepted pseudo-inverse estimates still have a hidden RMSE above 1")
check(G("random", GP, "accepted_frac", sigma=0.5) < 0.2 and G("grouped", GP, "accepted_frac", sigma=0.5) < 0.5, "the threshold calibrated without noise flags most noisy cues")
ps4g = R.RES["gate_ps4_case"]
check(ps4g["centroid"]["sensor"] == "PS4" and not ps4g["centroid"]["accepted"] and ps4g["centroid"]["score_percentile_among_test_cases"] > 0.99, "the PS4 failure case is flagged and sits above the 99th score percentile")
sens = R.GPS[(R.GPS["keys"] == "centroid") & (R.GPS.method == GP) & (R.GPS.split == "random")].groupby("sensor")[["accepted_frac", "rmse_all", "rmse_acc", "rmse_flag"]].mean()
sens["gap"] = sens.rmse_flag - sens.rmse_acc
check(sens.gap.idxmin() == "PS4" and sens.rmse_acc.idxmax() == "PS4" and (sens.gap > 0).all(), "PS4 has the smallest accepted-versus-flagged gap and the largest accepted error, and flagged is worse than accepted for every sensor")
sens_g = R.GPS[(R.GPS["keys"] == "centroid") & (R.GPS.method == GP) & (R.GPS.split == "grouped")].groupby("sensor")[["accepted_frac", "rmse_acc", "rmse_flag"]].mean()
check(bool((sens_g.rmse_flag > sens_g.rmse_acc).all()), "grouped split: flagged is worse than accepted for every sensor")

# ---- the key-choice comparison (Experiment B)
FC = [f for sp in ("random", "grouped") for f in R.sel_facts(sp, "centroid")]
FR = [f for sp in ("random", "grouped") for f in R.sel_facts(sp, "real_cycle")]
check(len(FC) == len(FR) == 2 * R.SEEDS, "ten runs per key rule")
check(all(f["numerical_rank"] == f["q"] - 1 for f in FC) and all(f["numerical_rank"] == f["q"] and f["pinv_keeps"] == f["q"] and f["sigma_rel"][-1] > 1e-2 for f in FR),
      "centroid keys have numerical rank 8 and real-cycle keys numerical rank 9 with a genuine smallest singular value above 1e-2 of the largest, in every run")
check(all(f["cond_A"] < 100 for f in FR) and all(f["cond_A"] > 1e12 for f in FC), "the condition number of real-cycle keys is below 100, that of the centroid keys above 1e12")
check(float(np.mean([f["mean_abs_similarity"] for f in FR])) < float(np.mean([f["mean_abs_similarity"] for f in FC])), "real-cycle keys are on average somewhat less similar than the centroid keys")
check(float(np.mean([f["stored_key_recall_error"]["correlation"] for f in FR])) < float(np.mean([f["stored_key_recall_error"]["correlation"] for f in FC])), "the cross-talk error of the correlation memory is somewhat smaller for real-cycle keys")
check(max(f["stored_key_recall_error"]["pseudo_inverse"] for f in FR) < 1e-10 < min(f["stored_key_recall_error"]["pseudo_inverse"] for f in FC), "real-cycle keys give machine-precision clean-key recall with the plain pseudo-inverse, centroid keys do not")
KD = {}
for split in ("random", "grouped"):
    for m in R.METHODS:
        a, b = R.key_seeds(split, "centroid", 1, m), R.key_seeds(split, "real_cycle", 1, m)
        KD[(split, m)] = (float(a.mean()), float(b.mean()), float((b - a).mean()), float((b - a).std(ddof=1)) if m != "zero_fill" else 0.0, int((b < a).sum()))
check(abs(KD[("random", "pseudo_inverse")][2]) < 0.01 and abs(KD[("grouped", "pseudo_inverse")][2]) < 0.015, "the hidden-feature error of the plain pseudo-inverse hardly changes with real-cycle keys")
check(KD[("random", "masked_ridge")][2] > 0.02 and KD[("random", "masked_ridge")][4] == 0, "the mask-aware ridge is worse with real-cycle keys in every ordinary-split seed")
check(KD[("random", "pseudo_inverse")][1] > rank8_k1 + 0.01, "real-cycle keys do not reach the error of the centroid memory with the rounding direction removed")
kg = {m: (G("random", m, "rmse_acc", keys="centroid"), G("random", m, "rmse_acc", keys="real_cycle")) for m in GATE_M}
for split in ("random", "grouped"):
    for m in GATE_M:
        d = R.gate_seeds(split, "real_cycle", 1, 0.0, m)
        check(bool(((d.rmse_acc < d.rmse_flag) & (d.rmse_acc < d.rmse_random_acc)).all()), f"gate with real-cycle keys: accepted error below flagged and random in every seed ({split}, {m})")
ps4r = ps4g["real_cycle"]
check(not ps4r["accepted"], "the PS4 failure case is also flagged with real-cycle keys")
DM = R.DEMO["cases"]
ps4d, typd = DM["ps4_failure"], DM["typical_accepted"]
check(not ps4d["keys"]["centroid"]["accepted"] and not ps4d["keys"]["real_cycle"]["accepted"] and typd["keys"]["centroid"]["accepted"] and typd["keys"]["real_cycle"]["accepted"], "the demo cases: PS4 flagged and the typical case accepted, with both key sets")
e3 = R.VER["chapter2_exercise_3"]
check(all(e3["checks"].values()), "the Chapter 2 Exercise 3 checks against slide 18 all pass")
check(0.25 < e3["clean_recall_error"] / e3["output_error"] + 0.0 and e3["perturbation_gain"] < 2 and e3["total_to_input_ratio"] > 10, "Exercise 3: most of the printed total error is cross-talk that exists with no noise")
e1 = R.VER["chapter2_exercise_1"]
check(all(e1["checks"].values()), "the Chapter 2 Exercise 1 checks pass")
