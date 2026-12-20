"""Builds slides/presentation_backup.pptx: the technical backup that accompanies the 11-slide main talk (slides/build_slides.py). It is for questions only: derivations, extra plots, post-hoc analyses and limits.
Run: python slides/slide_figures.py && python slides/build_slides.py && python slides/build_backup.py

Same sources and checks as the main deck: every number comes from results/ through report/claims.py and report/livenums.py; no text box may overflow.
"""
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))
sys.path.insert(0, str(HERE))

import resultdata as R  # noqa: E402
from claims import *  # noqa: E402,F401,F403
from livenums import FLOOR, GCAL, LG, LIVE, MOVED, NM, PS4, aud  # noqa: E402
import slidekit as K_  # noqa: E402
from slidekit import card, notes, picture, slide, text  # noqa: E402
import walkthrough as W  # noqa: E402

prs = K_.prs
cp = prs.core_properties
cp.title = "Technical backup: Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems"
cp.author = R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else ""
cp.last_modified_by, cp.subject = "", "Technical backup slides"
cp.created = cp.modified = dt.datetime.now()
cp.comments = "Built by slides/build_backup.py from results/"
etas, fe = list(ec_h.keys()), curve_final
MINUS = lambda v: str(v).replace("-", "−")  # noqa: E731
_model, _X, _ids, _prof = W.load()
T3, T4 = W.trace(_model, _X, 405, "TS3"), W.trace(_model, _X, 0, "PS4")
L4 = LIVE["PS4"]
CAL = next(r for r in GCAL["rows"] if r["split"] == "random" and r["seed"] == 0)

s = slide("Technical backup", "Use only when a question needs it; the main talk is slides/presentation.pptx")
text(s, ["B1  Ridge: derivation and the role of λ", "B2  The gate: numbers and large errors", "B3  PS4 and the assumed pressure floor (v1 / v2)",
         "B4  Course check: Exercise 3 and error correction", "B5  Noise, number of patterns, paired differences", "B6  Numerical rank: the keys are dependent", "B7  Whole operating conditions held out",
         "B8  Nine real cycles instead of nine centroids", "B9  What this does not show", "B10  Reproducibility and sources", "B11  Data overview (descriptive only)"], 0.8, 1.7, 11.5, 5.6, size=20, name="backup index")
notes(s, "Backup index: use only when a question needs it.")

# ---- B1
s = slide("B1  Ridge: derivation and the role of λ", "Mask-aware reconstruction, step by step")
text(s, ["Minimize J(c) = ‖A_O c − z_O‖² + λ‖c‖²: fit the observed coordinates with a mixture c of the stored keys, penalize a large mixture",
         "Gradient = 0:  2 A_Oᵀ(A_O c − z_O) + 2 λ c = 0   ⇒   (A_Oᵀ A_O + λ I) c = A_Oᵀ z_O",
         "For λ > 0 the matrix is positive definite, so c is unique:   c = (A_Oᵀ A_O + λ I)⁻¹ A_Oᵀ z_O ;   hidden values  ẑ_H = A_H c",
         f"Why λ: the nine patterns are dependent, so A_Oᵀ A_O is singular (smallest eigenvalue {T3['eig_G'][0]:.3f} in the TS3 example). Small λ trusts the observed coordinates too much: ‖c‖ = {T4['c_norm']:.1f} for PS4 against {T3['c_norm']:.1f} for TS3",
         f"λ is chosen on validation cycles from {{1e-4, …, 10}} (one and two missing sensors, noise 0 and 0.5); λ = 0.1 won in all ten setups",
         "With nothing hidden and λ → 0 it reduces to the pseudo-inverse recall; hidden values never enter (both tested)"], 0.6, 1.7, 12.2, 5.5, size=19, name="b1 bullets")
notes(s, "Derivation: set the gradient of the penalized least-squares cost to zero. The matrix A_O transpose A_O plus lambda I is positive definite for lambda greater than zero, so the solution is unique. Lambda matters because the nine patterns are linearly dependent by construction: the centroids of a centred training set have a weighted sum of zero.")

# ---- B2
s = slide("B2  The gate: numbers and large errors", "Ridge estimate, one hidden sensor, no noise, five seeds")
picture(s, "ieee_fig3_gate.png", 0.35, 1.6, 4.9, 5.6)
text(s, [f"Seed 0: τ = {CAL['tau']:.3f} from {CAL['n_val_scores']:,} validation scores; the gate alone accepts {pct(aud.loc['random', 'gate_accept_rate'], 1)} / {pct(aud.loc['grouped', 'gate_accept_rate'], 1)} of test cases (ordinary / grouped), target 80%",
         f"Ridge error {f3(G('random', 'masked_ridge', 'rmse_acc'))} accepted, {f3(G('random', 'masked_ridge', 'rmse_flag'))} flagged; better than a random subset in every seed, both splits",
         f"A large error is a case with hidden-feature RMSE above 1: {LG['random']['bad']} of {LG['random']['n']:,} ordinary cases; {pct(LG['random']['share'])} are flagged by the gate, {pct(1 - LG['random']['share'])} pass (mean of per-seed shares; pooled {pct(LG['random']['pooled'])} flagged)",
         f"Grouped split: {pct(1 - LG['grouped']['share'])} pass the gate alone, {pct(1 - aud.loc['grouped', 'bad_flagged_share'])} pass the runtime ACCEPT (policy v2)",
         f"Calibrated without noise: at σ = 0.5 it accepts only {pct(G('random', GP, 'accepted_frac', sigma=0.5), 1)} of the pseudo-inverse cases; rank correlation of score and error {G('random', 'masked_ridge', 'spearman'):.2f}"], 5.5, 1.7, 7.5, 5.5, size=16, name="b2 bullets")
notes(s, "Panel a: if we accept the cases with the lowest scores first, the error of the accepted set stays below the all-cases line but far above the oracle. Panel b: flagged cases are worse for every sensor, PS4 has the largest accepted error. The large-error definition: per-case hidden-feature RMSE above 1 standardized unit.")

# ---- B3
s = slide("B3  PS4 and the assumed pressure floor (v1 / v2)", "Post hoc and exploratory: we noticed negative PS4 means by examining test outcomes")
picture(s, "ieee_fig4_live.png", 0.35, 1.6, 5.9, 3.6)
text(s, [f"PS4 reads exactly zero in {PS4['n_zero']:,} of {PS4['n_cycles']:,} cycles ({pct(PS4['share_zero'])}); accepted ridge error {PS4['cells']['zero_accepted']['rmse']:.2f} (truth 0) against {PS4['cells']['nonzero_accepted']['rmse']:.2f} (truth not 0)",
         f"Negative PS4 means: {NM['random']['negative_mean']} of {NM['random']['n']:,} ordinary cases, {NM['random']['negative_mean_accept_before_floor_check']} ACCEPTed under policy v1; grouped {NM['grouped']['negative_mean']} of {NM['grouped']['n']:,}, {NM['grouped']['negative_mean_accept_before_floor_check']} ACCEPTed",
         f"v2 adds an ASSUMED floor of {MINUS(FLOOR)} bar (a gauge sensor at standard atmosphere): it moves {MOVED['random']} / {MOVED['grouped']} cases to FLAG; {NM['random']['negative_mean_accept_after_floor_check']} / {NM['grouped']['negative_mean_accept_after_floor_check']} negative means between the floor and 0 still get ACCEPT",
         "Not a guaranteed limit: the dataset does not say whether PS4 is gauge or absolute, a gauge sensor references the local atmosphere, and an absolute sensor's floor would be 0",
         f"Runtime ACCEPT v1 → v2 (ordinary / grouped): {pct(aud.loc['random', 'accept_rate_before_mean_check'], 1)} → {pct(aud.loc['random', 'accept_rate'], 1)} / {pct(aud.loc['grouped', 'accept_rate_before_mean_check'], 1)} → {pct(aud.loc['grouped', 'accept_rate'], 1)}; negative std {pct(aud.loc['random', 'negative_std_rate'], 2)} / {pct(aud.loc['grouped', 'negative_std_rate'], 2)}; non-finite 0%"], 6.4, 1.65, 6.6, 5.6, size=14.5, name="b3 bullets")
text(s, f"TS3 (left): score {LIVE['TS3']['res'].score:.2f}, ACCEPT.  PS4 (right): score {L4['res'].score:.2f}, FLAG, ridge {L4['est'].mean:.1f} bar, measured 0.", 0.45, 5.4, 5.8, 1.2, size=14, bullet=False, name="b3 foot")
notes(s, "model_id identifies the stored model only; the result names the decision policy separately: validity-v1 or validity-v2+assumed-pressure-floor. The saved audit contains both decisions per case. How we would establish a valid range before real use: sensor datasheet and P&ID (range, gauge or absolute, fault outputs), the data owners' explanation of PS4's exact zeros, reviewed per-sensor limits, validation on data not used to notice the problem.")

# ---- B4
s = slide("B4  Course check: Exercise 3 and error correction", "Chapter 2, slides 17-18: correlation memory on three unit keys, applied to the noisy key a₃′")
picture(s, "ieee_fig6_course.png", 0.4, 1.7, 7.0, 4.6)
text(s, ["Our code reproduces the matrix and the response printed on slide 18",
         f"Error vector b₃′ − b₃ = (M a₃ − b₃) + M (a₃′ − a₃): a cross-talk vector (norm {e3['clean_recall_error']:.4f}) plus a noise vector (norm {e3['perturbation_only_output']:.4f})",
         f"Norms of vectors do not add: the two norms sum to {e3['clean_recall_error'] + e3['perturbation_only_output']:.4f}, more than the total norm {e3['output_error']:.4f}; the cross-talk vector dominates",
         f"The noise itself is enlarged only {e3['perturbation_gain']:.2f}×, not tenfold; printed {e3['output_error']:.3f} vs {e3['input_error']:.3f} compares total error with input change",
         "η‖a‖²: residual × (1 − η‖a‖²); at 2 it flips sign without shrinking, above 2 it grows; the code refuses ≥ 2",
         f"η = {etas[1]}: stopped at {MAXE} epochs, training error {fe[etas[1]][1]:.1e} > {TOL:g}: not converged. η = {etas[2]} converges ({int(fe[etas[2]][0])} epochs)"], 7.6, 1.7, 5.5, 5.5, size=14, name="b4 bullets")
text(s, "[Exercise values: to be completed. Our transcription of slides 17-18 has not yet been compared with the original course PDF.]" if not R.PDF_CHECKED else "Transcription compared with the original course PDF.", 0.6, 6.7, 12.2, 0.5, size=12, color=K_.ORANGE, bullet=False, name="b4 pdf note")
notes(s, "Exercise 3: three unit keys, a noisy third key. The two printed norms look like a tenfold amplification. Splitting the error VECTOR into the cross-talk vector and the vector caused by the noise shows that cross-talk dominates and that the noise is enlarged only 1.27 times. The norms of the two parts do not add up to the total norm, because they are vectors. The sign-off of our transcription against the original PDF is a remaining check of the authors.")

# ---- B5
s = slide("B5  Noise, number of patterns, paired differences", "One sensor hidden, mean over 5 seeds")
picture(s, "ieee_fig5_sweeps.png", 0.4, 1.7, 7.4, 4.0)
text(s, [f"Pseudo-inverse − nearest pattern: {p_pn1['diff']:+.3f} (better in {p_pn1['wins']} of {R.SEEDS} seeds)", f"Error correction − pseudo-inverse: {p_ep1['diff']:+.3f} ({p_ep1['wins']} of {R.SEEDS})",
         f"Ridge − nearest: {p_rn1['diff']:+.3f} ({p_rn1['wins']} of {R.SEEDS});  ridge − pseudo-inverse: {p_rp1['diff']:+.3f} ({p_rp1['wins']} of {R.SEEDS})",
         f"More patterns hurt the pseudo-inverse beyond q = {best_q_pinv}; nearest and ridge improve up to q = 15", "Five seeds describe the consistency of a sign, not significance"], 8.0, 1.8, 5.0, 5.4, size=16, name="b5 bullets")
notes(s, "Noise hurts the pseudo-inverse more than the nearest pattern; the ridge wins up to sigma 0.5 but not at sigma 1. The test cohorts are reused across these sweeps, so they are descriptive. q = 9 was fixed in the configuration, not chosen by the sweep.")

# ---- B6
s = slide("B6  Numerical rank: the stored keys are dependent", f"Numerical rank {R.F0['numerical_rank']} of {q0}, although NumPy reports {R.F0['rank_A']}")
picture(s, "fig13_svd_cutoff.png", 0.4, 1.65, 12.5, 3.55)
text(s, [f"Centroids of a standardized training set sum to zero, weighted: the keys are dependent by construction (residual {R.F0['dependence_residual']:.0e})",
         f"The plain pinv keeps one rounding-level direction (norm {R.F0['pinv_spurious_direction_norm']:.2f}); removing it lowers the error {f3(m1['pseudo_inverse'])} → {f3(rank8_k1)}",
         "Error correction never creates that direction, which is why it is slightly better", "Real-cycle keys are independent but do not improve recovery"], 0.6, 5.25, 12.2, 2.15, size=14, name="b6 bullets")
notes(s, "Three different cutoffs appear: pinv's default 1e-15, matrix_rank's max(p,q) eps, and our diagnostic 1e-10. The smallest singular value is above the first two, so both keep it.")

# ---- B7
s = slide("B7  Whole operating conditions held out", "Grouped split: a condition never appears in training")
picture(s, "fig11_grouped_split.png", 0.4, 1.7, 7.4, 4.5)
text(s, [f"Ridge {f3(gr[('masked_ridge', 1)][0])} → {f3(gr[('masked_ridge', 1)][1])}; pseudo-inverse {f3(gr[('pseudo_inverse', 1)][0])} → {f3(gr[('pseudo_inverse', 1)][1])}",
         f"Grouped cohorts have {', '.join(str(x) for x in GSIZES)} test cycles against {R.F0['counts']['test']}: a comparison of means over different cohorts",
         f"The plain pseudo-inverse beats the nearest pattern in {pg[1]['wins']} of {R.SEEDS} grouped seeds (one hidden sensor)"], 8.0, 1.8, 5.0, 5.2, size=16, name="b7 bullets")
notes(s, "The grouped error is larger in only some seeds for some methods, because the cohorts differ. The mean order of the methods is preserved.")

# ---- B8
s = slide("B8  Nine real cycles instead of nine centroids", "Only the stored keys change")
picture(s, "fig17_key_choice.png", 0.4, 1.65, 12.5, 3.7)
text(s, [f"Real-cycle keys are independent (condition number {min(f['cond_A'] for f in FR):.0f} to {max(f['cond_A'] for f in FR):.0f})", f"Pseudo-inverse error {f3(KD[('random', 'pseudo_inverse')][1])} vs {f3(KD[('random', 'pseudo_inverse')][0])}: no improvement; the ridge is worse in every ordinary seed",
         "The gate behaves the same way; PS4 is flagged with both key sets"], 0.6, 5.45, 12.2, 1.9, size=15, name="b8 bullets")
notes(s, "Exploratory: run on test cohorts that earlier experiments already used.")

# ---- B9
s = slide("B9  What this does not show")
text(s, ["Outages are simulated on clean measured cycles of one rig; real failures (drift, stuck values) may differ. The failed sensor is an input: we do not detect it",
         "No plant model, no actuator, no closed loop, no real-time test: the supervisory system is a proposal and an ACCEPT stays a proposal",
         "60 s means and standard deviations, not waveforms",
         "Five seeds share test cycles; the sweeps and the chosen example are descriptive; only λ and the threshold were tuned on validation data",
         f"The gate passes {pct(1 - LG['random']['share'])} of large errors, is not calibrated for noise, and says little for PS4; it measures familiarity, not accuracy",
         f"Negative std in {pct(aud.loc['random', 'negative_std_rate'], 1)} / {pct(aud.loc['grouped', 'negative_std_rate'], 1)} of cases (non-finite 0%): flagged. Pressure means below an assumed {MINUS(FLOOR)} bar floor are flagged (post hoc, not a guaranteed limit); other means are not range-checked, and PS4's valid range is not established",
         "The mask-aware ridge and the gate are our additions, shown on one rig"], 0.6, 1.5, 12.2, 5.8, size=19, name="b9 bullets")
notes(s, "Say these plainly; they are the strengths of the report, not weaknesses to hide. What would make this a real supervisory function: real failures, a way to detect which sensor failed, valid sensor ranges, a plant model, a closed-loop test and a gate calibrated for noise.")

# ---- B10
s = slide("B10  Reproducibility and sources")
text(s, ["python run_all.py regenerates every number and figure (single thread); requirements-tested.txt pins the environment; the tests cover the mathematics, leakage, observed-value copy-through, the hidden-truth rule and the raw-file rule",
         "python src/recovery_audit.py runs the real recovery function over every test case under both decision policies; python src/gate_calibration.py records the threshold calibration; python src/negative_mean_check.py records the post-hoc pressure-floor diagnostic; python demo/live_demo.py is the live demo",
         "Data: UCI dataset 447 (Helwig, Pignanelli, Schütze; CC BY 4.0), archive SHA-256 24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2",
         "H. Y. Kanaan, Neural Networks, Chapter 2 (course slides, 2021-2022). N. Helwig et al., I2MTC 2015, doi 10.1109/I2MTC.2015.7151267",
         "Use of AI assistance: see the declaration in the report (to be completed by the authors)"], 0.6, 1.5, 12.2, 5.6, size=17, name="b10 bullets")
notes(s, "Use if asked about reproducibility, leakage, sources or the AI-assistance statement.")

# ---- B11
s = slide("B11  Data overview (descriptive only)")
picture(s, "fig3_data_overview.png", 0.4, 1.6, 12.5, 4.6)
text(s, "Uses all 2,205 cycles for descriptive correlations and PCA. It is not part of any train/validation/test step and no setting was chosen from it.", 0.6, 6.3, 12.2, 0.9, size=15, bullet=False, name="b11 text")
notes(s, "Correlations between the 28 features and the structure by pump state.")

if K_.problems:
    print("LAYOUT PROBLEMS:")
    for p_ in K_.problems:
        print("  -", p_)
    sys.exit(1)
out = HERE / "presentation_backup.pptx"
prs.save(out)
print("wrote", out, "|", len(prs.slides), "slides")
