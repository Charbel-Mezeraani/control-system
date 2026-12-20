"""Builds slides/presentation_extended.pptx (the 25-slide deck with every sweep) from the results files. Run: python -I slides/build_slides_extended.py

The timed submission talk is slides/build_slides.py (12 main slides plus a short backup); this extended deck keeps the detail that does not fit in 15 minutes.

Numbers come from results/ (see report/resultdata.py). The builder checks that no text box is estimated to overflow and that every picture stays inside the slide.
Names, date and the AI statement come from project_meta.json and are never invented."""
import datetime as dt
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

import resultdata as R  # noqa: E402
from resultdata import NAME, cell, check, f3, paired  # noqa: E402

FIG = R.ROOT / "results" / "figures"
NAVY, GREY, ORANGE, BLUE = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x55, 0x55), RGBColor(0xD5, 0x5E, 0x00), RGBColor(0x00, 0x72, 0xB2)
W, H = 13.333, 7.5
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
problems = []
cp = prs.core_properties                                   # no library defaults, no 2013 dates
cp.title = "Associative Memory for Recovering Missing Hydraulic Sensor Readings, and Flagging Cues It Does Not Recognise"
cp.author = R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else ""
cp.last_modified_by, cp.subject, cp.keywords = "", "Memory neural networks, AI Based Control Systems", "associative memory, pseudo-inverse, sensor recovery"
cp.created = cp.modified = dt.datetime.now()
cp.comments = "Built by slides/build_slides.py from results/"


def est_height(paras, width_in, size):
    cpl = max(1, (width_in * 72 - 14.4) / (0.5 * size))
    lines = sum(max(1, math.ceil(len(p) / cpl)) for p in paras)
    return (lines * size * 1.22 + len(paras) * 6) / 72 + 0.15


def text(slide, items, left, top, width, height, size=18, color=GREY, bold=False, bullet=True, align=None, name="box"):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    paras = [items] if isinstance(items, str) else list(items)
    shown = [("• " + p if bullet and len(paras) > 1 else p) for p in paras]
    for i, p in enumerate(shown):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = para.add_run()
        r.text = p
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, "Calibri"
        r.font.color.rgb = color
        para.space_after = Pt(6)
        if align:
            para.alignment = align
    need = est_height(shown, width, size)
    if need > height + 0.05:
        problems.append(f"{name}: needs about {need:.2f} in but the box is {height:.2f} in")
    return tb


def title(slide, t, sub=None):
    text(slide, t, 0.55, 0.3, 12.2, 0.8, size=30, color=NAVY, bold=True, bullet=False, name="title: " + t[:30])
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.08), Inches(1.4), Inches(0.06))
    bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background()
    if sub:
        text(slide, sub, 0.55, 1.18, 12.2, 0.45, size=14, color=GREY, bullet=False, name="sub")


def picture(slide, name, left, top, max_w, max_h):
    w, h = Image.open(FIG / name).size
    s = min(max_w / w, max_h / h)
    pw, ph = w * s, h * s
    x, y = left + (max_w - pw) / 2, top + (max_h - ph) / 2
    if x < 0 or y < 0 or x + pw > W + 1e-6 or y + ph > H + 1e-6:
        problems.append(f"picture {name} leaves the slide")
    slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), Inches(pw), Inches(ph))


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def slide(t, sub=None):
    s = prs.slides.add_slide(BLANK)
    title(s, t, sub)
    return s


def callout(s, t, left, top, width, height, size=16, fill=RGBColor(0xFD, 0xF1, 0xE6), color=ORANGE):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.color.rgb = color
    tf = b.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = t; r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, "Calibri"
    p.alignment = PP_ALIGN.CENTER
    if est_height([t], width, size) > height + 0.05:
        problems.append(f"callout '{t[:25]}' overflows")


def pct(x, d=0):
    return f"{x:.{d}%}"


# ---------------------------------------------------------------------------------------------------------------- numbers
m1 = {m: cell("main", m, "masked_rmse", k=1) for m in R.METHODS}
f0 = {m: cell("main", m, "full_rmse", k=0) for m in R.METHODS}
f2 = {m: cell("main", m, "full_rmse", k=2) for m in R.METHODS}
p_pn1 = paired("main", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")
p_rn1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "nearest_prototype")
p_rp1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "pseudo_inverse")
p_ep1 = paired("main", 1, 0.0, "masked_rmse", "error_correction", "pseudo_inverse")
p_pn0 = paired("main", 0, 0.0, "full_rmse", "pseudo_inverse", "nearest_prototype")
check(p_pn1["wins"] == 0 and p_rn1["wins"] == R.SEEDS and p_rp1["wins"] == R.SEEDS and p_ep1["wins"] == R.SEEDS, "the paired claims on the slides")
check(m1["correlation"] > m1["zero_fill"], "the correlation memory is worse than zero fill")
check(f0["zero_fill"] == 0.0 and f2["error_correction"] < f2["zero_fill"] < f2["pseudo_inverse"] and f2["pseudo_inverse"] - f2["error_correction"] < 0.01, "whole-vector claims")
qs = sorted(set(R.S[R.S.experiment == "q_sweep"].q))
qp = {q: cell("q_sweep", "pseudo_inverse", "masked_rmse", k=1, q=q) for q in qs}
bq = min(qp, key=qp.get)
check(qp[max(qs)] > qp[bq] + 0.1 and max(qs) < R.F0["p"], "more stored patterns is not better; q stays below p")
blends = R.CFG["similarity_blend"]
sp = [cell("similarity", "pseudo_inverse", "masked_rmse", k=1, blend=b) for b in blends]
sn = [cell("similarity", "nearest_prototype", "masked_rmse", k=1, blend=b) for b in blends]
check(max(sp) - min(sp) < 0.05 and sn[-1] > sn[0] + 0.3, "key similarity claims")
smax = max(R.CFG["noise_levels"])
n_p = [cell("noise", "pseudo_inverse", "masked_rmse", k=1, sigma=s) for s in (0.0, smax)]
n_n = [cell("noise", "nearest_prototype", "masked_rmse", k=1, sigma=s) for s in (0.0, smax)]
n0 = {m: cell("noise", m, "full_rmse", k=0, sigma=smax) for m in R.METHODS}
check((n_p[1] - n_p[0]) > 2 * (n_n[1] - n_n[0]) and abs(n0["masked_ridge"] - n0["nearest_prototype"]) < 0.005 and n0["masked_ridge"] < n0["pseudo_inverse"], "noise claims")
ps = R.S[R.S.experiment == "per_sensor"]
pin = ps[ps.method == "pseudo_inverse"].set_index("sensor").masked_rmse_mean.sort_values()
easy, hard = list(pin.index[:3]), list(pin.index[-3:])
GM = ("zero_fill", "nearest_prototype", "pseudo_inverse", "masked_ridge")
gr = {m: (cell("main", m, "masked_rmse", k=1), cell("grouped", m, "masked_rmse", k=1)) for m in GM}
check(all(g > r for r, g in gr.values()), "on average every method is worse on the grouped holdout")
pg1, pg2 = paired("grouped", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype"), paired("grouped", 2, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")
check(pg1["wins"] == 1 and pg2["wins"] == 0, "grouped: plain pseudo-inverse beats nearest in 1 of 5 (one hidden) and 0 of 5 (two hidden) seeds")
GSIZES = [f["counts"]["test"] for f in sorted((f for f in R.FACTS_ALL if f["split"] == "grouped"), key=lambda f: f["seed"])]
ver = R.VER
ec = R.RES["curves"]
etas = list(ec.keys())
q0 = R.F0["q"]
MAXE, TOL = R.CFG["max_epochs"], R.CFG["tol"]
ALL, FAIL = R.FACTS_ALL, R.FAIL
check(all(f["rank_A"] == f["q"] and f["numerical_rank"] == f["q"] - 1 and f["dependence_residual"] < 1e-8 and f["pinv_keeps"] == f["q"] for f in ALL), "the stored keys are dependent by construction (numerical rank q - 1) in every run")
check(R.F0["ec_epochs"] == MAXE and R.F0["ec_final_training_error"] > TOL and ec["1.0"][-1][0] < MAXE, "eta = 0.5 stops at the epoch limit, eta = 1 converges before it")
chap_ps = R.CUT[R.CUT.variant == "chapter_pinv"].set_index("seed").test_k1
r8_ps = R.CUT[R.CUT.variant == "rank_8"].set_index("seed").test_k1
sel_ps, sel_ranks = R.cut_selected(), [int(x) for x in R.cut_selected("rank_kept")]
near_ps, ridge_ps = R.main_per_seed("nearest_prototype"), R.main_per_seed("masked_ridge")
chap_k1, rank8_k1 = float(chap_ps.mean()), float(r8_ps.mean())
n_sel_chap, n_sel_near = int((sel_ps < chap_ps).sum()), int((sel_ps < near_ps).sum())
check(bool((r8_ps < chap_ps).all()) and n_sel_chap == R.SEEDS and sel_ps.mean() > m1["masked_ridge"] and abs(m1["error_correction"] - rank8_k1) < 0.01, "the truncation claims on the slides")
check(FAIL["norm_pinv_output"] < FAIL["norm_cue"] and FAIL["rmse_pinv_numerical_rank"] > 1.0 and FAIL["norm_cue"] > 2 * FAIL["median_norm_test_cycle"], "the PS4 failure claims on the slides")
e3 = ver["chapter2_exercise_3"]
check(all(e3["checks"].values()) and all(ver["chapter2_exercise_1"]["checks"].values()), "the Chapter 2 exercise checks")
G = lambda split, m, metric, k=1, sigma=0.0, keys="centroid", stat="mean": R.gate(split, keys, k, sigma, m, metric, stat)   # noqa: E731
GP = "pseudo_inverse"
for split in ("random", "grouped"):
    for k in (1, 2):
        for m in ("pseudo_inverse", "error_correction", "nearest_prototype", "masked_ridge"):
            for keys in (("centroid", "real_cycle") if k == 1 else ("centroid",)):
                d = R.gate_seeds(split, keys, k, 0.0, m)
                check(bool(((d.rmse_acc < d.rmse_flag) & (d.rmse_acc < d.rmse_random_acc)).all()), f"gate criterion {split} k={k} {m} {keys}")
check(G("random", GP, "auroc") < 0.65 and G("random", GP, "spearman") < 0.25 and G("random", GP, "bad_rate_acc") > 0.02, "the gate ranks individual cases weakly")
ps4g = R.RES["gate_ps4_case"]
check(not ps4g["centroid"]["accepted"] and not ps4g["real_cycle"]["accepted"] and ps4g["centroid"]["score_percentile_among_test_cases"] > 0.99, "the PS4 case is flagged with both key rules")
sens = R.GPS[(R.GPS["keys"] == "centroid") & (R.GPS.method == GP) & (R.GPS.split == "random")].groupby("sensor")[["accepted_frac", "rmse_acc", "rmse_flag"]].mean()
sens["gap"] = sens.rmse_flag - sens.rmse_acc
check(sens.gap.idxmin() == "PS4" and sens.rmse_acc.idxmax() == "PS4" and (sens.gap > 0).all(), "PS4 has the smallest gap and the largest accepted error")
check(G("random", GP, "accepted_frac", sigma=0.5) < 0.2, "the gate flags most noisy cues")
FC = [f for sp_ in ("random", "grouped") for f in R.sel_facts(sp_, "centroid")]
FR = [f for sp_ in ("random", "grouped") for f in R.sel_facts(sp_, "real_cycle")]
check(all(f["numerical_rank"] == 8 for f in FC) and all(f["numerical_rank"] == 9 and f["sigma_rel"][-1] > 1e-2 and f["cond_A"] < 100 for f in FR), "key-choice structure")
KDm = {m: (float(R.key_seeds("random", "centroid", 1, m).mean()), float(R.key_seeds("random", "real_cycle", 1, m).mean())) for m in R.METHODS}
check(abs(KDm["pseudo_inverse"][1] - KDm["pseudo_inverse"][0]) < 0.01 and KDm["masked_ridge"][1] > KDm["masked_ridge"][0] + 0.02, "key choice leaves the pseudo-inverse unchanged and slightly hurts the ridge")
DM = R.DEMO["cases"]
ck, rk, tk = DM["ps4_failure"]["keys"]["centroid"], DM["ps4_failure"]["keys"]["real_cycle"], DM["typical_accepted"]["keys"]["centroid"]
check(not ck["accepted"] and not rk["accepted"] and tk["accepted"], "demo decisions")

# ---------------------------------------------------------------------------------------------------------------- slides
s = prs.slides.add_slide(BLANK)
text(s, "Associative Memory for Recovering Missing Hydraulic Sensor Readings, and Flagging Cues It Does Not Recognise", 0.9, 1.4, 11.5, 2.3, size=36, color=NAVY, bold=True, bullet=False, name="cover title")
text(s, "Linear associative memories (Neural Networks, Chapter 2) on a measured hydraulic test rig, as a module for a proposed supervisory system", 0.9, 3.8, 11.5, 1.0, size=20, bullet=False, name="cover sub")
text(s, [R.AUTHORS, f"{R.COURSE}", R.DATE], 0.9, 5.2, 11.5, 1.5, size=16, bullet=False, name="cover names")
notes(s, "Say the question in one sentence: can stored hydraulic sensor patterns recover a known missing sensor, and can the same memory flag a cue it does not recognise before offering its estimate to a proposed supervisory system? Then say: the sensor outages are simulated, the cycles are measured, and this is an offline module, not a controller.")

s = slide("The question", "Sensor validation on a hydraulic test rig")
text(s, ["Can stored hydraulic sensor patterns recover a known missing sensor on held-out measured cycles?",
         "And can the same memory flag an unfamiliar cue before it offers its estimate to a proposed supervisory system?",
         "Chapter 2 gives linear associative memories: a stored pattern is recalled by one matrix product, b = M a."], 0.6, 1.8, 7.4, 4.6, size=20, name="s2 bullets")
text(s, ["Data: UCI hydraulic systems, 2,205 measured 60-second cycles, 14 physical sensors.", f"Method: store {q0} signatures, hide one or two sensors in held-out cycles, reconstruct them.", f"Repeated over {R.SEEDS} random splits and {R.SEEDS} splits that hold out whole operating conditions."],
     8.4, 1.8, 4.4, 3.2, size=16, name="s2 right")
callout(s, "The sensor outages are SIMULATED on clean, measured cycles. An offline module, not a tested controller.", 8.4, 5.2, 4.4, 1.5, size=16)
notes(s, "Be explicit that the data are measured but the missing and noisy sensors are simulated by us. The dataset has no missing values and no controller commands. This is sensor-validation research on one laboratory rig.")

s = slide("System boundary", "What is evaluated here, and what is only a proposal")
picture(s, "fig14_architecture.png", 0.45, 1.7, 12.4, 3.9)
text(s, ["Evaluated: measured cycles -> 28 features -> a known missing-sensor mask (simulated) -> associative memory estimate -> accept/flag gate. Offline, five seeds.",
         "Not evaluated: the supervisory system, any actuator command, plant model or real-time loop. The last arrow is an interface proposal; an accepted estimate is not certified control feedback."], 0.6, 5.7, 12.2, 1.6, size=16, name="s3 bullets")
notes(s, "Draw the boundary clearly. The memory and the gate are what we built and measured. The supervisor is grey and dashed on purpose: the UCI data contain measured cycles and condition labels but no controller commands, so nothing about closed-loop behaviour can be claimed.")

s = slide("Course theory: from a key to a response", "Auto-association: store signatures a, set b = a, repair a damaged cue")
text(s, ["Stored pairs: A (p x q) keys, B (m x q) responses, memory M (m x p); recall b = M a. Here p = m = 28, q = 9.",
         "Correlation memory M = B Aᵀ: for unit keys M a_j = b_j + v_j, cross-talk v_j = sum over k != j of b_k (a_kᵀ a_j). Orthogonal keys make it exact (sufficient, not necessary in general).",
         "Pseudo-inverse memory M = B A⁺: exact for independent keys; more generally whenever B kills the null space of A. For B = A, M = A A⁺ is the orthogonal projector at any rank.",
         f"Hand example: a1 = (1,0,0), a2 = (0.6,0.8,0). Correlation recalls a1 as ({ver['hand_example']['corr_recall_a1'][0]:.1f}, {ver['hand_example']['corr_recall_a1'][1]:.1f}): the extra 0.6 is cross-talk. Pseudo-inverse: (1, 0)."],
     0.6, 1.75, 6.3, 5.4, size=16, name="s4 bullets")
picture(s, "fig1_theory_example.png", 7.1, 2.0, 5.9, 3.6)
notes(s, "Walk through the 2 by 2 example: both keys have length one, the dot product is 0.6, so the correlation memory adds 0.6 times b2 to the recall of a1. The pseudo-inverse removes it because the keys are independent. Qualify: orthogonality is sufficient for exact correlation recall; in general hetero-association the responses could cancel the cross-talk.")

rb = e3["response_to_noisy_a3"]
s = slide("Chapter 2, Exercise 3: what the two printed norms measure", "Slides 17-18: correlation memory on three unit keys, applied to the noisy key a3'")
text(s, [f"Our code reproduces the matrix printed on slide 18 and the response ({rb[0]:.4f}, {rb[1]:.4f}, {rb[2]:.4f}); the slide's 0.8945 comes from its rounded matrix.",
         f"The slide's {e3['output_error']:.3f} against {e3['input_error']:.3f} ({e3['total_to_input_ratio']:.1f} times) is the TOTAL recall error over the input perturbation. The error vector is the sum of a cross-talk vector that exists even without noise (norm {e3['clean_recall_error']:.3f}) and a vector caused by the noise (norm {e3['perturbation_only_output']:.3f}); norms of vectors do not add (the two norms, {e3['clean_recall_error']:.4f} and {e3['perturbation_only_output']:.4f}, sum to {e3['clean_recall_error'] + e3['perturbation_only_output']:.4f}; the total norm is {e3['output_error']:.4f}).",
         f"The noise itself is enlarged only {e3['perturbation_gain']:.2f} times (at most {e3['max_gain_of_M']:.2f} for this M). So: not 'noise amplified tenfold', but 'a noisy key is recalled with a total error {e3['total_to_input_ratio']:.0f} times the perturbation, mostly cross-talk'."],
     0.6, 1.65, 12.2, 2.05, size=13, name="s5 bullets")
picture(s, "fig2_chapter2_exercise3.png", 0.5, 3.7, 12.3, 3.2)
if not R.PDF_CHECKED:
    text(s, "[Exercise values: to be completed. Our transcription of slides 17-18; compare with the original course PDF.]", 0.6, 7.0, 12.2, 0.4, size=11, color=ORANGE, bullet=False, name="s5 pdf note")
notes(s, "Chapter 2 is the professor's course PDF. This is Exercise 3 with the solution printed on slide 18. Our inputs are transcribed by us and still have to be compared with the original PDF. If asked about amplification: the printed ratio compares total recall error with the input perturbation; the clean key already has error 0.258 because the keys are not orthogonal; the noise alone is enlarged 1.27 times. Exercise 1 on slide 15 has no printed solution, so our values for it are our own computation; the exam exercise from autumn 2021 is a supplement.")

s = slide("Error correction and Gram-Schmidt", "The chapter's iterative rule, and why orthogonalizing is not a new model")
text(s, ["Error correction: M <- M + eta (b_k - M a_k) a_kᵀ, applied pair by pair, starting from M = 0. One update multiplies that pair's residual by 1 - eta |a_k|², so unit keys need 0 < eta < 2 (the code refuses larger rates).",
         f"Checked on one stored pair: with a unit key and eta = 1 the pair becomes exact in one step ({ver['update_rule']['eta_1.0']['error_after']:.0e} error afterwards); with eta = 0.5 the error halves.",
         f"On a well-conditioned example it converges to the pseudo-inverse projector A A⁺ (distance {ver['convergence']['distance_to_pinv']:.0e}).",
         f"Gram-Schmidt (slide 10): for independent keys Q Qᵀ equals A A⁺ (largest difference {ver['gram_schmidt']['max_difference']:.0e}). It needs a basis of the actual span, so an unpivoted QR is not valid for dependent keys."],
     0.6, 1.75, 12.0, 4.2, size=18, name="s6 bullets")
callout(s, f"{ver['n_checks']} numerical checks of the course mathematics, all passing.", 0.6, 6.1, 8.0, 0.8, size=16, fill=RGBColor(0xE8, 0xF1, 0xFA), color=BLUE)
notes(s, "Stress that these are verifications of the chapter's formulas, not empirical results. The convergence claim is for independent, well-conditioned keys; our rig keys turn out to be dependent by construction, which matters on the numerical-check slide.")

s = slide("Data and stored signatures", "UCI Condition monitoring of hydraulic systems, dataset 447")
text(s, ["Each cycle becomes 28 features: mean and standard deviation of 14 physical sensors (virtual CE, CP, SE excluded).",
         f"Pump states: {R.RES['dataset']['pump_counts']['0']}, {R.RES['dataset']['pump_counts']['1']} and {R.RES['dataset']['pump_counts']['2']} cycles; all three occur in train, validation and test.",
         f"Stored signatures: k-means centroids of the training cycles, {R.CFG['k_per_state']} per pump state, q = {q0}; unit-length columns of A, B = A.",
         f"Similar keys (mean cosine {R.F0['mean_abs_similarity']:.2f}, largest {R.F0['max_abs_similarity']:.2f}) and dependent by construction: weights n_j |P_j| give a zero sum. Numerical rank {R.F0['numerical_rank']}, numpy reports {R.F0['rank_A']}."],
     0.6, 1.75, 6.0, 5.4, size=17, name="s7 bullets")
picture(s, "fig4_gram_matrix.png", 6.9, 1.8, 6.0, 5.4)
notes(s, "The matrix is A transpose A on a signed scale: large positive off-diagonal entries are the cross-talk the theory warns about, and some cosines are negative (down to about -0.78). The descriptive data overview (all 2,205 cycles, not used to choose any setting) is on a backup slide.")

s = slide("Experiment design: no leakage, same cues for every method")
steps = ["Split cycles\n(train / val / test)", "Scale and store\n(training only)", "Simulate faults\n(test cycles)", "Recall and gate\n(6 methods)", "Score\n(standardized units)"]
for i, t_ in enumerate(steps):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6 + i * 2.5), Inches(1.7), Inches(2.2), Inches(1.15))
    b.fill.solid(); b.fill.fore_color.rgb = RGBColor(0xE8, 0xF1, 0xFA); b.line.color.rgb = BLUE
    tf = b.text_frame; tf.word_wrap = True
    for j, line in enumerate(t_.split("\n")):
        p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = line; r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(15 if j == 0 else 12), j == 0, NAVY, "Calibri"
        p.alignment = PP_ALIGN.CENTER
    if i < 4:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(2.82 + i * 2.5), Inches(2.1), Inches(0.28), Inches(0.35)); a.fill.solid(); a.fill.fore_color.rgb = ORANGE; a.line.fill.background()
text(s, ["A hidden sensor hides both its mean and its standard deviation; the fixed-matrix methods get 0 (the training mean) there. Noisy cues add Gaussian noise to the observed features.",
         "Six methods on identical cues: zero fill, nearest stored signature, correlation, pseudo-inverse, error correction, and our mask-aware ridge extension. Lambda, the truncation rank and the gate threshold are chosen on validation cycles only.",
         f"Errors in standardized units on the hidden features and on the whole vector; {R.SEEDS} seeds; a fixed, documented configuration (hash {R.RES['config_hash']}), not a pre-registration.",
         "Stress test: a grouped split that holds out whole operating conditions."], 0.6, 3.2, 12.2, 3.9, size=17, name="s8 bullets")
notes(s, "Emphasise: split first, scaler and stored signatures from training cycles only, validation used only to tune lambda, the truncation rank and the gate threshold. Be honest that the configuration is a fixed, documented protocol, not a pre-registration. Within one seed and split type every sweep reuses the same test cohort, and the failure case is picked from test outcomes, so those sweeps are descriptive; cohorts differ between seeds. A unit test alters the test cycles and checks that the stored memory and the gate threshold do not change.")

s = slide("Main result", "Cross-talk sinks the correlation memory; a simple baseline is better than the pseudo-inverse")
picture(s, "fig5_main_results.png", 0.4, 1.8, 8.6, 5.2)
text(s, [f"Correlation memory: {f3(m1['correlation'])} on the hidden sensor, worse than zero fill ({f3(m1['zero_fill'])}): cross-talk.",
         f"Pseudo-inverse {f3(m1['pseudo_inverse'])}, error correction {f3(m1['error_correction'])}; copying the nearest stored signature gives {f3(m1['nearest_prototype'])}.",
         f"Whole vector: nothing hidden and no noise, copying the cue scores 0; with two hidden the memories ({f3(f2['error_correction'])} to {f3(f2['pseudo_inverse'])}) match zero fill ({f3(f2['zero_fill'])}).",
         f"Our mask-aware ridge is lowest on the hidden sensor: {f3(m1['masked_ridge'])}."], 9.2, 1.85, 3.8, 5.3, size=14, name="s9 bullets")
notes(s, "Hidden-sensor error: 0.976 is what the training mean achieves on these test cycles. The correlation memory is worse than that. Both course memories that handle similarity cut the error by more than 40 percent but do not beat copying the nearest stored signature. Careful with the right panel: with nothing hidden and no noise the best method is to do nothing (error 0); the memories score about 0.29 because they project the clean cue. With two hidden sensors the whole-vector errors of the memories are about equal to zero fill.")

s = slide("How consistent is that? Paired comparison over 5 seeds")
rows = [("Pseudo-inverse vs nearest signature (hidden features)", paired("main", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")),
        ("Error correction vs pseudo-inverse (hidden features)", paired("main", 1, 0.0, "masked_rmse", "error_correction", "pseudo_inverse")),
        ("Mask-aware ridge vs nearest signature (hidden features)", paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "nearest_prototype")),
        ("Mask-aware ridge vs pseudo-inverse (hidden features)", paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "pseudo_inverse"))]
tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.7), Inches(1.7), Inches(11.9), Inches(3.0)).table
for j, (h_, w_) in enumerate([("Comparison (A vs B, one sensor hidden)", 7.4), ("A minus B (negative: A is better)", 2.6), ("Seeds where A is better", 1.9)]):
    tbl.columns[j].width = Inches(w_)
    c_ = tbl.cell(0, j); c_.text = h_
    c_.text_frame.paragraphs[0].runs[0].font.size = Pt(14); c_.text_frame.paragraphs[0].runs[0].font.bold = True
for i, (lab, d) in enumerate(rows, 1):
    for j, v in enumerate([lab, f"{d['diff']:+.3f}  (std {d['std']:.3f})", f"{d['wins']} of {d['n']}"]):
        c_ = tbl.cell(i, j); c_.text = v
        c_.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
text(s, ["The pseudo-inverse memory is worse than the nearest signature on the hidden sensor in every seed.",
         "5 seeds describe consistency of the sign; they are not a significance test, and the seeds share test cycles."], 0.7, 5.0, 11.9, 1.8, size=17, name="s10 bullets")
notes(s, "Every row has a consistent sign across the five seeds. Error correction is slightly better than the plain pseudo-inverse on hidden sensors; the numerical-check slide shows why: it never creates the rounding-level direction that the plain numerical pseudo-inverse contains. We report it as an observation. The whole-vector comparison is omitted on purpose: with nothing hidden, copying the clean cue scores zero.")

s = slide("Noisy readings")
picture(s, "fig6_noise.png", 0.4, 1.4, 8.4, 4.0)
text(s, [f"Noise on the observed features hurts the pseudo-inverse memory more: {f3(n_p[0])} to {f3(n_p[1])} at sigma = {smax:g}.",
         f"The nearest signature barely moves: {f3(n_n[0])} to {f3(n_n[1])}.",
         f"With nothing hidden the memories do remove part of the noise (right), but at sigma = {smax:g} the mask-aware ridge ({f3(n0['masked_ridge'])}) and the nearest signature ({f3(n0['nearest_prototype'])}) leave the least; the pseudo-inverse leaves {f3(n0['pseudo_inverse'])}."], 9.0, 1.5, 4.0, 5.4, size=14, name="s11 bullets")
notes(s, "Noise is added to standardized features, not to raw samples. The right panel shows the error left after recall when nothing is hidden. The axes include the correlation memory.")

s = slide("More patterns is not better", "The ideal pseudo-inverse depends on the span of the keys only")
picture(s, "fig7_capacity.png", 0.3, 1.8, 6.5, 3.1)
picture(s, "fig8_similarity.png", 6.9, 1.8, 6.1, 3.1)
text(s, [f"Pseudo-inverse error is lowest near q = {bq} ({f3(qp[bq])}) and rises to {f3(qp[max(qs)])} at q = {max(qs)}. A A⁺ is the identity only if rank(A) = p = 28; our q stays below that, but the projector keeps more of the zero-filled hidden coordinates as the span grows.",
         f"Controlled similarity: the ideal projector is the same, and the computed errors stay close ({f3(min(sp))} to {f3(max(sp))}); the nearest signature worsens from {f3(sn[0])} to {f3(sn[-1])}; the correlation memory stays bad."], 0.6, 5.0, 12.2, 2.3, size=15, name="s12 bullets")
notes(s, "This is the Gram-Schmidt point in numbers: orthogonalizing or whitening the keys does not change B A-plus in exact arithmetic. The computed values vary slightly because of the rounding-level direction. Cross-talk is a property of the correlation memory's dependence on key correlations.")

s = slide("The error-correction rule at work")
picture(s, "fig9_learning_curve.png", 0.4, 1.4, 12.4, 3.9)
text(s, [f"Stop: error below {TOL:g} or {MAXE} epochs. eta = {etas[1]} (used in all tables) hits the limit: training error {ec[etas[1]][-1][1]:.1e}, not zero. Only eta = {etas[2]} converges (epoch {ec[etas[2]][-1][0]:g}).",
         f"Distance to the computed B A⁺ stays near {ec[etas[1]][-1][2]:.2f}: not slow convergence, but one extra rounding-level direction (norm {R.F0['pinv_spurious_direction_norm']:.2f}) in the computed pseudo-inverse.",
         f"Distance to the rank-{R.F0['numerical_rank']} projector: {ec[etas[1]][-1][3]:.1e} at eta = {etas[1]}, {ec[etas[2]][-1][3]:.0e} at eta = {etas[2]}."], 0.6, 5.4, 12.2, 1.9, size=14, name="s13 bullets")
notes(s, f"We state eta, the update order (cyclic), the start (M = 0) and the stopping rule. With eta = 0.5 the memory used in the tables is an unfinished iterate. The distance of about 1 to the computed pseudo-inverse is explained by the extra rounding-level direction, not by the {R.F0['cond_A']:.0e} condition number, which is itself set by rounding. Against the pseudo-inverse of the genuine rank 8 the distance is small and shrinking.")

s = slide("Which sensors? And a failure")
picture(s, "fig10_per_sensor.png", 0.3, 1.4, 8.0, 3.3)
picture(s, "fig12_failure_case.png", 8.5, 1.4, 4.5, 3.3)
text(s, [f"Easiest sensors: {', '.join(easy)}; hardest: {', '.join(hard)}. Hypothesis, untested: sensors that mainly reflect the pump state are the ones a stored signature can supply.",
         f"Worst case (right), PS4, seed 0: the pseudo-inverse returns {FAIL['pseudo_inverse'][1]:.1f} for a value whose truth is {FAIL['clean'][1]:.1f} (error {FAIL['rmse_pinv']:.2f}; zero fill {FAIL['rmse_zero_fill']:.2f}; nearest signature {FAIL['rmse_nearest']:.2f}).",
         f"Not norm amplification: M = A A⁺ is an orthogonal projector, ||output|| <= ||cue|| ({FAIL['norm_pinv_output']:.1f} against {FAIL['norm_cue']:.1f}). Removing the rounding direction does not remove it (error {FAIL['rmse_pinv_numerical_rank']:.2f}). The cycle is atypical (norm {FAIL['norm_clean']:.1f}, median {FAIL['median_norm_test_cycle']:.1f}). Cause not isolated.",
         f"Seed 0 only: the nearest signature has the smaller error {FAIL['nearest_beats_pinv_share']:.0%} of the time over all single-sensor cases."], 0.6, 4.8, 12.2, 2.5, size=14, name="s14 bullets")
notes(s, "Be ready to explain the failure and to say what we do NOT know. A projector cannot enlarge the norm of the cue, so amplification is not the explanation; removing the rounding direction does not remove the failure; the cycle is far from typical. A projection can still put a hidden coordinate farther from the truth than zero fill did. We report the observation, not a cause. The 61 percent figure is for seed 0 only. This case reappears on the gate slides: it is flagged.")

s = slide("A numerical check: the keys are dependent", "Three different cutoffs, and a small experiment of ours: keep fewer singular values")
picture(s, "fig13_svd_cutoff.png", 0.3, 1.75, 8.3, 3.3)
text(s, [f"Scaler fitted on training and centroids are cluster means, so sum_j n_j |P_j| A_j = 0 (residual {R.F0['dependence_residual']:.0e}). Numerical rank {R.F0['numerical_rank']}.",
         f"sigma_min = {R.F0['sigma_rel'][-1]:.1e}: {R.F0['sigma_min_over_pinv_rcond']:.0f}x above plain pinv's 1e-15 and {R.F0['sigma_min_over_matrix_rank_rtol']:.1f}x above matrix_rank's 6.2e-15, so both keep it (rank {R.F0['rank_A']}); our 1e-10 tolerance drops it.",
         f"Removing that direction: {f3(chap_k1)} -> {f3(rank8_k1)} (better in all {R.SEEDS} seeds). Rank chosen on validation: {f3(float(sel_ps.mean()))}; not as good as mask-aware ridge ({f3(m1['masked_ridge'])}).",
         f"Error correction ({f3(m1['error_correction'])}) is almost the rank-{R.F0['numerical_rank']} pseudo-inverse ({f3(rank8_k1)})."], 8.7, 1.75, 4.4, 5.4, size=13, name="s15 right")
text(s, ["Plain numpy B A⁺ stays the chapter baseline everywhere. Truncation is our numerical variation, a diagnostic of numerical rank, not a Chapter 2 formula.",
         "Limits: five seeds, one rig, simulated faults; large spread across seeds."], 0.6, 5.3, 8.0, 1.9, size=14, name="s15 left")
notes(s, "This slide answers: is the keys' independence assumption true for us? No: by construction the weighted sum of the centroids is zero (weights n_j times the norm of P_j for the unit keys; k-means stops at a tolerance so the residual is about 2e-14, not exactly 0). Three cutoffs, all relative to the largest singular value: plain pinv 1e-15, matrix_rank max(p,q) eps = 6.2e-15, ours 1e-10. The rounding-level value 2e-14 is above the first two and below the third. The mask-aware ridge is still best.")

s = slide("Stress test: hold out whole operating conditions")
picture(s, "fig11_grouped_split.png", 0.4, 1.5, 7.4, 4.0)
text(s, [f"On average harder for every method (pseudo-inverse {f3(gr['pseudo_inverse'][0])} to {f3(gr['pseudo_inverse'][1])}, nearest {f3(gr['nearest_prototype'][0])} to {f3(gr['nearest_prototype'][1])}); but cohorts differ ({', '.join(str(x) for x in GSIZES)} test cycles against 442) and in seed 1 every method is easier.",
         f"The plain pseudo-inverse beats the nearest signature in {pg1['wins']} of 5 seeds (one hidden) and {pg2['wins']} of 5 (two hidden); mean gap {pg1['diff']:+.3f}, std {pg1['std']:.3f}.",
         "An observed comparison on one rig: it does not show transfer to other conditions or machines."], 8.1, 1.6, 4.9, 5.3, size=15, name="s16 bullets")
notes(s, "Entire conditions (cooler, valve, pump, accumulator) are held out; every pump state still occurs in training and test. The comparison is of means over different cohorts, not paired by cycle. Do not say 'never easier' or 'the random-split results are not an artifact'.")

s = slide("Our extension: use the mask", "Labelled as ours, not a formula from Chapter 2")
text(s, ["A fixed matrix M treats a hidden coordinate as the value 0, which is wrong information.",
         "With the observed rows A_o of A and the observed part x_o of the cue: c = (A_oᵀ A_o + lambda I)⁻¹ A_oᵀ x_o, reconstruction A c; lambda chosen on validation cycles only.",
         f"Result: lowest hidden-sensor error ({f3(m1['masked_ridge'])}), lower than the nearest signature by {f3(-p_rn1['diff'])} and than the pseudo-inverse by {f3(-p_rp1['diff'])}, in all {R.SEEDS} seeds; for this mask and this metric.",
         "It answers a weakness we observed (zero fill), and both of us can derive it: it is a ridge regression on the observed coordinates."], 0.6, 1.8, 12.0, 4.8, size=20, name="s17 bullets")
notes(s, "Say clearly that it is our extension and why it helps: it ignores the hidden coordinates instead of reading them as zeros.")

s = slide("A gate: flag cues unlike any stored pattern", "Our addition: distance of the observed cue to its nearest stored pattern; threshold from validation cycles")
picture(s, "fig15_gate.png", 0.45, 1.7, 12.4, 3.6)
text(s, [f"One hidden sensor, ordinary split: {pct(G('random', GP, 'accepted_frac'))} accepted. Pseudo-inverse error {f3(G('random', GP, 'rmse_acc'))} accepted, {f3(G('random', GP, 'rmse_flag'))} flagged, {f3(G('random', GP, 'rmse_all'))} for all, {f3(G('random', GP, 'rmse_random_acc'))} for a random subset, {f3(G('random', GP, 'rmse_oracle_acc'))} for an oracle.",
         f"Pre-stated criterion met: accepted error below flagged and random in every seed, both splits, one and two hidden sensors, four estimators. Grouped split: {f3(G('grouped', GP, 'rmse_acc'))} accepted against {f3(G('grouped', GP, 'rmse_flag'))} flagged.",
         f"Modest: rank correlation of score and error {G('random', GP, 'spearman'):.2f}; {pct(G('random', GP, 'bad_rate_acc'), 1)} of accepted estimates still have error above 1; a flag does not repair an estimate."], 0.6, 5.4, 12.2, 1.9, size=13, name="s18 bullets")
notes(s, "Design written down before the scores existed (EXPERIMENT_PLAN.md): same nine centroids, same masks, same test cases. The score needs no hidden value. The threshold is the 80th percentile of the score over validation cycles with one hidden sensor and no noise; nothing is searched on test cycles. The cohorts were already used by earlier experiments, so this is exploratory. Say what the figure shows: risk-coverage curves (left, middle) and accepted against flagged error at the chosen threshold (right).")

s = slide("Where the gate fails: PS4, noise, individual cases")
picture(s, "fig16_gate_sensors.png", 0.45, 1.5, 12.4, 3.8)
text(s, [f"PS4: accepted error {f3(sens.loc['PS4', 'rmse_acc'])} against flagged {f3(sens.loc['PS4', 'rmse_flag'])}, the smallest gap of 14 sensors and the largest accepted error: almost no assurance. The single PS4 failure case is flagged (score {ps4g['centroid']['score']:.2f} against {ps4g['centroid']['threshold']:.2f}, above {pct(ps4g['centroid']['score_percentile_among_test_cases'], 1)} of cases).",
         f"Noisy cues (sigma 0.5, same threshold): only {pct(G('random', GP, 'accepted_frac', sigma=0.5), 1)} accepted. The score cannot tell noise from unfamiliarity; no noise-calibrated gate was built.",
         f"Individual cases: AUROC for error above 1 is {G('random', GP, 'auroc'):.2f} (pseudo-inverse) and {G('random', 'nearest_prototype', 'auroc'):.2f} (nearest signature). Accepted means 'less likely to be wrong', never certified."], 0.6, 5.4, 12.2, 1.9, size=13, name="s19 bullets")
notes(s, "This is the honest half of the gate result. For every sensor the flagged cases are worse than the accepted ones, but PS4 shows almost no separation. The dramatic PS4 failure is caught because the cue is far from every stored pattern, which is a different thing from PS4 errors being predictable in general. We did not recalibrate for noise.")

s = slide("Does the choice of stored keys matter?", "Nine real training cycles instead of nine centroids; everything else held fixed")
picture(s, "fig17_key_choice.png", 0.45, 1.7, 12.4, 3.6)
text(s, [f"Rank: real cycles remove the dependence: numerical rank 9 in all runs, sigma_9/sigma_1 {min(f['sigma_rel'][-1] for f in FR):.3f} to {max(f['sigma_rel'][-1] for f in FR):.3f}, condition number {min(f['cond_A'] for f in FR):.0f} to {max(f['cond_A'] for f in FR):.0f} (centroids: rank 8, about 5e13 set by rounding).",
         f"Cross-talk: keys somewhat less similar (mean cosine {np.mean([f['mean_abs_similarity'] for f in FR]):.2f} against {np.mean([f['mean_abs_similarity'] for f in FC]):.2f}), but the largest cosine stays about 0.99.",
         f"Recovery barely moves: pseudo-inverse {f3(KDm['pseudo_inverse'][1])} against {f3(KDm['pseudo_inverse'][0])}; mask-aware ridge worse ({f3(KDm['masked_ridge'][1])} against {f3(KDm['masked_ridge'][0])}). The gate behaves the same way: {f3(G('random', GP, 'rmse_acc', keys='real_cycle'))} accepted, {f3(G('random', GP, 'rmse_flag', keys='real_cycle'))} flagged; PS4 case flagged again."], 0.6, 5.4, 12.2, 1.9, size=13, name="s20 bullets")
notes(s, "Rule: for each centroid, in column order, the nearest unused real training cycle of the same pump state. Same splits, scalers, masks, cues, methods, eta and gate rule. Takeaway: key choice changes rank and conditioning a lot and recovery and the gate very little. Note that removing only the rounding direction from the centroid memory (0.536) beats the real-cycle pseudo-inverse (0.556). Exploratory: cohorts were reused.")

s = slide("One held-out case, from damaged cue to decision", f"Seed 0, test cycle {DM['ps4_failure']['cycle_in_test']}, sensor PS4 declared missing (the PS4 failure case)")
picture(s, "fig18_demo_ps4.png", 0.4, 1.6, 7.9, 5.6)
text(s, [f"Same cue through every method. Centroid keys: pseudo-inverse error {ck['rmse_hidden']['pseudo_inverse']:.2f}, ridge {ck['rmse_hidden']['masked_ridge']:.2f}, zero fill {ck['rmse_hidden']['zero_fill']:.2f}, nearest {ck['rmse_hidden']['nearest_prototype']:.2f}.",
         f"Gate: score {ck['score']:.2f} against threshold {ck['threshold']:.2f}: FLAGGED. Real-cycle keys (rank 9): {rk['score']:.2f} against {rk['threshold']:.2f}: flagged again; the memories fail the same way.",
         f"Contrast, typical accepted case (cycle {DM['typical_accepted']['cycle_in_test']}, {DM['typical_accepted']['sensor']}): score {tk['score']:.2f}, ACCEPTED, pseudo-inverse error {tk['rmse_hidden']['pseudo_inverse']:.2f}.",
         "Offline, no retraining: python -I demo/offline_demo.py"], 8.5, 1.7, 4.5, 5.5, size=14, name="s21 bullets")
notes(s, "Run python -I demo/offline_demo.py (or --case typical_accepted, or --keys centroid). It needs no data and no internet. If it fails, show the static figure and results/demo_transcript_ps4_failure.txt. Two illustrative cases, chosen to show the sequence, not evidence. The nearest stored real cycle happens to share the PS4 values here.")

s = slide("Conclusions and limits")
text(s, ["Theory confirmed in numbers: non-orthogonal keys make the correlation memory fail; the pseudo-inverse depends only on the span of the keys.",
         "Exact recall of stored keys is not good repair of a damaged cue: a one-line nearest-signature baseline is better on hidden sensors, and using the mask does better still.",
         f"The same stored patterns give a modest gate: accepted estimates are on average about {1 - G('random', GP, 'rmse_acc') / G('random', GP, 'rmse_random_acc'):.0%} more accurate than a random subset; it flags the PS4 failure, but ranks cases weakly and gives no assurance for PS4.",
         f"Checking the numerics mattered: our centroid keys are dependent by construction (numerical rank {R.F0['numerical_rank']}); real-cycle keys fix the rank but not the recovery.",
         "Limits: simulated faults on one rig; mean and std features; reused test cohorts (exploratory); 5 seeds; no controller, no deployment claim."], 0.6, 1.7, 12.2, 3.9, size=17, name="s22 bullets")
callout(s, "We report that the chapter's methods did not beat a simple baseline on the hidden sensors, instead of searching for a setting where they win.", 0.6, 5.8, 12.2, 1.1, size=17, fill=RGBColor(0xE8, 0xF1, 0xFA), color=BLUE)
notes(s, "Prepare answers: why are the stored keys unit length; what do q <= p and rank mean; when does B A-plus A = B hold; why does the pseudo-inverse recall stored keys exactly but not noisy cues; what is hidden, noisy and scored, and what changes when the model receives the mask; how is the gate threshold chosen and on which data; why can PS4 get worse even when the output norm falls; why does the nearest signature win.")

s = slide("Backup: reproducibility and sources")
V = R.RES["versions"]
text(s, [f"Regenerate everything: python -I run_all.py (single thread; same library versions give identical numbers), then python -I report/build_report.py and python -I slides/build_slides.py. Tests: {R.N_TESTS} defined (python -m pytest tests -q).",
         f"Configuration hash {R.RES['config_hash']}; Python {V['python']}, NumPy {V['numpy']}, scikit-learn {V['scikit-learn']}; requirements-tested.txt pins the environment.",
         "Data: UCI dataset 447, zip SHA-256 24128aad2ee4...bc69079af1f2; untrusted downloaded data kept apart from the code and read in isolated mode.",
         "Sources: H. Y. Kanaan, Neural Networks, Chapter 2 (course slides 2021-2022). Helwig, Pignanelli, Schutze, I2MTC 2015 (doi 10.1109/I2MTC.2015.7151267): the dataset's measurement paper. Helwig and Schutze, SENSOR 2015 D8.1 (doi 10.5162/sensor2015/D8.1): sensor-fault paper, context only, not comparable.",
         "Leakage tests: changing test or validation cycles leaves the stored memory, the gate threshold and the real-cycle keys unchanged."], 0.6, 1.7, 12.2, 5.5, size=16, name="s23 bullets")
notes(s, "Use this slide if asked about reproducibility, leakage or sources. The dataset documentation credits the three-author I2MTC paper for the measurements and lists the two-author SENSOR paper separately; the earlier report credit of three authors to the sensor-fault paper was wrong.")

s = slide("Backup: the data overview (descriptive only)")
picture(s, "fig3_data_overview.png", 0.4, 1.6, 12.5, 4.6)
text(s, "Uses all 2,205 cycles for descriptive correlations, scatter and PCA. It is not part of any train/validation/test step and no setting was chosen from it.", 0.6, 6.3, 12.2, 0.9, size=15, bullet=False, name="s24 text")
notes(s, "Correlations between the 28 features, the pump state shaping the signatures, and the variance explained by the first principal directions.")

s = slide("Backup: a typical accepted case", f"Seed 0, test cycle {DM['typical_accepted']['cycle_in_test']}, sensor {DM['typical_accepted']['sensor']} declared missing")
picture(s, "fig19_demo_typical.png", 0.4, 1.6, 8.2, 5.6)
text(s, [f"The accepted case whose pseudo-inverse error is closest to the accepted median.", f"Score {tk['score']:.2f} against threshold {tk['threshold']:.2f}: ACCEPTED.", f"Errors: pseudo-inverse {tk['rmse_hidden']['pseudo_inverse']:.2f}, ridge {tk['rmse_hidden']['masked_ridge']:.2f}, nearest {tk['rmse_hidden']['nearest_prototype']:.2f}, zero fill {tk['rmse_hidden']['zero_fill']:.2f}.",
         "Accepted means less likely to be wrong, not certified."], 8.9, 1.7, 4.1, 5.4, size=15, name="s25 bullets")
notes(s, "Contrast with the PS4 failure. One illustrative case, not evidence.")

_all_text = [r.text for sl in prs.slides for sh in sl.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs for r in p.runs]
_open = R.placeholders(_all_text)
if _open:
    print("NOT FINAL: unresolved placeholders for the authors to complete:")
    for _p in _open:
        print("  -", _p[:90].encode("ascii", "replace").decode())
if problems:
    print("LAYOUT PROBLEMS:")
    for p_ in problems:
        print("  -", p_)
    sys.exit(1)
out = HERE / "presentation_extended.pptx"
prs.save(out)
print("wrote", out, "|", len(prs.slides), "slides")
