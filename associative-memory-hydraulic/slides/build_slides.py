"""Builds slides/presentation.pptx from the results files. Run: python -I slides/build_slides.py

Numbers come from results/ (see report/resultdata.py). The builder checks that no text box is estimated to overflow and that every picture stays inside the slide."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))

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


# ---------------------------------------------------------------------------------------------------------------- numbers
m1 = {m: cell("main", m, "masked_rmse", k=1) for m in R.METHODS}
f0 = {m: cell("main", m, "full_rmse", k=0) for m in R.METHODS}
p_pn1 = paired("main", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")
p_rn1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "nearest_prototype")
p_rp1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "pseudo_inverse")
p_ep1 = paired("main", 1, 0.0, "masked_rmse", "error_correction", "pseudo_inverse")
p_pn0 = paired("main", 0, 0.0, "full_rmse", "pseudo_inverse", "nearest_prototype")
check(p_pn1["wins"] == 0 and p_rn1["wins"] == R.SEEDS and p_rp1["wins"] == R.SEEDS and p_ep1["wins"] == R.SEEDS and p_pn0["wins"] == R.SEEDS, "the paired claims on the slides")
check(m1["correlation"] > m1["zero_fill"], "the correlation memory is worse than zero fill")
qs = sorted(set(R.S[R.S.experiment == "q_sweep"].q))
qp = {q: cell("q_sweep", "pseudo_inverse", "masked_rmse", k=1, q=q) for q in qs}
bq = min(qp, key=qp.get)
check(qp[max(qs)] > qp[bq] + 0.1, "more stored patterns is not better")
blends = R.CFG["similarity_blend"]
sp = [cell("similarity", "pseudo_inverse", "masked_rmse", k=1, blend=b) for b in blends]
sn = [cell("similarity", "nearest_prototype", "masked_rmse", k=1, blend=b) for b in blends]
check(max(sp) - min(sp) < 0.05 and sn[-1] > sn[0] + 0.3, "key similarity claims")
smax = max(R.CFG["noise_levels"])
n_p = [cell("noise", "pseudo_inverse", "masked_rmse", k=1, sigma=s) for s in (0.0, smax)]
n_n = [cell("noise", "nearest_prototype", "masked_rmse", k=1, sigma=s) for s in (0.0, smax)]
check((n_p[1] - n_p[0]) > 2 * (n_n[1] - n_n[0]), "noise hurts the pseudo-inverse more")
ps = R.S[R.S.experiment == "per_sensor"]
pin = ps[ps.method == "pseudo_inverse"].set_index("sensor").masked_rmse_mean.sort_values()
easy, hard = list(pin.index[:3]), list(pin.index[-3:])
gr = {m: (cell("main", m, "masked_rmse", k=1), cell("grouped", m, "masked_rmse", k=1)) for m in ("zero_fill", "nearest_prototype", "pseudo_inverse", "masked_ridge")}
check(all(g >= r for r, g in gr.values()), "the grouped split is never easier")
ver = R.VER
ec = R.RES["curves"]
etas = list(ec.keys())
q0 = R.F0["q"]

# ---------------------------------------------------------------------------------------------------------------- slides
s = prs.slides.add_slide(BLANK)
text(s, "Associative Memory for Recovering Missing Hydraulic Sensor Readings", 0.9, 2.0, 11.5, 1.6, size=40, color=NAVY, bold=True, bullet=False, name="cover title")
text(s, "Linear associative memories (Neural Networks, Chapter 2) on a measured hydraulic test rig", 0.9, 3.8, 11.5, 1.0, size=20, bullet=False, name="cover sub")
text(s, "[Student A] and [Student B]   |   Neural Networks course   |   2 December 2026", 0.9, 5.6, 11.5, 0.5, size=16, bullet=False, name="cover names")
notes(s, "Say the question in one sentence: how do key similarity, the number of stored patterns and missing or noisy readings affect recall in the linear associative memories we studied? Then say: the faults are simulated, the data are measured.")

s = slide("The question", "Sensor validation on a hydraulic test rig")
text(s, ["A hydraulic rig is monitored by many sensors. When one reading is missing or noisy, can we recover it from the others?",
         "Chapter 2 gives us linear associative memories: a stored pattern is recalled by one matrix product, b = M a.",
         "Research question: how do the similarity between stored keys, the number of stored patterns, and missing or noisy readings affect recall?"], 0.6, 1.8, 7.4, 4.6, size=20, name="s2 bullets")
text(s, ["Data: UCI hydraulic systems, 2,205 measured 60-second cycles, 14 physical sensors.", f"Method: store {q0} signatures, hide one or two sensors in held-out cycles, reconstruct them.", f"Repeated over {R.SEEDS} random splits."],
     8.4, 1.8, 4.4, 3.2, size=16, name="s2 right")
callout(s, "The faults are SIMULATED on clean, measured cycles. They are not real sensor failures.", 8.4, 5.2, 4.4, 1.3, size=16)
notes(s, "Be explicit on slide 2 that the data are measured but the missing and noisy sensors are simulated by us. The dataset has no missing values. This is sensor-validation research on one laboratory rig, not a controller.")

s = slide("Course theory: from a key to a response", "Auto-association: store signatures a, set b = a, repair a damaged cue")
text(s, ["Stored pairs: A (p x q) keys, B (m x q) responses, memory M (m x p); recall b = M a.",
         "Correlation memory: M = B Aᵀ. Exact only if the keys are orthogonal; otherwise cross-talk v_j = sum over k != j of b_k (a_kᵀ a_j).",
         "Pseudo-inverse memory: M = B A⁺. If the keys are independent, M A = B: stored keys come back exactly.",
         f"Hand example: a1 = (1,0,0), a2 = (0.6,0.8,0). Correlation recalls a1 as ({ver['hand_example']['corr_recall_a1'][0]:.1f}, {ver['hand_example']['corr_recall_a1'][1]:.1f}): the extra 0.6 is cross-talk. Pseudo-inverse: (1, 0)."],
     0.6, 1.75, 6.3, 5.2, size=17, name="s3 bullets")
picture(s, "fig1_theory_example.png", 7.1, 1.9, 5.9, 3.6)
notes(s, "Walk through the 2 by 2 example: both keys have length one, the dot product is 0.6, so the correlation memory adds 0.6 times b2 to the recall of a1. The pseudo-inverse removes it because the keys are independent.")

s = slide("Verified on the professor's exercise", "Final exam, autumn 2021, Exercice 4: three keys, three responses")
e = ver["exam_2021_exercise_4"]
text(s, ["M1 = B Aᵀ (correlation) computed by hand and in code; M2 = B A⁺ in exact fractions, equal to NumPy.",
         "The keys are independent (rank 3), so M2 A = B exactly.",
         "M1 does not recall the stored responses: the keys are not unit length and a2ᵀ a3 = 1, so M1 a2 = 2 b2 + b3 = (1, 1, -1) instead of b2.",
         "We could not find the Chapter 2 slides, so this exam exercise is our verified course exercise."], 0.6, 1.75, 4.6, 5.2, size=16, name="s4 bullets")
picture(s, "fig2_exam_exercise.png", 5.4, 2.0, 7.6, 3.6)
notes(s, "Say which exercise it is and that M2 is exact: first row 2/3, -1, 1/3, -1/3. The bar chart shows that M2 recalls every stored key exactly while M1 does not.")

s = slide("Error correction and Gram-Schmidt", "The chapter's iterative rule, and why orthogonalizing is not a new model")
text(s, ["Error correction: M <- M + eta (b_k - M a_k) a_kᵀ, eta > 0, applied pair by pair, starting from M = 0.",
         f"Checked on one stored pair: with a unit key and eta = 1 the pair becomes exact in one step ({ver['update_rule']['eta_1.0']['error_after']:.0e} error afterwards); with eta = 0.5 the error halves.",
         f"On a well-conditioned example it converges to the pseudo-inverse projector A A⁺ (distance {ver['convergence']['distance_to_pinv']:.0e}).",
         f"Gram-Schmidt (p. 10): Q Qᵀ equals A A⁺ (largest difference {ver['gram_schmidt']['max_difference']:.0e}), so orthogonalized recall is the same projector, not an extra model."],
     0.6, 1.75, 12.0, 4.0, size=19, name="s5 bullets")
callout(s, f"{ver['n_checks']} numerical checks of the course mathematics, all passing.", 0.6, 6.0, 8.0, 0.8, size=16, fill=RGBColor(0xE8, 0xF1, 0xFA), color=BLUE)
notes(s, "Stress that these are verifications of the chapter's formulas, not empirical results. The convergence claim is for independent, well-conditioned keys; our rig keys are nearly dependent, which matters later.")

s = slide("Data and stored signatures", "UCI Condition monitoring of hydraulic systems, dataset 447")
text(s, ["Each cycle becomes 28 features: mean and standard deviation of 14 physical sensors (virtual CE, CP, SE excluded).",
         f"Pump states: {R.RES['dataset']['pump_counts']['0']}, {R.RES['dataset']['pump_counts']['1']} and {R.RES['dataset']['pump_counts']['2']} cycles; all three occur in train, validation and test.",
         f"Stored signatures: k-means centroids of the training cycles, {R.CFG['k_per_state']} per pump state, q = {q0}; unit-length columns of A, B = A.",
         f"The keys are very similar: mean cosine {R.F0['mean_abs_similarity']:.2f}, largest {R.F0['max_abs_similarity']:.2f}, condition number about {R.F0['cond_A']:.0e}."], 0.6, 1.75, 5.0, 5.4, size=16, name="s6 bullets")
picture(s, "fig3_data_overview.png", 5.8, 2.1, 7.2, 3.0)
picture(s, "fig4_gram_matrix.png", 8.5, 5.0, 2.4, 2.3)
notes(s, "The left plot shows the features are redundant, the middle one that the pump state organizes them. The small matrix is A transpose A: large off-diagonal entries are the cross-talk the theory warns about.")

s = slide("Experiment design: no leakage, same cues for every method")
steps = ["Split cycles\n(train / val / test)", "Scale and store\n(training only)", "Simulate faults\n(test cycles)", "Recall\n(6 methods)", "Score\n(standardized units)"]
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
         "Six methods on identical cues: zero fill, nearest stored signature, correlation, pseudo-inverse, error correction, and our mask-aware ridge extension (lambda tuned on validation only).",
         f"Errors in standardized units on the hidden features and on the whole vector; {R.SEEDS} seeds; configuration frozen before the test cycles were used (hash {R.RES['config_hash']}).",
         "Stress test: a grouped split that holds out whole operating conditions."], 0.6, 3.2, 12.2, 3.9, size=17, name="s7 bullets")
notes(s, "Emphasise: split first, scaler and stored signatures from training cycles only, validation used only to tune lambda, test used once. A unit test alters the test cycles and checks that the stored memory does not change.")

s = slide("Main result", "Cross-talk sinks the correlation memory; a simple baseline is competitive")
picture(s, "fig5_main_results.png", 0.4, 1.8, 8.6, 5.2)
text(s, [f"Correlation memory: {f3(m1['correlation'])} on the hidden sensor, worse than zero fill ({f3(m1['zero_fill'])}): cross-talk.",
         f"Pseudo-inverse {f3(m1['pseudo_inverse'])}, error correction {f3(m1['error_correction'])}; but copying the nearest stored signature gives {f3(m1['nearest_prototype'])}.",
         f"On the whole signature the memory is better: {f3(f0['pseudo_inverse'])} against {f3(f0['nearest_prototype'])} with nothing hidden.",
         f"Our mask-aware ridge is best on the hidden sensor: {f3(m1['masked_ridge'])}."], 9.2, 1.85, 3.8, 5.3, size=15, name="s8 bullets")
notes(s, "Hidden-sensor error: 1.0 is what the training mean achieves. The correlation memory is worse than that. Both course memories that handle similarity cut the error by more than 40 percent but do not beat copying the nearest stored signature.")

s = slide("How consistent is that? Paired comparison over 5 seeds")
rows = [("Pseudo-inverse vs nearest signature (hidden features)", paired("main", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")),
        ("Error correction vs pseudo-inverse (hidden features)", paired("main", 1, 0.0, "masked_rmse", "error_correction", "pseudo_inverse")),
        ("Mask-aware ridge vs nearest signature (hidden features)", paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "nearest_prototype")),
        ("Mask-aware ridge vs pseudo-inverse (hidden features)", paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "pseudo_inverse")),
        ("Pseudo-inverse vs nearest signature (whole vector, nothing hidden)", paired("main", 0, 0.0, "full_rmse", "pseudo_inverse", "nearest_prototype"))]
tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.7), Inches(1.7), Inches(11.9), Inches(3.4)).table
for j, (h_, w_) in enumerate([("Comparison (A vs B, one sensor hidden unless stated)", 7.4), ("A minus B (negative: A is better)", 2.6), ("Seeds where A is better", 1.9)]):
    tbl.columns[j].width = Inches(w_)
    c_ = tbl.cell(0, j); c_.text = h_
    c_.text_frame.paragraphs[0].runs[0].font.size = Pt(14); c_.text_frame.paragraphs[0].runs[0].font.bold = True
for i, (lab, d) in enumerate(rows, 1):
    for j, v in enumerate([lab, f"{d['diff']:+.3f}  (std {d['std']:.3f})", f"{d['wins']} of {d['n']}"]):
        c_ = tbl.cell(i, j); c_.text = v
        c_.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
text(s, ["The pseudo-inverse memory is worse than the nearest signature on the hidden sensor in every seed, and better on the whole signature in every seed.",
         "5 seeds describe consistency of the sign; they are not a significance test."], 0.7, 5.35, 11.9, 1.6, size=17, name="s9 bullets")
notes(s, "Every row has a consistent sign across the five seeds. Error correction is slightly better than the pseudo-inverse on hidden sensors and it has not fully converged; that may act like regularization, which we did not test. We report it as an observation.")

s = slide("Noisy readings")
picture(s, "fig6_noise.png", 0.4, 1.4, 8.4, 4.0)
text(s, [f"Noise on the observed features hurts the pseudo-inverse memory more: {f3(n_p[0])} to {f3(n_p[1])} at sigma = {smax:g}.",
         f"The nearest signature barely moves: {f3(n_n[0])} to {f3(n_n[1])}.",
         "With nothing hidden the memories do remove part of the noise (right), which fits the slide's motivation, but they are not the best denoiser here."], 9.0, 1.5, 4.0, 5.4, size=15, name="s10 bullets")
notes(s, "Noise is added to standardized features, not to raw samples. The right panel shows how much of the injected noise each method removes.")

s = slide("More patterns is not better", "Key similarity matters only for some of the methods")
picture(s, "fig7_capacity.png", 0.3, 1.8, 6.5, 3.1)
picture(s, "fig8_similarity.png", 6.9, 1.8, 6.1, 3.1)
text(s, [f"Pseudo-inverse error is lowest near q = {bq} ({f3(qp[bq])}) and rises to {f3(qp[max(qs)])} at q = {max(qs)}: as q approaches p = 28 the memory tends to the identity and copies the zero-filled cue.",
         f"Controlled similarity: the pseudo-inverse is unchanged ({f3(min(sp))} to {f3(max(sp))}) because it depends only on the span of the keys; the nearest signature worsens from {f3(sn[0])} to {f3(sn[-1])}; the correlation memory stays bad."], 0.6, 5.0, 12.2, 2.3, size=16, name="s11 bullets")
notes(s, "This is the Gram-Schmidt point in numbers: orthogonalizing or whitening the keys does not change B A-plus. Cross-talk is a property of the correlation memory's dependence on key correlations.")

s = slide("The error-correction rule at work")
picture(s, "fig9_learning_curve.png", 0.4, 1.5, 8.2, 3.5)
text(s, [f"Training error falls for every learning rate (after {etas and ec[etas[1]][-1][0]:g} epochs: {ec[etas[1]][-1][1]:.1e} at eta = {etas[1]}).",
         f"But the distance to B A⁺ stays visibly above zero ({ec[etas[1]][-1][2]:.2f}): our keys are almost dependent (condition number about {R.F0['cond_A']:.0e}), so convergence is very slow.",
         "Stopping short of B A⁺ may act like regularization (not tested); the result is slightly better on hidden sensors, an observation and not a promise."], 8.8, 1.5, 4.2, 5.5, size=15, name="s12 bullets")
notes(s, "We state eta, the update order (cyclic), the start (M = 0) and the stopping rule (training error below 1e-10 or 2000 epochs). It hit the epoch limit.")

s = slide("Which sensors? And a failure")
picture(s, "fig10_per_sensor.png", 0.3, 1.4, 8.0, 3.3)
picture(s, "fig12_failure_case.png", 8.5, 1.4, 4.5, 3.3)
text(s, [f"Easiest sensors: {', '.join(easy)}; hardest: {', '.join(hard)}. Sensors that mainly reflect the pump state are the ones a stored signature can supply.",
         f"Worst case (right): the pseudo-inverse returns {R.FAIL['pseudo_inverse'][1]:.1f} for a value whose truth is {R.FAIL['clean'][1]:.1f}. A likely cause: a projection onto nearly parallel keys amplifies small changes in the cue (not isolated).",
         f"Over all cycles and single-sensor faults the nearest signature has the smaller error {R.FAIL['nearest_beats_pinv_share']:.0%} of the time."], 0.6, 4.95, 12.2, 2.3, size=16, name="s13 bullets")
notes(s, "Be ready to explain the failure: exact recall of a stored key does not mean robust repair of a cue that is not a stored key.")

s = slide("Stress test: hold out whole operating conditions")
picture(s, "fig11_grouped_split.png", 0.4, 1.5, 7.4, 4.0)
text(s, [f"Never easier than the ordinary split (pseudo-inverse {f3(gr['pseudo_inverse'][0])} to {f3(gr['pseudo_inverse'][1])}, nearest signature {f3(gr['nearest_prototype'][0])} to {f3(gr['nearest_prototype'][1])}).",
         "The ranking of the methods is the same, so the random-split results are not an artifact of near-duplicate cycles.",
         "Other operating regimes may still behave differently."], 8.1, 1.6, 4.9, 5.0, size=16, name="s14 bullets")
notes(s, "Entire conditions (cooler, valve, pump, accumulator) are held out; every pump state still occurs in training and test.")

s = slide("Our extension: use the mask", "Labelled as ours, not a formula from Chapter 2")
text(s, ["A fixed matrix M treats a hidden coordinate as the value 0, which is wrong information.",
         "With the observed rows A_o of A and the observed part x_o of the cue: c = (A_oᵀ A_o + lambda I)⁻¹ A_oᵀ x_o, reconstruction A c; lambda chosen on validation cycles only.",
         f"Result: best on hidden sensors ({f3(m1['masked_ridge'])}), better than the nearest signature by {f3(-p_rn1['diff'])} and than the pseudo-inverse by {f3(-p_rp1['diff'])}, in all {R.SEEDS} seeds.",
         "It answers a weakness we observed (zero fill), and both of us can derive it: it is a ridge regression on the observed coordinates."], 0.6, 1.8, 12.0, 4.8, size=20, name="s15 bullets")
notes(s, "Say clearly that it is our extension and why it helps: it ignores the hidden coordinates instead of reading them as zeros.")

s = slide("Conclusions and limits")
text(s, ["Theory confirmed in numbers: non-orthogonal keys make the correlation memory fail; the pseudo-inverse depends only on the span of the keys.",
         "Exact recall of stored keys is not robust repair of a damaged cue: a one-line nearest-signature baseline is competitive, and using the mask does better.",
         "More stored patterns is not better (conditioning, and M tends to the identity as q approaches p).",
         "Limits: simulated faults on one rig; mean and std features; k-means centroids as signatures; 5 seeds; no deployment claim."], 0.6, 1.7, 12.2, 3.9, size=19, name="s16 bullets")
callout(s, "We report that the chapter's methods did not beat a simple baseline on the hidden sensors, instead of searching for a setting where they win.", 0.6, 5.7, 12.2, 1.2, size=18, fill=RGBColor(0xE8, 0xF1, 0xFA), color=BLUE)
notes(s, "Prepare answers: why are the stored keys unit length; what do q <= p and rank mean; why does the pseudo-inverse recall stored keys exactly but not noisy cues; how were the sensors hidden; why does the nearest signature win.")

s = slide("Backup: reproducibility")
text(s, [f"One command regenerates everything: python -I run_all.py (single thread, identical numbers on a rerun). 32 tests.",
         f"Configuration hash {R.RES['config_hash']}; Python {R.RES['versions']['python']}, NumPy {R.RES['versions']['numpy']}.",
         "Data: UCI dataset 447, zip SHA-256 24128aad2ee4...bc69079af1f2; untrusted downloaded data kept apart from the code and read in isolated mode.",
         "Leakage tests: changing test or validation cycles leaves the stored memory unchanged; lambda is chosen on validation only."], 0.6, 1.8, 12.2, 4.8, size=19, name="s17 bullets")
notes(s, "Use this slide if asked about reproducibility or leakage.")

if problems:
    print("LAYOUT PROBLEMS:")
    for p_ in problems:
        print("  -", p_)
    sys.exit(1)
out = HERE / "presentation.pptx"
prs.save(out)
print("wrote", out, "|", len(prs.slides), "slides")
