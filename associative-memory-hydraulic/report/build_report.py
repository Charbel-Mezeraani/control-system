"""Builds report/report.docx from the results files. Run: python -I report/build_report.py

Every number is read from results/; each qualitative claim is asserted against the data first (see resultdata.check)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

import resultdata as R  # noqa: E402
from resultdata import NAME, cell, check, f3, paired, pm  # noqa: E402

FIG = R.ROOT / "results" / "figures"
doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.3)
    s.top_margin = s.bottom_margin = Cm(2.2)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.color.rgb = "Calibri", Pt(size), RGBColor(0x1F, 0x3A, 0x5F)
fig_no = [0]
tab_no = [0]


def para(text, bold=False, italic=False, size=None, align=None, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def rich(parts, space_after=6):
    """parts: list of (text, 'b'|'i'|'') tuples in one paragraph."""
    p = doc.add_paragraph()
    for t, f in parts:
        r = p.add_run(t)
        r.bold, r.italic = "b" in f, "i" in f
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    p.paragraph_format.space_after = Pt(2)
    return p


def eq(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name, r.italic = "Cambria Math", True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)


def shade(cell_, hex_):
    tcPr = cell_._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def table(rows, header, caption, widths=None, font=9):
    tab_no[0] += 1
    cap = doc.add_paragraph()
    r = cap.add_run(f"Table {tab_no[0]}. {caption}")
    r.bold, r.font.size = True, Pt(9.5)
    cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold, run.font.size = True, Pt(font)
        shade(c, "DCE6F1")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(name, caption, width=15.5):
    fig_no[0] += 1
    doc.add_picture(str(FIG / name), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    r = cap.add_run(f"Figure {fig_no[0]}. {caption}")
    r.italic, r.font.size = True, Pt(9.5)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)


# ---------------------------------------------------------------------------------------------------------------- numbers and claims
FAIL = R.FAIL
K = R.CFG["k_per_state"]
q0 = R.F0["q"]
m1 = {m: cell("main", m, "masked_rmse", k=1) for m in R.METHODS if m != "zero_fill" or True}
m2 = {m: cell("main", m, "masked_rmse", k=2) for m in R.METHODS}
f0 = {m: cell("main", m, "full_rmse", k=0) for m in R.METHODS}
p_pn1 = paired("main", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")
p_pn2 = paired("main", 2, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")
p_rn1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "nearest_prototype")
p_rp1 = paired("main", 1, 0.0, "masked_rmse", "masked_ridge", "pseudo_inverse")
p_ep1 = paired("main", 1, 0.0, "masked_rmse", "error_correction", "pseudo_inverse")
p_pn0 = paired("main", 0, 0.0, "full_rmse", "pseudo_inverse", "nearest_prototype")
p_cz1 = paired("main", 1, 0.0, "masked_rmse", "correlation", "zero_fill")
check(p_pn1["wins"] == 0 and p_pn2["wins"] == 0, "the pseudo-inverse memory is worse than the nearest stored signature on the hidden sensors in every seed")
check(p_rn1["wins"] == R.SEEDS and p_rp1["wins"] == R.SEEDS, "the mask-aware ridge is better than the nearest signature and the pseudo-inverse in every seed")
check(p_ep1["wins"] == R.SEEDS, "error correction is better than the pseudo-inverse in every seed")
check(p_pn0["wins"] == R.SEEDS, "the pseudo-inverse memory beats the nearest signature on the whole vector in every seed")
check(p_cz1["wins"] == 0 and m1["correlation"] > m1["zero_fill"], "the correlation memory is worse than zero fill")
check(m1["pseudo_inverse"] < m1["zero_fill"] and m1["nearest_prototype"] < m1["zero_fill"], "memories and the baseline beat zero fill")

noise = {s: {m: cell("noise", m, "masked_rmse", k=1, sigma=s) for m in R.METHODS} for s in R.CFG["noise_levels"]}
noise0 = {s: {m: cell("noise", m, "full_rmse", k=0, sigma=s) for m in R.METHODS} for s in R.CFG["noise_levels"]}
smax = max(R.CFG["noise_levels"])
check(noise[smax]["pseudo_inverse"] > noise[0.0]["pseudo_inverse"] and (noise[smax]["pseudo_inverse"] - noise[0.0]["pseudo_inverse"]) > 2 * (noise[smax]["nearest_prototype"] - noise[0.0]["nearest_prototype"]),
      "noise hurts the pseudo-inverse memory more than the nearest signature")
check(noise0[smax]["pseudo_inverse"] < noise0[smax]["zero_fill"], "the pseudo-inverse memory removes part of the noise")

qs = sorted(set(R.S[R.S.experiment == "q_sweep"].q))
qs_pinv = {q: cell("q_sweep", "pseudo_inverse", "masked_rmse", k=1, q=q) for q in qs}
qs_near = {q: cell("q_sweep", "nearest_prototype", "masked_rmse", k=1, q=q) for q in qs}
qs_ridge = {q: cell("q_sweep", "masked_ridge", "masked_rmse", k=1, q=q) for q in qs}
qs_corr = {q: cell("q_sweep", "correlation", "masked_rmse", k=1, q=q) for q in qs}
best_q_pinv = min(qs_pinv, key=qs_pinv.get)
check(qs_pinv[max(qs)] > qs_pinv[best_q_pinv] + 0.1 and best_q_pinv < max(qs), "the pseudo-inverse memory gets worse when q approaches p")
check(qs_corr[max(qs)] > qs_corr[9] > 1.0, "the correlation memory gets worse with more stored patterns")

blends = R.CFG["similarity_blend"]
sim_pinv = [cell("similarity", "pseudo_inverse", "masked_rmse", k=1, blend=b) for b in blends]
sim_near = [cell("similarity", "nearest_prototype", "masked_rmse", k=1, blend=b) for b in blends]
sim_corr = [cell("similarity", "correlation", "masked_rmse", k=1, blend=b) for b in blends]
sim_ec = [cell("similarity", "error_correction", "masked_rmse", k=1, blend=b) for b in blends]
sim_x = [R.S[(R.S.experiment == "similarity") & (R.S.blend == b) & (R.S.method == "pseudo_inverse")].mean_similarity.iloc[0] for b in blends]
check(max(sim_pinv) - min(sim_pinv) < 0.05, "the pseudo-inverse memory does not depend on the key similarity")
check(all(a < b for a, b in zip(sim_near, sim_near[1:])), "the nearest-signature baseline gets worse as the keys become similar")
check(min(sim_corr) > 1.0, "the correlation memory stays bad at every similarity")

gr = {(m, k): (cell("main", m, "masked_rmse", k=k), cell("grouped", m, "masked_rmse", k=k)) for m in ("zero_fill", "nearest_prototype", "pseudo_inverse", "masked_ridge") for k in (1, 2)}
check(all(g >= r for r, g in gr.values()), "holding out whole operating conditions is never easier than an ordinary split")
pg = paired("grouped", 1, 0.0, "masked_rmse", "pseudo_inverse", "nearest_prototype")

ps = R.S[R.S.experiment == "per_sensor"]
pin = ps[ps.method == "pseudo_inverse"].set_index("sensor").masked_rmse_mean.sort_values()
near = ps[ps.method == "nearest_prototype"].set_index("sensor").masked_rmse_mean
easy, hard = list(pin.index[:3]), list(pin.index[-3:])
near_wins = [s for s in pin.index if near[s] < pin[s]]
pinv_wins = [s for s in pin.index if pin[s] < near[s]]
check(len(near_wins) >= 5 and len(pinv_wins) >= 3, "the per-sensor picture is mixed")

ec_h = R.RES["curves"]
curve_final = {e: (h[-1][0], h[-1][1], h[-1][2]) for e, h in ec_h.items()}

# ---------------------------------------------------------------------------------------------------------------- title
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Associative Memory for Recovering Missing Hydraulic Sensor Readings")
r.bold, r.font.size, r.font.color.rgb = True, Pt(20), RGBColor(0x1F, 0x3A, 0x5F)
para("Linear associative memories (Neural Networks, Chapter 2) tested on a measured hydraulic test rig", italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
para("[Student A] and [Student B]  |  Neural Networks course  |  2 December 2026", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)

# ---------------------------------------------------------------------------------------------------------------- summary
doc.add_heading("Summary", 1)
para(f"The question is how three things affect recall in the linear associative memories of Chapter 2: the similarity between the stored keys, the number of stored patterns, and missing or noisy "
     f"input readings. We store {q0} signatures of a hydraulic test rig (2,205 measured 60-second cycles, UCI dataset 447), hide one or two sensors in held-out cycles, and reconstruct them. "
     f"The missing and noisy readings are simulated; the dataset has none. Everything is repeated over {R.SEEDS} random splits, and all methods see exactly the same corrupted cues.")
rich([("What we found. ", "b"), (f"(1) The correlation memory B Aᵀ fails: its error on the hidden sensors is {f3(m1['correlation'])} in standardized units, worse than filling in the training mean "
      f"({f3(m1['zero_fill'])}). This is the cross-talk of the theory: our stored keys are far from orthogonal (mean cosine {f3(R.F0['mean_abs_similarity'])}, largest {f3(R.F0['max_abs_similarity'])}). "
      f"(2) The pseudo-inverse memory B A⁺ repairs this ({f3(m1['pseudo_inverse'])}), but it does not beat the simplest competitor, copying the nearest stored signature ({f3(m1['nearest_prototype'])}); "
      f"it is worse in all {R.SEEDS} seeds. It is better at reconstructing the whole signature ({f3(f0['pseudo_inverse'])} against {f3(f0['nearest_prototype'])} with nothing hidden). "
      f"(3) More stored patterns is not better: the pseudo-inverse error is lowest near q = {best_q_pinv} and rises to {f3(qs_pinv[max(qs)])} at q = {max(qs)}. "
      f"(4) In a controlled test the key similarity does not change the pseudo-inverse memory at all, because it depends only on the span of the keys, but it hurts the nearest-signature baseline and the correlation memory. "
      f"(5) Our own mask-aware ridge recall, which uses the knowledge of which sensors are missing, is best on the hidden sensors ({f3(m1['masked_ridge'])}), in every seed.", "")])
para("These are results on one laboratory rig with simulated faults. They are not a claim about deployed reliability, and this is sensor-validation research, not a controller.", italic=True)

# ---------------------------------------------------------------------------------------------------------------- 1 theory
doc.add_heading("1. The course mathematics", 1)
para("Notation follows the chapter. A linear associative memory stores q pairs (aₖ, bₖ). The keys are the columns of A (p × q), the responses the columns of B (m × q), and the memory is a matrix M (m × p) "
     "applied in one linear step. In auto-association the response is the key itself, B = A, and a damaged cue a′ is repaired by M a′.")
eq("b = M a          M_corr = B Aᵀ          M_pinv = B A⁺          M ← M + η (bₖ − M aₖ) aₖᵀ,  η > 0")
bullet("Correlation memory. For unit-length stored keys, M_corr aⱼ = bⱼ + vⱼ with cross-talk vⱼ = Σₖ≠ⱼ bₖ (aₖᵀ aⱼ). The cross-talk is zero only when the keys are orthogonal (course pp. 8-9).")
bullet("Pseudo-inverse memory. If the keys are linearly independent, M_pinv A = B: stored keys are recalled exactly. It does not by itself guarantee good recall of a noisy cue, so we test that rather than assume it.")
bullet("Error correction. Start from M = 0 and visit the pairs in a fixed order, applying the update above. For one pair with a unit-length key and η = 1 the pair becomes exact in one step; with η = 0.5 the error halves (verified numerically).")
bullet("Gram-Schmidt. Orthogonalizing the keys gives Q with Q Qᵀ = A A⁺. We verified this numerically, so the orthogonalized memory is the same projector as the pseudo-inverse one, not a separate model.")
doc.add_heading("Two verified examples", 2)
h = R.VER["hand_example"]
para(f"Example 1 (hand-checkable). Two unit keys a₁ = (1, 0, 0) and a₂ = (0.6, 0.8, 0) with b₁ = (1, 0) and b₂ = (0, 1). Then B Aᵀ a₁ = ({h['corr_recall_a1'][0]:.1f}, {h['corr_recall_a1'][1]:.1f}): the extra 0.6 is cross-talk, "
     f"because a₁ᵀ a₂ = 0.6. The pseudo-inverse memory gives ({h['pinv_recall_a1'][0]:.0f}, {h['pinv_recall_a1'][1]:.0f}), the exact stored response.")
figure("fig1_theory_example.png", "The hand example: two non-orthogonal unit keys and what each memory returns for the first key.", 14)
e = R.VER["exam_2021_exercise_4"]
para("Example 2 (the professor's exercise). Exercice 4 of the autumn 2021 final exam gives three keys a₁ = (0,1,0,0), a₂ = (0,0,1,1), a₃ = (1,0,1,0) and responses b₁ = (−1,0,1), b₂ = (0,1,−1), b₃ = (1,−1,1), "
     "and asks for the correlation memory M₁ and the pseudo-inverse memory M₂. We solved it by hand and in code (exact fractions agree with NumPy):")
table([[f"{r[0]:g}", f"{r[1]:g}", f"{r[2]:g}", f"{r[3]:g}"] for r in e["M1_correlation"]], ["col 1", "col 2", "col 3", "col 4"], "M₁ = B Aᵀ (correlation memory), exact.", [3, 3, 3, 3], 10)
table([[x for x in r] for r in e["M2_exact_fractions"]], ["col 1", "col 2", "col 3", "col 4"], "M₂ = B A⁺ (pseudo-inverse memory), exact fractions.", [3, 3, 3, 3], 10)
para("The keys are independent (rank 3), so M₂ A = B exactly. M₁ does not recall the stored responses: the keys are not unit length and a₂ᵀ a₃ = 1, so for instance M₁ a₂ = 2 b₂ + b₃ = (1, 1, −1) instead of b₂. "
     "(The Chapter 2 slides were not available to us, so this exam exercise, written by the professor, is our verified course exercise.)")
figure("fig2_exam_exercise.png", "The exam exercise: both memories as matrices, and how well each recalls the stored keys.", 15.5)

# ---------------------------------------------------------------------------------------------------------------- 2 data and protocol
doc.add_heading("2. Data and experimental protocol", 1)
c = R.RES["counts_by_pump"]
para(f"Data. We use the UCI dataset Condition monitoring of hydraulic systems (Helwig, Pignanelli and Schütze; 2,205 laboratory cycles of 60 s). Every cycle is one row in each sensor file, annotated with the condition of "
     f"four components. We use the 14 physical sensors (6 pressures, motor power, 2 flows, 4 temperatures, vibration); the virtual channels CE, CP and SE are excluded. Each cycle becomes 28 features: the mean and the "
     f"standard deviation of each sensor. All rows align with the profile file and there are no missing values. The pump-leakage states have {R.RES['dataset']['pump_counts']['0']}, "
     f"{R.RES['dataset']['pump_counts']['1']} and {R.RES['dataset']['pump_counts']['2']} cycles.")
figure("fig3_data_overview.png", "The 28 features are strongly correlated and organized by pump state, which is why a small memory can reconstruct them.", 16)
para("Simulated faults. The dataset has no failed sensors. In held-out clean cycles we hide a sensor by removing both its mean and its standard deviation; the fixed-matrix methods receive 0 there (the training mean "
     "after standardization). For noisy cues we add Gaussian noise to the observed standardized features (a feature-level perturbation, not noise on the raw samples). The clean vector is the scoring target only.")
doc.add_heading("Design that prevents leakage", 3)
bullet(f"Cycles are split into train, validation and test before anything is fitted (60/20/20, stratified by pump state; seed 0 gives {R.F0['counts']['train']}/{R.F0['counts']['val']}/{R.F0['counts']['test']} cycles). The scaler and the stored signatures use training cycles only.")
bullet(f"Stored signatures: for each pump state, k-means centroids of the standardized training cycles ({K} per state, q = {q0} in all). The columns of A are these centroids scaled to unit length, and B = A. "
       f"A has rank {R.F0['rank_A']}, but its condition number is about {R.F0['cond_A']:.1e}: the centroids of one pump state are almost parallel.")
bullet("Baselines: zero fill (the training mean); the nearest stored signature, chosen on the observed coordinates only, whose full vector is returned.")
bullet("Methods from the chapter: correlation B Aᵀ, pseudo-inverse B A⁺ (numpy.linalg.pinv), and error correction (η = 0.5, cyclic order, from M = 0, at most 2000 epochs). Our extension, labelled as ours: mask-aware ridge recall "
       f"c = (A_oᵀ A_o + λI)⁻¹ A_oᵀ x_o, reconstruction A c, with λ chosen on validation cycles only (λ = {R.RES['lambda_seed0']:g} for seed 0).")
bullet("Metrics, in standardized units: RMSE and MAE on the hidden features (only when something is hidden) and RMSE on the whole 28-feature vector. All methods see exactly the same corrupted cues.")
bullet(f"Everything is repeated over {R.SEEDS} seeds (different split, centroids and noise). The configuration was frozen before the test cycles were evaluated (hash {R.RES['config_hash']}).")
doc.add_heading("Stress test: holding out whole operating conditions", 3)
para("An ordinary random cycle split can put cycles of the same operating condition in training and test. We also ran a grouped split in which an entire condition (cooler, valve, pump, accumulator) is held out; "
     "every pump state still occurs in all three parts.")

# ---------------------------------------------------------------------------------------------------------------- 3 results
doc.add_heading("3. Results", 1)
doc.add_heading("3.1 Recovering hidden sensors", 2)
table([[NAME[m], pm("main", m, "masked_rmse", k=1), pm("main", m, "masked_rmse", k=2), pm("main", m, "full_rmse", k=0), pm("main", m, "full_rmse", k=2)] for m in R.METHODS],
      ["Method", "hidden features, 1 sensor hidden", "hidden features, 2 sensors hidden", "whole vector, nothing hidden", "whole vector, 2 hidden"],
      f"Test error in standardized units, mean ± standard deviation across {R.SEEDS} seeds (lower is better). A value of 1 is what predicting the training mean achieves on a standardized feature.", [4.6, 3.1, 3.1, 3.0, 2.8], 8.5)
figure("fig5_main_results.png", "Main result on the test cycles. Left: error on the hidden sensors. Right: error on the whole signature.", 16)
para(f"Four points stand out. First, the correlation memory is worse than not repairing anything: {f3(m1['correlation'])} against {f3(m1['zero_fill'])} for zero fill. Its recall of the stored keys is also poor "
     f"(Frobenius error {R.F0['stored_key_recall_error']['correlation']:.2f}, against {R.F0['stored_key_recall_error']['pseudo_inverse']:.4f} for the pseudo-inverse memory): with keys this similar, the cross-talk dominates. "
     f"Second, both course memories that handle similarity (pseudo-inverse and error correction) cut the error of zero fill by {1 - m1['pseudo_inverse'] / m1['zero_fill']:.0%} and {1 - m1['error_correction'] / m1['zero_fill']:.0%}, but the simple nearest-signature baseline is as good or better on the hidden sensors: "
     f"{f3(m1['nearest_prototype'])} against {f3(m1['pseudo_inverse'])} for the pseudo-inverse memory, a gap of {f3(p_pn1['diff'])} that has the same sign in {R.SEEDS - p_pn1['wins']} of {R.SEEDS} seeds. "
     f"Third, the memory is better as a whole-signature repair: with nothing hidden its error is {f3(f0['pseudo_inverse'])} against {f3(f0['nearest_prototype'])}, because the nearest signature replaces the entire cue by a centroid while "
     f"the memory keeps what the cue carries. Fourth, error correction is slightly but consistently better than the pseudo-inverse on hidden sensors ({f3(m1['error_correction'])} against {f3(m1['pseudo_inverse'])}, better in {p_ep1['wins']} of {R.SEEDS} seeds). "
     "It does not reach the pseudo-inverse solution (Section 3.5), and stopping short of it may act as a mild regularization (we did not test this directly); we report the difference as an observation, not as a promised improvement.")
table([[f"{NAME[a]}  vs  {NAME[b]}", f"{paired(e_, k_, 0.0, m_, a, b)['diff']:+.3f}", f"{paired(e_, k_, 0.0, m_, a, b)['std']:.3f}", f"{paired(e_, k_, 0.0, m_, a, b)['wins']} of {R.SEEDS}"]
       for (a, b, e_, k_, m_) in [("pseudo_inverse", "nearest_prototype", "main", 1, "masked_rmse"), ("error_correction", "pseudo_inverse", "main", 1, "masked_rmse"),
                                  ("masked_ridge", "nearest_prototype", "main", 1, "masked_rmse"), ("masked_ridge", "pseudo_inverse", "main", 1, "masked_rmse"),
                                  ("pseudo_inverse", "nearest_prototype", "main", 0, "full_rmse"), ("pseudo_inverse", "correlation", "main", 1, "masked_rmse")]],
      ["A  vs  B", "mean difference (A − B)", "std across seeds", "seeds where A is better"],
      "Paired per-seed differences (negative: A has the smaller error). The first five rows use the hidden-feature error with one sensor hidden except row 5, which is the whole-vector error with nothing hidden.", [8.2, 3.2, 2.6, 3.0], 8.5)
para(f"Our mask-aware extension is the best method for the hidden sensors ({f3(m1['masked_ridge'])}), better than the nearest signature by {f3(-p_rn1['diff'])} and than the pseudo-inverse memory by {f3(-p_rp1['diff'])}, in all {R.SEEDS} seeds. "
     "It explains why: a fixed matrix M treats a hidden coordinate as the value 0, which is wrong information; knowing the mask lets the method ignore those coordinates. It is our extension, not a formula from the chapter.")

doc.add_heading("3.2 Noisy readings", 2)
table([[f"{s:g}"] + [f3(noise[s][m]) for m in ("zero_fill", "nearest_prototype", "pseudo_inverse", "error_correction", "masked_ridge")] for s in R.CFG["noise_levels"]],
      ["noise σ", "zero fill", "nearest signature", "pseudo-inverse", "error correction", "mask-aware ridge"], "Error on the hidden sensor (one hidden) as noise is added to the observed features.", [2, 2.6, 3.2, 3, 3, 3.2], 9)
figure("fig6_noise.png", "Left: one sensor hidden and the others noisy. Right: nothing hidden; the memories remove part of the noise, the nearest signature the most.", 15.5)
para(f"Noise hurts the pseudo-inverse memory more than the nearest signature: at σ = {smax:g} its error rises from {f3(noise[0.0]['pseudo_inverse'])} to {f3(noise[smax]['pseudo_inverse'])}, while the nearest signature goes from "
     f"{f3(noise[0.0]['nearest_prototype'])} to {f3(noise[smax]['nearest_prototype'])}. With nothing hidden the memory does remove part of the noise (error {f3(noise0[smax]['pseudo_inverse'])} against {f3(noise0[smax]['zero_fill'])} for the noisy cue itself), "
     "which is in the spirit of the slide's motivation for the pseudo-inverse, but in our experiment it is not the best denoiser.")

doc.add_heading("3.3 The number of stored patterns", 2)
table([[str(q), f3(qs_near[q]), f3(qs_corr[q]), f3(qs_pinv[q]), f3(qs_ridge[q])] for q in qs], ["q stored signatures", "nearest signature", "correlation", "pseudo-inverse", "mask-aware ridge"],
      "Error on the hidden sensor (one hidden) as the number of stored signatures grows (p = 28 features).", [3.6, 3.2, 3, 3.2, 3.4], 9)
figure("fig7_capacity.png", "Left: error against q. Right: the mean key similarity and the condition number of A.", 15.5)
para(f"A memory with more patterns is not a better memory here. The pseudo-inverse error falls until about q = {best_q_pinv} ({f3(qs_pinv[best_q_pinv])}) and then rises to {f3(qs_pinv[max(qs)])} at q = {max(qs)}: as q approaches p = 28 the stored keys span almost "
     "the whole space, the memory M = A A⁺ approaches the identity, and the hidden coordinates are simply copied from a zero-filled cue, which is the zero-fill baseline. The correlation memory deteriorates steadily "
     f"({f3(qs_corr[9])} at q = 9 and {f3(qs_corr[max(qs)])} at q = {max(qs)}) because the cross-talk adds up. With very few signatures (q = {min(qs)}) every method is poor because three pump-state means cannot describe the variation inside a state.")

doc.add_heading("3.4 Key similarity: a controlled test", 2)
table([[f"{b:g}", f"{x:.2f}", f3(n), f3(cc), f3(p), f3(ec)] for b, x, n, cc, p, ec in zip(blends, sim_x, sim_near, sim_corr, sim_pinv, sim_ec)],
      ["blend t", "mean |cosine|", "nearest signature", "correlation", "pseudo-inverse", "error correction"], "Each stored signature is pulled towards the common mean by a weight t, raising the key similarity on purpose.", [2, 2.6, 3.4, 3, 3.2, 3.2], 9)
figure("fig8_similarity.png", "Controlled key similarity. The pseudo-inverse memory is unchanged; the nearest-signature baseline and the correlation memory are not.", 11)
para(f"Pulling each signature towards the mean keeps the span of the keys, so the pseudo-inverse memory B A⁺ = A A⁺ is the same projector: its error moves only between {f3(min(sim_pinv))} and {f3(max(sim_pinv))}. "
     f"The nearest-signature baseline degrades from {f3(sim_near[0])} to {f3(sim_near[-1])} as its prototypes collapse together. The correlation memory stays bad at every similarity ({f3(min(sim_corr))} or more). "
     "This is the theory of pp. 8-9 and p. 10 in numbers: cross-talk is a property of how the keys are correlated, while the pseudo-inverse (like Gram-Schmidt) depends on the span only.")

doc.add_heading("3.5 The error-correction rule", 2)
etas = list(ec_h.keys())
figure("fig9_learning_curve.png", "Error correction from M = 0 for three learning rates: training error and distance to the pseudo-inverse memory per epoch.", 14.5)
para(f"The training error falls steadily for every learning rate (after {curve_final[etas[0]][0]:g} epochs it is {curve_final[etas[0]][1]:.1e} for η = {etas[0]}, {curve_final[etas[1]][1]:.1e} for η = {etas[1]} and "
     f"{curve_final[etas[2]][1]:.1e} for η = {etas[2]}), but the distance to B A⁺ stays visibly above zero ({curve_final[etas[1]][2]:.2f} at η = {etas[1]}). In theory, from M = 0 with independent keys, the rule converges to the pseudo-inverse "
     "memory (we verified this on a well-conditioned example). Our stored keys are almost dependent (condition number about "
     f"{R.F0['cond_A']:.0e}), so convergence along the weak directions is extremely slow. The practical difference is that the rule gets to a good mapping without computing a pseudo-inverse; that stopping early may act like regularization is a possibility we did not test.")

doc.add_heading("3.6 Which sensors can be recovered?", 2)
figure("fig10_per_sensor.png", "Error on each hidden sensor (one sensor hidden), sorted by the pseudo-inverse error.", 16)
para(f"Recoverability differs strongly between sensors. The easiest are {', '.join(easy)} (pseudo-inverse error {f3(pin[easy[0]])} to {f3(pin[easy[-1]])}); the hardest are {', '.join(hard)} ({f3(pin[hard[0]])} to {f3(pin[hard[-1]])}). "
     f"The nearest signature is better for {len(near_wins)} of 14 sensors and the pseudo-inverse memory for {len(pinv_wins)} ({', '.join(pinv_wins)}). Because the stored signatures are organized by pump state, "
     "sensors that mostly reflect the pump state are the ones a stored signature can supply.")

doc.add_heading("3.7 Holding out whole operating conditions", 2)
figure("fig11_grouped_split.png", "Ordinary split (light) against a split that holds out whole operating conditions (dark).", 13)
para(f"The grouped split is never easier than the ordinary one: for one hidden sensor the pseudo-inverse error goes from {f3(gr[('pseudo_inverse', 1)][0])} to {f3(gr[('pseudo_inverse', 1)][1])}, the nearest signature from "
     f"{f3(gr[('nearest_prototype', 1)][0])} to {f3(gr[('nearest_prototype', 1)][1])}, the mask-aware ridge from {f3(gr[('masked_ridge', 1)][0])} to {f3(gr[('masked_ridge', 1)][1])}. The ranking is the same, but the gap between the "
     f"pseudo-inverse and the nearest signature is less consistent across seeds ({pg['wins']} of {R.SEEDS} seeds favour the pseudo-inverse memory). The effect is moderate, so our random-split results are not an artifact of near-duplicate cycles, "
     "although we cannot exclude that other operating regimes behave differently.")

doc.add_heading("3.8 A failure, explained", 2)
figure("fig12_failure_case.png", "The test cycle and sensor where the nearest signature beats the pseudo-inverse memory by the most.", 10.5)
para(f"In the worst case (sensor {FAIL['sensor']}) the pseudo-inverse memory returns {FAIL['pseudo_inverse'][1]:.1f} for a standard deviation whose true value is {FAIL['clean'][1]:.1f}; its error is {f3(FAIL['rmse_pinv'])} while the nearest signature is "
     f"off by only {f3(FAIL['rmse_nearest'])}. The memory is a projection onto {q0} nearly parallel keys. A likely reason is that a small change in the observed part of the cue is amplified along the weakly determined directions "
     f"(the condition number is large), but we did not isolate the mechanism. Over all cycles and single-sensor faults the nearest signature has the smaller error {R.FAIL['nearest_beats_pinv_share']:.0%} of the time. "
     "A fixed memory is not a guarantee: it recalls stored keys well and still amplifies noise in a cue that is not a stored key.")
figure("fig4_gram_matrix.png", "A^T A for the stored keys of seed 0: large off-diagonal entries are the cross-talk.", 7)

# ---------------------------------------------------------------------------------------------------------------- discussion
doc.add_heading("4. Discussion", 1)
bullet("The course theory predicts what we see. Non-orthogonal keys give the correlation memory a large cross-talk term, and with keys this similar it is useless. The pseudo-inverse fixes exact recall of stored keys, and depends only on the span of the keys.")
bullet("Exact recall of stored keys is not the same as good repair of a damaged cue. The pseudo-inverse memory is the best fixed matrix for the whole signature, but a hidden sensor is better supplied by a stored signature, and a method that knows the mask does better than both.")
bullet("The honest outcome for the chapter's methods is therefore mixed: they are far better than the correlation memory and than doing nothing, but a one-line baseline is competitive. We report this instead of searching for a setting in which the memory wins.")
bullet("The memory's capacity is limited by the dimension p, and by conditioning long before that: more stored patterns increased the error.")

doc.add_heading("5. Limitations", 1)
for t_ in ["Faults are simulated on clean cycles of one laboratory rig; real sensor failures (drift, stuck values, partial outages) may behave differently.",
           "Features are cycle means and standard deviations. We did not perturb the raw 100 Hz samples before feature extraction.",
           "The stored signatures are k-means centroids, not stored real cycles, and the centroids of one pump state are nearly parallel. A different choice of signatures could change the ranking.",
           f"With {R.SEEDS} seeds, the paired comparisons describe consistency of the sign, not a significance test.",
           "A hidden sensor removes both its mean and its standard deviation; hiding only one of them is a different, easier problem.",
           "The Chapter 2 slides were not available: our verified course exercise comes from the professor's exam. The slide numbers quoted in the text are from the project plan and should be checked against the PDF.",
           "This is sensor-validation research. It does not show deployment reliability and it is not a controller."]:
    bullet(t_)

doc.add_heading("6. Reproducibility", 1)
para(f"Code, configuration (hash {R.RES['config_hash']}), the results files and the tests are in the project folder. One command regenerates every number and figure (python -I run_all.py), in a single thread so that a rerun gives "
     f"identical numbers. Versions: Python {R.RES['versions']['python']}, NumPy {R.RES['versions']['numpy']}, pandas {R.RES['versions']['pandas']}. 32 tests check the mathematics, the absence of leakage "
     "(the stored memory is unchanged when test or validation cycles are altered), the fairness of the corruption and determinism. Data: UCI dataset 447, zip SHA-256 24128aad2ee4…bc69079af1f2.")

doc.add_heading("7. Authors, contributions and use of AI assistance", 1)
para("[Complete before submission: names and who did what. Both authors should be able to explain B Aᵀ, B A⁺, why the stored keys are unit length, what the rank condition means, how the missing sensors were simulated, "
     "and why the nearest-signature baseline is competitive.]", italic=True)
para("[Complete according to your course rules: if an AI assistant helped write code or text, state it here.]", italic=True)

doc.add_heading("References", 1)
for ref in ["H. Y. Kanaan, Artificial Intelligence Based Control Systems, Part II: Neural Networks, Chapter 2, Single-Layer Networks (course slides). Exercise used: final exam, autumn 2021, Exercice 4.",
            "N. Helwig, E. Pignanelli, A. Schütze et al., Condition monitoring of hydraulic systems, UCI Machine Learning Repository, dataset 447. https://archive.ics.uci.edu/dataset/447",
            "N. Helwig, E. Pignanelli, A. Schütze (2015), sensor-fault compensation on the same test rig (context only; a different method), AMA proceedings, https://www.ama-science.org/proceedings/details/2077",
            "NumPy documentation, numpy.linalg.pinv. https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html"]:
    bullet(ref)

SAFE = {"ₖ": "_k", "ⱼ": "_j", "₀": "_0"}        # rare subscript letters that Calibri may lack: plain text is safer than a missing-glyph box


def _clean_runs(paragraphs):
    for p in paragraphs:
        for r in p.runs:
            for a, b in SAFE.items():
                if a in r.text:
                    r.text = r.text.replace(a, b)


_clean_runs(doc.paragraphs)
for t_ in doc.tables:
    for row in t_.rows:
        for c_ in row.cells:
            _clean_runs(c_.paragraphs)

out = HERE / "report.docx"
doc.save(out)
print("wrote", out, "| figures", fig_no[0], "| tables", tab_no[0])
