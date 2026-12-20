"""Builds report/report_extended.docx (the long technical write-up, every sweep) from the results files. Run: python -I report/build_report_extended.py

The submission report is report/build_report.py (eight IEEE-style pages); this extended version keeps the detail that does not fit there.

Every number is read from results/; each qualitative claim is asserted against the data first (see resultdata.check). Names, date, contributions and the AI statement come from
project_meta.json and are never invented: while a field is empty the report keeps a visible placeholder and this script prints NOT FINAL."""
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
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
TITLE = "Associative Memory for Recovering Missing Hydraulic Sensor Readings, and Flagging Cues It Does Not Recognise"
cp = doc.core_properties                                   # document properties: no library defaults, no 2013 dates
cp.title, cp.subject, cp.author, cp.last_modified_by = TITLE, "Memory neural networks (linear associative memories), AI Based Control Systems", (R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else ""), ""
cp.created = cp.modified = dt.datetime.now()
cp.comments, cp.keywords = "Built by report/build_report.py from results/", "associative memory, pseudo-inverse, sensor recovery, hydraulic test rig"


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
    trPr = t.rows[0]._tr.get_or_add_trPr()                  # the header row repeats if the table continues on the next page
    hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true"); trPr.append(hdr)
    for row in rows:
        r_ = t.add_row()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); r_._tr.get_or_add_trPr().append(cs)   # a row is never cut by a page break
        for i, v in enumerate(row):
            r_.cells[i].text = ""
            run = r_.cells[i].paragraphs[0].add_run(str(v))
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
    doc.paragraphs[-1].paragraph_format.keep_with_next = True      # a figure stays with its caption
    cap = doc.add_paragraph()
    r = cap.add_run(f"Figure {fig_no[0]}. {caption}")
    r.italic, r.font.size = True, Pt(9.5)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)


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

# ---------------------------------------------------------------------------------------------------------------- title
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run(TITLE)
r.bold, r.font.size, r.font.color.rgb = True, Pt(19), RGBColor(0x1F, 0x3A, 0x5F)
para("Linear associative memories (Neural Networks, Chapter 2) tested on a measured hydraulic test rig, as a module for a proposed supervisory system", italic=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
para(f"{R.AUTHORS}  |  {R.COURSE}  |  {R.DATE}", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)

# ---------------------------------------------------------------------------------------------------------------- summary
doc.add_heading("Summary", 1)
para(f"The question. Can stored hydraulic sensor patterns recover a known missing sensor on held-out measured cycles, and can the same memory flag a cue it does not recognise before it offers its estimate to a proposed "
     f"supervisory system? We store {q0} signatures of a hydraulic test rig (2,205 measured 60-second cycles, UCI dataset 447), hide one or two sensors in held-out cycles, and reconstruct them with the linear associative memories of "
     f"Chapter 2 and with simple baselines. The missing and noisy readings are simulated; the dataset has none. Everything is repeated over {R.SEEDS} random splits and {R.SEEDS} splits that hold out whole operating conditions, and all methods "
     f"and the gate see exactly the same cues. This is an offline evaluation of one module, not a tested real-time controller.")
rich([("What we found. ", "b"), (f"(1) The correlation memory B Aᵀ fails: its error on the hidden sensors is {f3(m1['correlation'])} in standardized units, worse than filling in the training mean "
      f"({f3(m1['zero_fill'])}). This is the cross-talk of the theory: our stored keys are far from orthogonal (mean cosine {f3(R.F0['mean_abs_similarity'])}, largest {f3(R.F0['max_abs_similarity'])}). "
      f"(2) The pseudo-inverse memory B A⁺ repairs this ({f3(m1['pseudo_inverse'])}), but copying the nearest stored signature is better ({f3(m1['nearest_prototype'])}, in all {R.SEEDS} seeds); error correction gives {f3(m1['error_correction'])}. "
      f"Our own mask-aware ridge recall, which uses the knowledge of which sensor is missing, is best ({f3(m1['masked_ridge'])}). "
      f"(3) Checking the numerics changed a statement of the theory: the {q0} stored keys are linearly dependent by construction (numerical rank {R.F0['numerical_rank']}, although numpy reports {R.F0['rank_A']}), "
      f"so the independence condition of the pseudo-inverse formula does not hold, and the plain computed pseudo-inverse keeps one rounding-level direction (Section 3.9). "
      f"(4) The same stored patterns give a usable but modest gate. The score is the distance between the observed part of the cue and the nearest stored pattern; the threshold is chosen on validation cycles only. "
      f"On held-out cycles with one hidden sensor it accepts {pct(G('random', GP, 'accepted_frac'))} of the cases, and the pseudo-inverse error is {f3(G('random', GP, 'rmse_acc'))} on accepted and {f3(G('random', GP, 'rmse_flag'))} on flagged cases, "
      f"against {f3(G('random', GP, 'rmse_all'))} for all cases and {f3(G('random', GP, 'rmse_random_acc'))} for a random subset of the same size. Accepted cases have the lower error in every seed, for both split types and for all four estimators. "
      f"But the score ranks individual cases weakly (rank correlation {G('random', GP, 'spearman'):.2f}), {pct(G('random', GP, 'bad_rate_acc'), 1)} of accepted pseudo-inverse estimates still have an error above 1, "
      f"and for PS4 accepted and flagged errors are almost the same ({f3(sens.loc['PS4', 'rmse_acc'])} against {f3(sens.loc['PS4', 'rmse_flag'])}). The single PS4 failure case is flagged (Section 3.10). "
      f"(5) Replacing the nine centroids by the nearest nine real training cycles removes the dependence (rank {FR[0]['numerical_rank']}, condition number {min(f['cond_A'] for f in FR):.0f} to {max(f['cond_A'] for f in FR):.0f} instead of about 5e13) "
      f"but does not improve recovery: the pseudo-inverse error is {f3(KD[('random', 'pseudo_inverse')][1])} against {f3(KD[('random', 'pseudo_inverse')][0])}, and the gate behaves the same way (Section 3.11).", "")])
para("These are exploratory results on one laboratory rig with simulated faults and on test cohorts that earlier experiments had already used. They do not show deployment reliability, an accepted estimate is not certified control feedback, and nothing here is a controller.", italic=True)

doc.add_heading("System boundary", 2)
para("What is evaluated: measured 60-second cycles are reduced to 28 features; a known set of sensors is declared missing (simulated); the associative memory estimates the hidden features from the observed ones; the gate compares the observed "
     "cue with the stored patterns and either accepts the estimate or flags it. What is not evaluated: the supervisory system that would consume the estimate, any actuator command, plant model or real-time loop. The dataset provides measured "
     "cycles and condition labels but no controller commands, so the arrow to the supervisor is an interface proposal, not a result.")
figure("fig14_architecture.png", "System boundary. Blue: evaluated here, offline, on measured cycles with simulated outages. Grey, dashed: the proposed supervisory system, which is not built and not tested.", 16)

# ---------------------------------------------------------------------------------------------------------------- 1 theory
doc.add_heading("1. The course mathematics", 1)
para("Notation follows the chapter. A linear associative memory stores q pairs (aₖ, bₖ). The keys are the columns of A (p × q), the responses the columns of B (m × q), and the memory is a matrix M (m × p) "
     "applied in one linear step. In auto-association the response is the key itself, B = A, and a damaged cue a′ is repaired by M a′. In our experiment p = m = 28 features and q = 9 stored keys.")
eq("b = M a          M_corr = B Aᵀ          M_pinv = B A⁺          M ← M + η (bₖ − M aₖ) aₖᵀ,  0 < η")
bullet("Correlation memory. For unit-length stored keys, M_corr aⱼ = bⱼ + vⱼ with cross-talk vⱼ = Σₖ≠ⱼ bₖ (aₖᵀ aⱼ). Orthonormal keys make the cross-talk zero and the recall exact (Chapter 2, slides 8-9). Orthogonality is sufficient, "
       "not necessary: in general hetero-association the responses bₖ could cancel the cross-talk even for non-orthogonal keys. For our auto-association B = A, the cross-talk of key j is the sum of the other keys weighted by their similarity to key j, so it cannot vanish for similar keys.")
bullet("Pseudo-inverse memory (slide 14). With independent keys, A⁺ = (AᵀA)⁻¹Aᵀ (this inverse-of-the-Gram formula needs independent columns) and M_pinv A = B. More generally B A⁺ A = B holds whenever B annihilates the null space of A, and the "
       "auto-association B = A always satisfies this, at any rank: M = A A⁺ is then exactly the orthogonal projector onto the span of the keys. Slide 14 also states that, in auto-association, the pseudo-inverse memory has a greater immunity to noise "
       "than the correlation memory (citing Cherkasoy 1991 and Kohonen 1988); we treat that as a claim of the course to test, not as a guarantee. In code we use numpy.linalg.pinv (a singular-value computation). "
       "Our stored keys are dependent, so the independence condition does not hold for them, although the projector statement does (Section 3.9).")
bullet("Error correction (slides 11-12). Start from M = 0 and visit the pairs in a fixed order, applying the update above, until the error is negligible. For one pair with a key of squared length ‖aₖ‖² the update multiplies that pair's residual "
       "by 1 − η‖aₖ‖²: with a unit key and η = 1 the pair becomes exact in one step, with η = 0.5 the error halves, and a rate with η‖aₖ‖² = 2 only flips the sign of the residual without shrinking it (above 2 it grows), so the code refuses η‖aₖ‖² ≥ 2 (verified numerically).")
bullet("Gram-Schmidt (slide 10). For independent keys, orthogonalizing gives Q with Q Qᵀ = A A⁺, so the orthogonalized memory is the same projector as the pseudo-inverse one, not a separate model. This needs a basis of the actual span: the QR we use is "
       "unpivoted, and for dependent keys (our case) it would not provide one, so we use it only for the independent toy example.")
bullet("Our extensions. The mask-aware ridge recall (Section 2), the truncated pseudo-inverse (Section 3.9) and the accept/flag gate (Section 3.10) are NOT in Chapter 2; they are labelled as ours wherever they appear.")
doc.add_heading("Verified course examples", 2)
h = R.VER["hand_example"]
para(f"Example 1 (hand-checkable). Two unit keys a₁ = (1, 0, 0) and a₂ = (0.6, 0.8, 0) with b₁ = (1, 0) and b₂ = (0, 1). Then B Aᵀ a₁ = ({h['corr_recall_a1'][0]:.1f}, {h['corr_recall_a1'][1]:.1f}): the extra 0.6 is cross-talk, "
     f"because a₁ᵀ a₂ = 0.6. The pseudo-inverse memory gives ({h['pinv_recall_a1'][0]:.0f}, {h['pinv_recall_a1'][1]:.0f}), the exact stored response.")
figure("fig1_theory_example.png", "The hand example: two non-orthogonal unit keys and what each memory returns for the first key.", 14)
rb = e3["response_to_noisy_a3"]
para(f"Example 2 (Chapter 2, slides 17-18: Exercise 3 and its printed solution). Three unit keys of dimension 4 are associated with three responses of dimension 3; the correlation memory M̂ = B Aᵀ (3 × 4) is applied "
     f"to the noisy key a₃′ = (1/2, 1/6, 2/3, −1/2). Our code reproduces every entry of the matrix printed on slide 18 (to its three decimals) and gives M̂ a₃′ = ({rb[0]:.4f}, {rb[1]:.4f}, {rb[2]:.4f}); the slide prints (0.8945, 0.1383, 0.2298). "
     f"The first component differs in the fourth decimal because the slide multiplies its already rounded matrix (that product is {e3['response_from_rounded_slide_M'][0]:.4f}); with unrounded entries it is {rb[0]:.4f}.")
para(f"What the two printed norms measure. The slide prints ‖b₃′ − b₃‖ = {e3['output_error']:.3f} and ‖a₃′ − a₃‖ = {e3['input_error']:.3f}, a ratio of {e3['total_to_input_ratio']:.1f}. The first number is the TOTAL recall error of the noisy key, and it has two parts: "
     f"b₃′ − b₃ = (M̂ a₃ − b₃) + M̂ (a₃′ − a₃). The first part, ‖M̂ a₃ − b₃‖ = {e3['clean_recall_error']:.3f}, is the cross-talk that already exists when the key is recalled WITHOUT any noise, because the keys are not orthogonal. "
     f"Only the second part, ‖M̂ (a₃′ − a₃)‖ = {e3['perturbation_only_output']:.3f}, is caused by the noise; it is {e3['perturbation_gain']:.2f} times the input perturbation (no linear map can enlarge a perturbation by more than its largest singular value, "
     f"{e3['max_gain_of_M']:.2f} for this M̂). So the correct reading is: the noisy key is recalled with an error {e3['total_to_input_ratio']:.1f} times the size of the perturbation, mostly because of cross-talk that is present without noise; "
     "the noise itself is enlarged only slightly. We therefore do not say that the noise is amplified more than tenfold.")
figure("fig2_chapter2_exercise3.png", "Chapter 2, Exercise 3. Left and middle: the correlation memory and the Gram matrix of its keys. Right: the printed total error splits into cross-talk already present without noise and the effect of the noise.", 15.5)
if not R.PDF_CHECKED:
    para("[Chapter 2 exercise values: to be completed. The inputs and printed solution above are our transcription of slides 17-18; compare them with the original course PDF and the course citation before submission.]", italic=True)
r1 = e1["response"]
para(f"Example 3 (Chapter 2, slide 15: Exercise 1; our computation). Three independent keys of dimension 3 (det A = 5) with responses of dimension 4. The PDF prints no solution for this exercise, so the pseudo-inverse memory below is "
     f"OUR result (exact fractions, equal to NumPy; it recalls B exactly) and must be re-derived by hand before it is presented as the course's answer. The response to the near-key a = (−0.2, −2.9, 1.1) is "
     f"({r1[0]:.2f}, {r1[1]:.2f}, {r1[2]:.2f}, {r1[3]:.2f}), at distance {e1['distance_to_b3']:.3f} from b₃ = (2, 0, 0, −3), while a is at distance {e1['input_distance_to_a3']:.3f} from a₃: for this perturbation the memory returns a response near b₃ whose error is larger than the input error.")
table([[x for x in r] for r in e1["M_exact_fractions"]], ["col 1", "col 2", "col 3"], "Exercise 1 (our computation): M̃ = B A⁺ = B A⁻¹ (4 × 3), exact fractions.", [3, 3, 3], 10)
e = R.VER["exam_2021_exercise_4"]
para("Supplemental example (not from the Chapter 2 slides, and its keys are not unit length). Exercice 4 of the autumn 2021 final exam gives three keys a₁ = (0,1,0,0), a₂ = (0,0,1,1), a₃ = (1,0,1,0) and responses b₁ = (−1,0,1), b₂ = (0,1,−1), b₃ = (1,−1,1), "
     "and asks for the correlation memory M₁ and the pseudo-inverse memory M₂. We solved it by hand and in code (exact fractions agree with NumPy):")
table([[f"{r[0]:g}", f"{r[1]:g}", f"{r[2]:g}", f"{r[3]:g}"] for r in e["M1_correlation"]], ["col 1", "col 2", "col 3", "col 4"], "M₁ = B Aᵀ (correlation memory), exact.", [3, 3, 3, 3], 10)
table([[x for x in r] for r in e["M2_exact_fractions"]], ["col 1", "col 2", "col 3", "col 4"], "M₂ = B A⁺ (pseudo-inverse memory), exact fractions.", [3, 3, 3, 3], 10)
para("The keys are independent (rank 3), so M₂ A = B exactly. M₁ does not recall the stored responses: the keys are not unit length and a₂ᵀ a₃ = 1, so for instance M₁ a₂ = 2 b₂ + b₃ = (1, 1, −1) instead of b₂.")

# ---------------------------------------------------------------------------------------------------------------- 2 data and protocol
doc.add_heading("2. Data and experimental protocol", 1)
c = R.RES["counts_by_pump"]
para(f"Data. We use the UCI dataset Condition monitoring of hydraulic systems (donated from the work of Helwig, Pignanelli and Schütze; 2,205 laboratory cycles of 60 s). Every cycle is one row in each sensor file, annotated with the condition of "
     f"four components. We use the 14 physical sensors (6 pressures, motor power, 2 flows, 4 temperatures, vibration); the virtual channels CE, CP and SE are excluded. Each cycle becomes 28 features: the mean and the "
     f"standard deviation of each sensor. All rows align with the profile file and there are no missing values. The pump-leakage states have {R.RES['dataset']['pump_counts']['0']}, "
     f"{R.RES['dataset']['pump_counts']['1']} and {R.RES['dataset']['pump_counts']['2']} cycles.")
figure("fig3_data_overview.png", "Descriptive only: this figure uses all 2,205 cycles (it is not part of any train/validation/test step, and no setting was chosen from it). The 28 features are strongly correlated and organized by pump state.", 16)
para("Simulated faults. The dataset has no failed sensors. In held-out clean cycles we hide a sensor by removing both its mean and its standard deviation; the fixed-matrix methods receive 0 there (the training mean "
     "after standardization). For noisy cues we add Gaussian noise to the observed standardized features (a feature-level perturbation, not noise on the raw samples). The clean vector is the scoring target only.")
doc.add_heading("Design that prevents leakage", 3)
bullet(f"Cycles are split into train, validation and test before anything is fitted (60/20/20, stratified by pump state; seed 0 gives {R.F0['counts']['train']}/{R.F0['counts']['val']}/{R.F0['counts']['test']} cycles). The scaler and the stored signatures use training cycles only.")
bullet(f"Stored signatures: for each pump state, k-means centroids of the standardized training cycles ({K} per state, q = {q0} in all). The columns of A are these centroids scaled to unit length, and B = A. "
       f"These keys are NOT linearly independent. The scaler is fitted on the training cycles, so the cycle-weighted mean of the training set is 0, and each centroid is the mean of its cluster; if every centroid equals the mean of its final "
       f"members, then Σⱼ nⱼ Pⱼ = 0, where nⱼ is the cluster size and Pⱼ the unnormalized centroid. For the unit-length keys Aⱼ = Pⱼ/‖Pⱼ‖ the same relation reads Σⱼ nⱼ‖Pⱼ‖ Aⱼ = 0, so the weights are nⱼ‖Pⱼ‖, not nⱼ. "
       f"The k-means stopping tolerance makes this hold only approximately; we measured the relative residual directly: {R.F0['dependence_residual']:.0e} for seed 0 and below {max(f['dependence_residual'] for f in ALL):.0e} in all {len(ALL)} primary runs. "
       f"The numerical rank of A is therefore {R.F0['numerical_rank']}, not {q0}. The near-null direction also inflates the full condition number ({R.F0['cond_A']:.1e} for seed 0), which in floating point is set by rounding and is not a property of the data; "
       f"the rank-{R.F0['numerical_rank']} spectrum decides how fast error correction converges on the genuine span. One of the nine clusters of seed 0 contains a single cycle ({R.F0['singleton_clusters']} such cluster).")
bullet(f"Three different cutoffs appear in this report, all relative to the largest singular value σ₁: numpy.linalg.pinv with no argument sets singular values ≤ {R.F0['pinv_rcond']:.0e} σ₁ to zero (its documented default in NumPy 2.x); "
       f"numpy.linalg.matrix_rank uses max(p, q)·ε = {R.F0['matrix_rank_rtol']:.1e}; and our own diagnostic tolerance, {R.F0['diagnostic_rtol']:.0e}, defines the 'rank-{R.F0['numerical_rank']}' memory. For seed 0 the smallest singular value is "
       f"{R.F0['sigma_rel'][-1]:.1e} σ₁: {R.F0['sigma_min_over_pinv_rcond']:.0f} times above the pinv cutoff and {R.F0['sigma_min_over_matrix_rank_rtol']:.1f} times above the matrix_rank cutoff, so both keep it and report rank {q0}, while it lies far below our 1e-10 tolerance.")
bullet("Baselines: zero fill (the training mean); the nearest stored signature, chosen on the observed coordinates only, whose full vector is returned.")
bullet("Methods from the chapter: correlation B Aᵀ, pseudo-inverse B A⁺ (numpy.linalg.pinv), and error correction (η = 0.5, cyclic order, from M = 0, at most 2000 epochs). Our extension, labelled as ours: mask-aware ridge recall "
       f"c = (A_oᵀ A_o + λI)⁻¹ A_oᵀ x_o, reconstruction A c, with λ chosen on validation cycles only, every candidate scored on the same noisy cues and masks (λ = {R.RES['lambda_seed0']:g} for seed 0; the selected value is {', '.join(f'{x:g}' for x in sorted({f['lambda'] for f in ALL}))} across all runs). "
       "Two further additions of ours, the truncated pseudo-inverse and the accept/flag gate, are described in Sections 3.9 and 3.10.")
bullet("Metrics, in standardized units: RMSE and MAE on the hidden features (only when something is hidden) and RMSE on the whole 28-feature vector. All methods see exactly the same corrupted cues.")
bullet(f"Everything is repeated over {R.SEEDS} seeds (different split, centroids and noise). The configuration is fixed in config.json (hash {R.RES['config_hash']}). This is a documented, reproducible protocol, not a pre-registration: "
       "we have no dated record showing that the main settings (q, η, the noise levels) were chosen before the test cycles were first looked at. Within one seed and split type, every sweep reuses the same test cohort, and the failure case is picked "
       f"from test outcomes, so those sweeps are descriptive. Test cohorts differ between seeds (two ordinary splits share 79 to 101 of their {R.F0['counts']['test']} test cycles) and between ordinary and grouped splits. "
       "Data-dependent settings (λ, the truncation rank, the accept/flag threshold) are chosen on validation cycles only.")
doc.add_heading("Stress test: holding out whole operating conditions", 3)
para(f"An ordinary random cycle split can put cycles of the same operating condition in training and test. We also ran a grouped split in which an entire condition (cooler, valve, pump, accumulator) is held out; "
     f"every pump state still occurs in all three parts. The grouped test cohorts have {', '.join(str(x) for x in GSIZES)} cycles in the five seeds, against {R.F0['counts']['test']} for the ordinary splits, so the two comparisons are made on different cohorts of different size.")

# ---------------------------------------------------------------------------------------------------------------- 3 results
doc.add_heading("3. Results", 1)
doc.add_heading("3.1 Recovering hidden sensors", 2)
table([[NAME[m], pm("main", m, "masked_rmse", k=1), pm("main", m, "masked_rmse", k=2), pm("main", m, "full_rmse", k=0), pm("main", m, "full_rmse", k=2)] for m in R.METHODS],
      ["Method", "hidden features, 1 sensor hidden", "hidden features, 2 sensors hidden", "whole vector, nothing hidden", "whole vector, 2 hidden"],
      f"Test error in standardized units, mean ± standard deviation across {R.SEEDS} seeds (lower is better). For scale: filling every hidden feature with the training mean scores {f3(m1['zero_fill'])} on the test cycles (a value of 1 is only an approximate scale reference).", [4.6, 3.1, 3.1, 3.0, 2.8], 8.5)
figure("fig5_main_results.png", "Main result on the test cycles. Left: error on the hidden sensors. Right: error on the whole signature.", 16)
para(f"Four points stand out. First, the correlation memory is worse than not repairing anything: {f3(m1['correlation'])} against {f3(m1['zero_fill'])} for zero fill. Its recall of the stored keys is also poor "
     f"(Frobenius error {R.F0['stored_key_recall_error']['correlation']:.2f} for seed 0, against {R.F0['stored_key_recall_error']['pseudo_inverse']:.5f} for the computed pseudo-inverse memory): with keys this similar, the cross-talk dominates. "
     f"The chapter's identity M_pinv A = B holds exactly in exact arithmetic; the computed residual is not zero ({R.F0['stored_key_recall_error']['pseudo_inverse']:.1e}, and it changes in the 4th digit with the library version) "
     f"because the plain pseudo-inverse keeps the rounding-level direction of Section 3.9; with only the {R.F0['numerical_rank']} genuine directions it is {R.F0['stored_key_recall_error']['pseudo_inverse_numerical_rank']:.0e}. "
     f"Second, both course memories that handle similarity (pseudo-inverse and error correction) cut the error of zero fill by {1 - m1['pseudo_inverse'] / m1['zero_fill']:.0%} and {1 - m1['error_correction'] / m1['zero_fill']:.0%}, but the simple nearest-signature baseline is better on the hidden sensors: "
     f"{f3(m1['nearest_prototype'])} against {f3(m1['pseudo_inverse'])} for the pseudo-inverse memory, a gap of {f3(p_pn1['diff'])} that has the same sign in {R.SEEDS - p_pn1['wins']} of {R.SEEDS} seeds. "
     f"Third, whole-vector errors need care. With nothing hidden and no noise, the best method is to do nothing: copying the clean cue scores {f3(f0['zero_fill'])}, and the memories score {f3(f0['pseudo_inverse'])} (pseudo-inverse) and {f3(f0['nearest_prototype'])} (nearest signature) only because they replace the clean cue "
     f"by a projection or by a stored pattern. With two hidden sensors the whole-vector errors are {f3(f2['error_correction'])} (error correction), {f3(f2['zero_fill'])} (zero fill) and {f3(f2['pseudo_inverse'])} (plain pseudo-inverse): essentially the same, so in this setting the memories do not repair the whole signature better than zero fill; "
     f"they recover hidden coordinates only slightly better than it does through the whole vector. Fourth, error correction is slightly but consistently better than the plain pseudo-inverse on hidden sensors ({f3(m1['error_correction'])} against {f3(m1['pseudo_inverse'])}, better in {p_ep1['wins']} of {R.SEEDS} seeds). "
     f"Sections 3.5 and 3.9 explain this difference without any regularization argument: error correction started from M = 0 never creates the rounding-level direction that the plain pseudo-inverse contains, and the pseudo-inverse with that direction "
     f"removed has almost the same error ({f3(rank8_k1)}). We report the difference as an observation, not as a promised improvement.")
table([[f"{NAME[a]}  vs  {NAME[b]}", f"{paired(e_, k_, 0.0, m_, a, b)['diff']:+.3f}", f"{paired(e_, k_, 0.0, m_, a, b)['std']:.3f}", f"{paired(e_, k_, 0.0, m_, a, b)['wins']} of {R.SEEDS}"]
       for (a, b, e_, k_, m_) in [("pseudo_inverse", "nearest_prototype", "main", 1, "masked_rmse"), ("error_correction", "pseudo_inverse", "main", 1, "masked_rmse"),
                                  ("masked_ridge", "nearest_prototype", "main", 1, "masked_rmse"), ("masked_ridge", "pseudo_inverse", "main", 1, "masked_rmse"),
                                  ("pseudo_inverse", "nearest_prototype", "main", 0, "full_rmse"), ("pseudo_inverse", "correlation", "main", 1, "masked_rmse")]],
      ["A  vs  B", "mean difference (A − B)", "std across seeds", "seeds where A is better"],
      "Paired per-seed differences (negative: A has the smaller error). All rows use the hidden-feature error with one sensor hidden except row 5, which is the whole-vector error with nothing hidden (where copying the clean cue would score 0). Five seeds describe the consistency of the sign, not significance.", [8.2, 3.2, 2.6, 3.0], 8.5)
para(f"Our mask-aware extension has the lowest hidden-sensor error of the tested methods ({f3(m1['masked_ridge'])}), lower than the nearest signature by {f3(-p_rn1['diff'])} and than the pseudo-inverse memory by {f3(-p_rp1['diff'])}, in all {R.SEEDS} seeds. "
     "A plausible reason is that a fixed matrix M treats a hidden coordinate as the value 0, which is wrong information, while knowing the mask lets the method ignore those coordinates. It is our extension, not a formula from the chapter, and its advantage here is for this mask and this metric.")

doc.add_heading("3.2 Noisy readings", 2)
table([[f"{s:g}"] + [f3(noise[s][m]) for m in ("zero_fill", "nearest_prototype", "pseudo_inverse", "error_correction", "masked_ridge")] for s in R.CFG["noise_levels"]],
      ["noise σ", "zero fill", "nearest signature", "pseudo-inverse", "error correction", "mask-aware ridge"], "Error on the hidden sensor (one hidden) as noise is added to the observed features. The correlation memory (above 2) is omitted from the table; it is drawn in Figure 6.", [2, 2.6, 3.2, 3, 3, 3.2], 9)
figure("fig6_noise.png", f"Left: one sensor hidden and the others noisy. Right: nothing hidden. At σ = {smax:g} the mask-aware ridge ({f3(noise0[smax]['masked_ridge'])}) and the nearest signature ({f3(noise0[smax]['nearest_prototype'])}) leave the least error, the pseudo-inverse {f3(noise0[smax]['pseudo_inverse'])}. The axes include the correlation memory.", 15.5)
para(f"Noise hurts the pseudo-inverse memory more than the nearest signature: at σ = {smax:g} its error rises from {f3(noise[0.0]['pseudo_inverse'])} to {f3(noise[smax]['pseudo_inverse'])}, while the nearest signature goes from "
     f"{f3(noise[0.0]['nearest_prototype'])} to {f3(noise[smax]['nearest_prototype'])}. With nothing hidden the memory does remove part of the noise (error {f3(noise0[smax]['pseudo_inverse'])} against {f3(noise0[smax]['zero_fill'])} for the noisy cue itself), "
     f"which is in the spirit of the noise-immunity statement of slide 14. But it is not the best denoiser: at σ = {smax:g} the mask-aware ridge ({f3(noise0[smax]['masked_ridge'])}) and the nearest signature ({f3(noise0[smax]['nearest_prototype'])}) are lowest and essentially tied, "
     f"so the nearest signature did not remove the most noise there.")

doc.add_heading("3.3 The number of stored patterns", 2)
table([[str(q), f3(qs_near[q]), f3(qs_corr[q]), f3(qs_pinv[q]), f3(qs_ridge[q])] for q in qs], ["q stored signatures", "nearest signature", "correlation", "pseudo-inverse", "mask-aware ridge"],
      "Error on the hidden sensor (one hidden) as the number of stored signatures grows (p = 28 features).", [3.6, 3.2, 3, 3.2, 3.4], 9)
figure("fig7_capacity.png", "Left: error against q (the axis contains every curve). Right: the mean key similarity (the condition number of A is not plotted: for dependent keys it is set by rounding, see Section 3.9).", 15.5)
para(f"A memory with more patterns is not a better memory here. The pseudo-inverse error falls until about q = {best_q_pinv} ({f3(qs_pinv[best_q_pinv])}) and then rises to {f3(qs_pinv[max(qs)])} at q = {max(qs)}. "
     f"The memory M = A A⁺ is the identity only if rank(A) = p = {R.F0['p']}; our largest q is {max(qs)}, so it never reaches it, but as the span of the stored keys grows the projector keeps more of the zero-filled hidden coordinates, "
     "which moves its output towards the zero-fill baseline. The correlation memory deteriorates steadily "
     f"({f3(qs_corr[9])} at q = 9 and {f3(qs_corr[max(qs)])} at q = {max(qs)}) because the cross-talk adds up. With very few signatures (q = {min(qs)}) every method is poor because three pump-state means cannot describe the variation inside a state.")

doc.add_heading("3.4 Key similarity: a controlled test", 2)
table([[f"{b:g}", f"{x:.2f}", f3(n), f3(cc), f3(p), f3(ec)] for b, x, n, cc, p, ec in zip(blends, sim_x, sim_near, sim_corr, sim_pinv, sim_ec)],
      ["blend t", "mean |cosine|", "nearest signature", "correlation", "pseudo-inverse", "error correction"], "Each stored signature is pulled towards the common mean by a weight t, raising the key similarity on purpose.", [2, 2.6, 3.4, 3, 3.2, 3.2], 9)
figure("fig8_similarity.png", "Controlled key similarity. The ideal pseudo-inverse memory is the same projector at every t; its computed errors stay close but are not identical. The nearest-signature baseline and the correlation memory change.", 11)
para(f"Pulling each signature towards the mean keeps the span of the keys, so in exact arithmetic the pseudo-inverse memory B A⁺ = A A⁺ is the same projector at every t. The computed errors differ slightly (between {f3(min(sim_pinv))} and {f3(max(sim_pinv))}), because the "
     f"numerical rank decisions and the rounding-level direction differ from one blend to the next. The nearest-signature baseline degrades from {f3(sim_near[0])} to {f3(sim_near[-1])} as its prototypes collapse together. "
     f"The correlation memory stays bad at every similarity ({f3(min(sim_corr))} or more). "
     "This is the theory of slides 8-9 and 10 in numbers: cross-talk is a property of how the keys are correlated, while the pseudo-inverse (like Gram-Schmidt) depends on the span only.")

doc.add_heading("3.5 The error-correction rule", 2)
etas = list(ec_h.keys())
figure("fig9_learning_curve.png", "Error correction from M = 0 for three learning rates (seed 0): training error, and distance to the computed pseudo-inverse memory and to the rank-8 projector.", 15)
f_ = curve_final
para(f"Rule (slides 11-12): M ← M + η (aₖ − M aₖ) aₖᵀ, cyclic order, from M = 0; for unit keys it needs 0 < η < 2. We stop when the training error ‖B − MA‖_F is below {TOL:g} or after {MAXE} epochs (seed 0). "
     f"The training error falls for every learning rate, but only η = {etas[2]} reaches the tolerance within the limit (epoch {f_[etas[2]][0]:g}, error {f_[etas[2]][1]:.1e}). "
     f"η = {etas[1]}, the value used in all experiments, stops at the {MAXE}-epoch limit with training error {f_[etas[1]][1]:.1e}, and η = {etas[0]} stops at the limit with {f_[etas[0]][1]:.1e}. "
     f"So the error-correction memory in our tables is an unfinished iterate, not the limit of the rule: its training error is small but not zero.")
para(f"The distance to the computed B A⁺ stays at about {f_[etas[1]][2]:.2f} for every η, which could be mistaken for very slow convergence. It is not: the computed pseudo-inverse contains one extra direction of norm "
     f"{R.F0['pinv_spurious_direction_norm']:.2f}, created by the rounding-level singular value of Section 3.9, and error correction, which only adds multiples of the stored keys, cannot reach it. Measured against the pseudo-inverse "
     f"that keeps only the {R.F0['numerical_rank']} genuine directions, the distance after {MAXE} epochs is {f_[etas[1]][3]:.1e} for η = {etas[1]} and {f_[etas[2]][3]:.0e} for η = {etas[2]}, "
     f"and η = {etas[0]} is still {f_[etas[0]][3]:.2f} away. Hence: error correction does converge to the pseudo-inverse projector on the genuine span (it needs a larger η or more than {MAXE} epochs at η = {etas[1]}), and the "
     "slow part is not caused by the huge condition number, which is set by rounding. We verified the same convergence on a well-conditioned example (Section 1). The practical advantage is that the rule reaches a good mapping without computing a pseudo-inverse.")

doc.add_heading("3.6 Which sensors can be recovered?", 2)
figure("fig10_per_sensor.png", "Error on each hidden sensor (one sensor hidden), sorted by the pseudo-inverse error.", 16)
para(f"Recoverability differs strongly between sensors. The easiest are {', '.join(easy)} (pseudo-inverse error {f3(pin[easy[0]])} to {f3(pin[easy[-1]])}); the hardest are {', '.join(hard)} ({f3(pin[hard[0]])} to {f3(pin[hard[-1]])}). "
     f"The nearest signature is better for {len(near_wins)} of 14 sensors and the pseudo-inverse memory for {len(pinv_wins)} ({', '.join(pinv_wins)}). One hypothesis, which we did not test, is that sensors that mostly reflect the pump state are the ones a stored signature "
     "(organized by pump state) can supply, and sensors driven by other conditions are not.")

doc.add_heading("3.7 Holding out whole operating conditions", 2)
figure("fig11_grouped_split.png", "Ordinary split (light) against a split that holds out whole operating conditions (dark). The cohorts differ in size and content.", 13)
para(f"On average the grouped holdout has the larger error for every method: for one hidden sensor the pseudo-inverse error goes from {f3(gr[('pseudo_inverse', 1)][0])} to {f3(gr[('pseudo_inverse', 1)][1])}, the nearest signature from "
     f"{f3(gr[('nearest_prototype', 1)][0])} to {f3(gr[('nearest_prototype', 1)][1])}, the mask-aware ridge from {f3(gr[('masked_ridge', 1)][0])} to {f3(gr[('masked_ridge', 1)][1])}, zero fill from {f3(gr[('zero_fill', 1)][0])} to {f3(gr[('zero_fill', 1)][1])}. "
     f"But this is a comparison of means over different cohorts, not a seed-by-seed one: the grouped error is the larger in only {gh['pseudo_inverse']} of {R.SEEDS} seeds for the pseudo-inverse, {gh['nearest_prototype']} for the nearest signature and {gh['masked_ridge']} for the mask-aware ridge, "
     f"and in seed 1 every method has a lower one-hidden error on the grouped test cohort than on the ordinary one, because the grouped test sizes ({', '.join(str(x) for x in GSIZES)}) and their conditions differ. "
     f"The mean ordering of the methods is preserved, but the plain pseudo-inverse does not reliably lose to the nearest signature on the grouped cohorts: it has the smaller error in {pg[1]['wins']} of {R.SEEDS} seeds with one hidden sensor (mean difference {pg[1]['diff']:+.3f}, std {pg[1]['std']:.3f}) "
     f"and {pg[2]['wins']} of {R.SEEDS} with two ({pg[2]['diff']:+.3f}, std {pg[2]['std']:.3f}). This is an observed comparison on the same rig; it shows moderate sensitivity to the operating conditions held out, not that the results transfer to other conditions or machines.")

doc.add_heading("3.8 A failure, explained", 2)
figure("fig12_failure_case.png", "The test cycle and sensor where the nearest signature beats the pseudo-inverse memory by the most (seed 0).", 10.5)
para(f"In the worst case (sensor {FAIL['sensor']}, first test cycle of seed 0) the pseudo-inverse memory returns {FAIL['pseudo_inverse'][1]:.1f} for a standard deviation whose true value is {FAIL['clean'][1]:.1f}. Its error on the two hidden "
     f"features is {f3(FAIL['rmse_pinv'])}, the nearest signature's is {f3(FAIL['rmse_nearest'])}, and zero fill's is {f3(FAIL['rmse_zero_fill'])}: on these hidden coordinates the memory is worse than doing nothing. "
     "What the experiment does and does not show:")
bullet(f"It is not an amplification of the overall norm. For B = A the memory M = A A⁺ is an orthogonal projector, so ‖M x‖ ≤ ‖x‖ for every cue x. In this cycle ‖cue‖ = {FAIL['norm_cue']:.1f} and ‖output‖ = {FAIL['norm_pinv_output']:.1f}. "
       "A projector cannot enlarge the norm of a perturbation of a vector that lies in the span of the keys, although individual coordinates can get worse.")
bullet(f"It is not caused by the rounding-level direction of Section 3.9: with that direction removed the error is {f3(FAIL['rmse_pinv_numerical_rank'])}, no better. The data show that removing the ninth direction leaves the PS4 error essentially intact; they do not isolate what causes it.")
bullet(f"The cycle is atypical: its standardized vector has norm {FAIL['norm_clean']:.1f}, against a median of {FAIL['median_norm_test_cycle']:.1f} over the test cycles. The cue (with the hidden sensor set to 0) lies outside the span of the stored keys, "
       "and a projection onto that span can place a hidden coordinate farther from the truth than zero fill did even though the norm does not grow (a two-dimensional example is in the tests). We have not isolated why the hidden PS4 standard deviation comes out at "
       f"{FAIL['pseudo_inverse'][1]:.1f}: we report the observation, not a cause.")
bullet(f"Over all test cycles and single-sensor faults of seed 0 (this is seed 0 only) the nearest signature has the smaller error {R.FAIL['nearest_beats_pinv_share']:.0%} of the time ({R.FAIL['nearest_beats_pinv_numerical_rank_share']:.0%} against the rank-{R.F0['numerical_rank']} pseudo-inverse).")
bullet(f"This failure is also an unfamiliar cue: its distance to the nearest stored pattern is {ps4g['centroid']['score']:.2f}, against a validation threshold of {ps4g['centroid']['threshold']:.2f}, and the gate of Section 3.10 flags it.")
figure("fig4_gram_matrix.png", "AᵀA for the stored keys of seed 0, on a signed colour scale: large positive off-diagonal entries are the cross-talk, and negative cosines (down to the minimum shown in the title) are possible.", 7)

doc.add_heading("3.9 Numerical rank and a singular-value cutoff (our numerical variation)", 2)
para(f"Why look. Section 2 showed that the {q0} stored keys are dependent by construction. The chapter's formula A⁺ = (AᵀA)⁻¹Aᵀ needs independent keys; numpy.linalg.pinv instead uses the singular value decomposition and, called with no argument, sets "
     f"singular values at or below {R.F0['pinv_rcond']:.0e} times the largest to zero. The smallest singular value of A (seed 0) is {R.F0['sigma_rel'][-1]:.1e} times the largest: {R.F0['sigma_min_over_pinv_rcond']:.0f} times above that cutoff, and "
     f"{R.F0['sigma_min_over_matrix_rank_rtol']:.1f} times above the matrix_rank default of {R.F0['matrix_rank_rtol']:.1e}. Both retain it, so the plain pseudo-inverse keeps one direction that carries no information: it is created by rounding. "
     f"Its effect is a spurious extra projection of norm {R.F0['pinv_spurious_direction_norm']:.2f}. The rank-{R.F0['numerical_rank']} results below use our own diagnostic tolerance of {R.F0['diagnostic_rtol']:.0e}.")
figure("fig13_svd_cutoff.png", "Left: singular values of the stored keys A (seed 0) with the three different cutoffs drawn separately. Right: test error of the truncated pseudo-inverse against the number of singular values kept.", 16)
cut_rows = [["plain numpy B A⁺ (chapter baseline, keeps 9)", f3(chap_k1), f3(float(R.CUT[R.CUT.variant == 'chapter_pinv']['test_k2'].mean())), f3(float(R.CUT[R.CUT.variant == 'chapter_pinv']['test_k1_noise0.5'].mean()))]]
for r_ in (8, 6, 5, 4, 3):
    d_ = R.CUT[R.CUT.variant == f"rank_{r_}"]
    cut_rows.append([f"truncated, keep {r_}" + (" (the genuine rank: rounding direction removed)" if r_ == R.F0["numerical_rank"] else ""), f3(float(d_["test_k1"].mean())), f3(float(d_["test_k2"].mean())), f3(float(d_["test_k1_noise0.5"].mean()))])
sel_all = R.CUT[R.CUT.selected]
cut_rows.append([f"truncated, rank chosen on validation (per seed: {', '.join(str(x) for x in sel_ranks)})", f3(float(sel_ps.mean())), f3(float(sel_all['test_k2'].mean())), f3(float(sel_all['test_k1_noise0.5'].mean()))])
cut_rows += [["nearest stored signature", f3(m1["nearest_prototype"]), f3(m2["nearest_prototype"]), f3(noise[0.5]["nearest_prototype"])], ["mask-aware ridge (our extension)", f3(m1["masked_ridge"]), f3(m2["masked_ridge"]), f3(noise[0.5]["masked_ridge"])]]
table(cut_rows, ["Memory", "1 hidden", "2 hidden", "1 hidden, noise σ = 0.5"], f"Test error on the hidden features (standardized units, mean over {R.SEEDS} seeds). The truncated pseudo-inverse keeps only the r largest singular values of A.", [8.6, 2.4, 2.4, 3.4], 8.5)
para(f"What we did. The plain numpy pseudo-inverse stays the chapter baseline in every table. As a small numerical experiment we keep only the r largest singular values of A (r = 8, ..., 2), choosing r per seed on the validation cycles "
     f"with the same noisy cues and masks as for λ; the test errors of every r are shown, so the selection hides nothing. This truncation is our variation, not a formula of Chapter 2.")
para(f"What we found. (1) Removing only the rounding-level direction (keeping {R.F0['numerical_rank']}) lowers the hidden-sensor error from {f3(chap_k1)} to {f3(rank8_k1)}, in {n_r8} of {R.SEEDS} seeds. "
     f"(2) The rank chosen on validation ({', '.join(str(x) for x in sel_ranks)}) gives {f3(float(sel_ps.mean()))} ± {float(sel_ps.std(ddof=1)):.3f}: better than the plain pseudo-inverse in {n_sel_chap} of {R.SEEDS} seeds, better than the nearest "
     f"signature ({f3(m1['nearest_prototype'])}) in {n_sel_near} of {R.SEEDS} seeds, and not as good as the mask-aware ridge ({f3(m1['masked_ridge'])}; the truncation is better in {n_sel_ridge} of {R.SEEDS} seeds). "
     f"(3) Error correction after {MAXE} epochs ({f3(m1['error_correction'])}) is almost the rank-{R.F0['numerical_rank']} pseudo-inverse ({f3(rank8_k1)}), which is why it beat the plain pseudo-inverse in Section 3.1. "
     "(4) Keeping fewer directions than the genuine rank acts like a low-dimensional (principal-direction) projection of the stored signatures and helps further; this is an observation about our data and not a general rule. "
     "(5) The PS4 failure of Section 3.8 does not go away with truncation to the genuine rank. "
     "Limits: the selection used five seeds on one rig; only the hidden-sensor error with simulated faults was studied; the error of the selected truncation has a large spread across seeds.")

# ---- 3.10 the gate
doc.add_heading("3.10 Flagging a cue the memory does not recognise (our accept/flag gate)", 2)
para(f"Idea. A memory can recall its stored patterns exactly and still be asked about a cue that resembles none of them. A supervisory system that consumes the estimate would need to know when to seek another measurement. "
     f"Using the same {q0} stored centroids, the same sensor masks and the same test cases as in Section 3.1, we compute for every cue one number that needs neither the hidden values nor a label: the root-mean-square difference, over the OBSERVED features only, "
     f"between the cue and its nearest stored pattern. A large score means the cue is unlike every stored pattern. The threshold is the {pct(R.CFG['gate']['target_accept_fraction'])} quantile of this score over the validation cycles with one hidden sensor and no noise, "
     "one threshold per seed and split type; it is then applied unchanged to every test condition, and nothing is searched on the test cycles. The score, the threshold rule, the metrics and the success criterion were written down in EXPERIMENT_PLAN.md before the scores existed; "
     "they run on test cohorts that earlier experiments had already used, so the results are exploratory. Cases with a score at or below the threshold are 'accepted', the others 'flagged'. A flag does not reconstruct anything: "
     "the estimate for a flagged case is as wrong as before.")
gate_rows = []
for m in ["pseudo_inverse", "error_correction", "nearest_prototype", "masked_ridge", "zero_fill"]:
    for split in ("random", "grouped"):
        gate_rows.append([NAME[m], "ordinary" if split == "random" else "grouped", pct(G(split, m, "accepted_frac")), f3(G(split, m, "rmse_all")), f"{f3(G(split, m, 'rmse_acc'))} ± {G(split, m, 'rmse_acc', stat='std'):.3f}",
                          f"{f3(G(split, m, 'rmse_flag'))} ± {G(split, m, 'rmse_flag', stat='std'):.3f}", f3(G(split, m, "rmse_random_acc")), f3(G(split, m, "rmse_oracle_acc"))])
table(gate_rows, ["Method", "split", "accepted", "all cases", "accepted cases", "flagged cases", "random subset, same size", "oracle, same size"],
      f"Hidden-feature RMSE (standardized units) with ONE sensor hidden and no noise, test cycles, mean over {R.SEEDS} seeds (± std for the two gate columns). 'Random subset' accepts the same number of cases at random; 'oracle' accepts the cases with the smallest true error "
      "(an unreachable bound). Zero fill is a control: its error does not depend on the cue's similarity to the stored patterns.", [3.6, 1.7, 1.5, 1.5, 2.2, 2.2, 1.9, 1.7], 7.5)
figure("fig15_gate.png", "Left and middle: error of the accepted cases when the cases with the smallest gate score are accepted first (risk-coverage), for the ordinary and the grouped split; dotted: accepting at random; dashed grey: the oracle. Right: accepted (solid) against flagged (hatched) error at the validation-chosen threshold.", 16)
para(f"Result. With the threshold chosen on validation cycles, the gate accepts {pct(G('random', GP, 'accepted_frac'))} of the ordinary test cases and {pct(G('grouped', GP, 'accepted_frac'))} of the grouped ones (the validation target was {pct(R.CFG['gate']['target_accept_fraction'])}). "
     f"For the pseudo-inverse the error is {f3(G('random', GP, 'rmse_acc'))} on accepted cases, {f3(G('random', GP, 'rmse_flag'))} on flagged cases and {f3(G('random', GP, 'rmse_all'))} on all cases; a random subset of the same size would have {f3(G('random', GP, 'rmse_random_acc'))} "
     f"and an oracle {f3(G('random', GP, 'rmse_oracle_acc'))}, so the gate reaches about {gain_vs_oracle:.0%} of the improvement the oracle reaches. The pre-stated criterion is met: the accepted error is below both the flagged error and the random-subset error in every one of the {R.SEEDS} seeds, "
     f"in both split types, with one and with two hidden sensors, for the pseudo-inverse, error correction, the nearest signature and the mask-aware ridge. On the grouped split the pseudo-inverse figures are {f3(G('grouped', GP, 'rmse_acc'))} accepted and {f3(G('grouped', GP, 'rmse_flag'))} flagged.")
tail_rows = []
for m in ("pseudo_inverse", "masked_ridge", "nearest_prototype"):
    for split in ("random", "grouped"):
        tail_rows.append([NAME[m], "ordinary" if split == "random" else "grouped", f3(G(split, m, "p95_acc")), f3(G(split, m, "p95_flag")), pct(G(split, m, "bad_rate_all"), 1), pct(G(split, m, "bad_rate_acc"), 1),
                          pct(G(split, m, "bad_flagged_share")), f"{G(split, m, 'spearman'):.2f}", f"{G(split, m, 'auroc'):.2f}"])
table(tail_rows, ["Method", "split", "95th pct. error, accepted", "95th pct. error, flagged", "cases with error > 1", "... among accepted", "of those cases, flagged", "rank corr. score-error", "AUROC for error > 1"],
      "Tail and detection, one sensor hidden, no noise (mean over 5 seeds). Error is the per-case hidden-feature RMSE; 'error > 1' means worse than one standardized unit. The flagged share of such cases is to be compared with the share of all cases that are flagged (about 18%).", [3.4, 1.6, 1.7, 1.7, 1.6, 1.6, 1.8, 1.6, 1.6], 7.5)
para(f"What the gate does not do. It separates populations on average, but it ranks individual cases weakly: for the plain pseudo-inverse the rank correlation between score and error is {G('random', GP, 'spearman'):.2f} and the AUROC for detecting an error above 1 is {G('random', GP, 'auroc'):.2f} (it is {G('random', 'nearest_prototype', 'auroc'):.2f} for the nearest signature). "
     f"The gate flags {pct(G('random', GP, 'bad_flagged_share'))} of the pseudo-inverse's bad cases while flagging about {pct(1 - G('random', GP, 'accepted_frac'))} of all cases, and {pct(G('random', GP, 'bad_rate_acc'), 1)} of the accepted estimates still have an error above 1 "
     f"({pct(G('random', GP, 'bad_rate_all'), 1)} of all cases). An accepted estimate remains fallible. The results with two hidden sensors are the same in kind (pseudo-inverse {f3(G('random', GP, 'rmse_acc', k=2))} accepted against {f3(G('random', GP, 'rmse_flag', k=2))} flagged).")
para(f"Noisy cues. With noise of σ = 0.5 on the observed features and the same threshold, the gate accepts only {pct(G('random', GP, 'accepted_frac', sigma=0.5), 1)} of the ordinary cases ({pct(G('grouped', GP, 'accepted_frac', sigma=0.5))} of the grouped ones): the score cannot tell a noisy cue from an unfamiliar one, "
     f"and a threshold set without noise flags nearly every noisy cue. Among the cases it accepts the pseudo-inverse error is {f3(G('random', GP, 'rmse_acc', sigma=0.5))} against {f3(G('random', GP, 'rmse_flag', sigma=0.5))} flagged. We did not recalibrate for noise, so we make no claim about a noisy-cue gate.")
doc.add_heading("Which sensors, and the PS4 case", 3)
figure("fig16_gate_sensors.png", "Left: how often the gate accepts, sensor by sensor (dotted: the 80% validation target). Right: pseudo-inverse error of accepted and flagged cases for each hidden sensor, ordinary split, mean over 5 seeds.", 16)
para(f"For every sensor the flagged cases have the larger error (ordinary and grouped splits), and the accepted fraction stays between {pct(sens.accepted_frac.min())} and {pct(sens.accepted_frac.max())}. "
     f"The exception in substance is PS4. Its accepted and flagged errors are close ({f3(sens.loc['PS4', 'rmse_acc'])} against {f3(sens.loc['PS4', 'rmse_flag'])}, the smallest gap of the 14 sensors), and its accepted error is the largest of all sensors "
     f"(the next largest is {f3(sens.rmse_acc.drop('PS4').max())}): for PS4 the gate gives almost no assurance. On the single PS4 failure case of Section 3.8 (seed 0, first test cycle) the gate does work: the score is {ps4g['centroid']['score']:.2f} against a threshold of {ps4g['centroid']['threshold']:.2f}, "
     f"above {pct(ps4g['centroid']['score_percentile_among_test_cases'], 1)} of the test cases, so the estimate is flagged. One flagged failure does not make PS4 estimates trustworthy when they are accepted.")

# ---- 3.11 keys
doc.add_heading("3.11 Does the choice of stored keys matter? Nine real cycles instead of nine centroids", 2)
para("The stored keys of every experiment above are k-means centroids, which are dependent by construction. As one controlled comparison we replace each centroid by the nearest not-yet-used REAL TRAINING cycle of the same pump state "
     "(Euclidean distance in the 28 standardized features, centroids taken in column order), and hold everything else fixed: the same splits and scalers, the same masks and cues, the same methods and baselines, the same η and epoch limit, "
     "λ chosen on validation cycles for each key set, and the same gate rule (80% validation quantile of the distance to the nearest stored pattern, which is now a real cycle). The rule and the metrics were written down before the scores existed (EXPERIMENT_PLAN.md); "
     "the cohorts were already used, so this is exploratory. The numbers below average the ten runs of each key rule (five ordinary and five grouped splits).")


def fm(fs, key, fmt=".3f", fn=np.mean, sub=None):
    vals = [(f[key][sub] if sub else f[key]) for f in fs]
    return format(float(fn(vals)), fmt)


def frange(fs, fn, fmt=".1e"):
    v = [fn(f) for f in fs]
    return f"{min(v):{fmt}} to {max(v):{fmt}}"


struct_rows = [["numerical rank (our 1e-10 tolerance)", f"{FC[0]['numerical_rank']} of {FC[0]['q']} in all 10 runs", f"{FR[0]['numerical_rank']} of {FR[0]['q']} in all 10 runs"],
               ["smallest singular value / largest", frange(FC, lambda f: f["sigma_rel"][-1]), frange(FR, lambda f: f["sigma_rel"][-1], ".3f")],
               ["condition number of A", frange(FC, lambda f: f["cond_A"]) + " (set by rounding)", frange(FR, lambda f: f["cond_A"], ".0f")],
               ["mean |cosine| between different keys", fm(FC, "mean_abs_similarity"), fm(FR, "mean_abs_similarity")],
               ["mean signed cosine", fm(FC, "mean_signed_similarity"), fm(FR, "mean_signed_similarity")],
               ["largest cosine", fm(FC, "max_abs_similarity"), fm(FR, "max_abs_similarity")],
               ["cross-talk: ‖B Aᵀ A − A‖ of the correlation memory", fm(FC, "stored_key_recall_error", ".2f", sub="correlation"), fm(FR, "stored_key_recall_error", ".2f", sub="correlation")],
               ["clean-key recall error ‖B A⁺ A − A‖, plain pinv", frange(FC, lambda f: f["stored_key_recall_error"]["pseudo_inverse"]), frange(FR, lambda f: f["stored_key_recall_error"]["pseudo_inverse"])],
               [f"error-correction training error after {MAXE} epochs", fm(FC, "ec_final_training_error", ".1e"), fm(FR, "ec_final_training_error", ".1e")]]
table(struct_rows, ["Structure of the stored keys (q = 9, p = 28)", "9 centroids", "9 real training cycles"], "How the key choice changes the rank, the similarity and the cross-talk (ten runs per key rule).", [7.2, 4.6, 4.6], 8.5)
km_rows = []
for m in R.METHODS:
    a_, b_, dd, sd, w_ = KD[("random", m)]
    ag, bg, dg, sg, wg = KD[("grouped", m)]
    km_rows.append([NAME[m], f3(a_), f3(b_), f"{dd:+.3f} (better in {w_} of 5)", f"{dg:+.3f} (better in {wg} of 5)"])
table(km_rows, ["Method", "centroid keys (ordinary)", "real-cycle keys (ordinary)", "paired change, ordinary", "paired change, grouped"],
      "Hidden-feature RMSE with one hidden sensor, no noise. Paired change = real-cycle keys minus centroid keys, per seed (negative: the real cycles help). Zero fill does not use the keys.", [3.9, 2.6, 2.7, 3.6, 3.6], 8)
gk_rows = []
for m in ("pseudo_inverse", "masked_ridge", "nearest_prototype"):
    for split in ("random", "grouped"):
        gk_rows.append([NAME[m], "ordinary" if split == "random" else "grouped", f"{pct(G(split, m, 'accepted_frac'))} / {pct(G(split, m, 'accepted_frac', keys='real_cycle'))}",
                        f"{f3(G(split, m, 'rmse_acc'))} / {f3(G(split, m, 'rmse_acc', keys='real_cycle'))}", f"{f3(G(split, m, 'rmse_flag'))} / {f3(G(split, m, 'rmse_flag', keys='real_cycle'))}",
                        f"{G(split, m, 'auroc'):.2f} / {G(split, m, 'auroc', keys='real_cycle'):.2f}"])
table(gk_rows, ["Method", "split", "accepted (centroid / real)", "error, accepted", "error, flagged", "AUROC, error > 1"], "The accept/flag gate with each key set (one hidden sensor, no noise, mean over 5 seeds); in each cell: centroid keys / real-cycle keys.", [3.6, 1.8, 3.2, 3.0, 3.0, 2.6], 8)
figure("fig17_key_choice.png", "Left: singular values of the stored keys (seed 0). Middle: hidden-feature error by method for the two key rules (ordinary split, mean and std over 5 seeds). Right: pseudo-inverse error of accepted and flagged cases for each key rule.", 16)
para(f"Rank. Real cycles remove the dependence that the centroids have by construction: the numerical rank is {FR[0]['numerical_rank']} in every run, the smallest singular value is a genuine {frange(FR, lambda f: f['sigma_rel'][-1], '.3f')} of the largest, "
     f"the condition number falls from about 5e13 to between {min(f['cond_A'] for f in FR):.0f} and {max(f['cond_A'] for f in FR):.0f}, and the chapter's identity B A⁺ A = A holds to machine precision, which now follows from the independence condition of the formula rather than from the projector argument. "
     f"Cross-talk. The keys are somewhat less similar (mean |cosine| {fm(FR, 'mean_abs_similarity')} against {fm(FC, 'mean_abs_similarity')}) and the correlation memory's stored-key error is a little smaller ({fm(FR, 'stored_key_recall_error', '.2f', sub='correlation')} against {fm(FC, 'stored_key_recall_error', '.2f', sub='correlation')}), "
     f"but the largest cosine is still about {fm(FR, 'max_abs_similarity', '.2f')}, so some pairs of keys remain nearly parallel and the correlation memory stays bad ({f3(KD[('random', 'correlation')][1])} against {f3(KD[('random', 'correlation')][0])}). "
     f"Reconstruction. The hidden-feature error of the plain pseudo-inverse hardly changes ({f3(KD[('random', 'pseudo_inverse')][1])} against {f3(KD[('random', 'pseudo_inverse')][0])}; change {KD[('random', 'pseudo_inverse')][2]:+.3f} ± {KD[('random', 'pseudo_inverse')][3]:.3f}), "
     f"and the best method gets worse: the mask-aware ridge goes from {f3(KD[('random', 'masked_ridge')][0])} to {f3(KD[('random', 'masked_ridge')][1])} (worse in all {R.SEEDS} seeds), error correction from {f3(KD[('random', 'error_correction')][0])} to {f3(KD[('random', 'error_correction')][1])}. "
     f"Note what this does not reproduce: removing only the rounding-level direction from the centroid memory gave {f3(rank8_k1)} (Section 3.9), lower than the real-cycle pseudo-inverse. A real cycle is also a noisier representative of a pump state than the mean of its cluster, "
     f"which is a possible reason why the nearest-signature baseline ({f3(KD[('random', 'nearest_prototype')][1])} against {f3(KD[('random', 'nearest_prototype')][0])}) and the ridge do not gain, though we did not test it. "
     f"The gate. With real-cycle keys the gate behaves the same way: it accepts {pct(G('random', GP, 'accepted_frac', keys='real_cycle'))} of the ordinary cases, the pseudo-inverse error is {f3(G('random', GP, 'rmse_acc', keys='real_cycle'))} accepted against {f3(G('random', GP, 'rmse_flag', keys='real_cycle'))} flagged "
     f"(centroids: {f3(G('random', GP, 'rmse_acc'))} and {f3(G('random', GP, 'rmse_flag'))}), the accepted error is below the flagged and random-subset errors in every seed, and the PS4 failure case is flagged again (score {ps4r['score']:.2f}, threshold {ps4r['threshold']:.2f}). "
     "The ranking quality of the score moves in no consistent direction (AUROC up for the pseudo-inverse, down for the nearest signature). In short: the choice of keys changes the rank and conditioning of the memory a great deal and the recovery and the gate very little.")

# ---- 3.12 demo
doc.add_heading("3.12 One held-out case, followed through the whole sequence", 2)
ck, rk = ps4d["keys"]["centroid"], ps4d["keys"]["real_cycle"]
tk = typd["keys"]["centroid"]
para(f"The offline demo (python -I demo/offline_demo.py) reads the saved results, needs no data download and does no training. Its main case is the PS4 failure of Section 3.8: seed 0, ordinary split, test cycle {ps4d['cycle_in_test']}, sensor {ps4d['sensor']} declared missing "
     f"(hidden features {', '.join(ps4d['hidden_features'])}, true values {ck['truth_hidden'][0]:.2f} and {ck['truth_hidden'][1]:.2f}). The same damaged cue goes through every method. With centroid keys the hidden-feature errors are: "
     f"correlation {ck['rmse_hidden']['correlation']:.2f}, pseudo-inverse {ck['rmse_hidden']['pseudo_inverse']:.2f}, error correction {ck['rmse_hidden']['error_correction']:.2f}, mask-aware ridge {ck['rmse_hidden']['masked_ridge']:.2f}, zero fill {ck['rmse_hidden']['zero_fill']:.2f} and nearest signature {ck['rmse_hidden']['nearest_prototype']:.2f}. "
     f"The gate score is {ck['score']:.2f} against a threshold of {ck['threshold']:.2f}: FLAGGED. With nine real training cycles instead (rank {rk['numerical_rank']} instead of {ck['numerical_rank']}) the score is {rk['score']:.2f} against {rk['threshold']:.2f}, again flagged, and the memories fail in the same way "
     f"(pseudo-inverse {rk['rmse_hidden']['pseudo_inverse']:.2f}, ridge {rk['rmse_hidden']['masked_ridge']:.2f}); the nearest stored real cycle happens to share the hidden values here (error {rk['rmse_hidden']['nearest_prototype']:.2f}). "
     f"As a contrast, the typical accepted case (test cycle {typd['cycle_in_test']}, sensor {typd['sensor']}, the accepted case whose pseudo-inverse error is closest to the accepted median) has score {tk['score']:.2f} against {tk['threshold']:.2f}: ACCEPTED, "
     f"with pseudo-inverse error {tk['rmse_hidden']['pseudo_inverse']:.2f}, ridge {tk['rmse_hidden']['masked_ridge']:.2f}, zero fill {tk['rmse_hidden']['zero_fill']:.2f}. These are two cases chosen to illustrate the sequence, not evidence.")
figure("fig18_demo_ps4.png", "The PS4 failure case, followed from the damaged cue to the decision, with the two key rules. Top: the hidden features, their true values and every method's estimate. Bottom: where the case falls among all one-hidden-sensor test cases of that run, against the validation threshold.", 15.5)

# ---------------------------------------------------------------------------------------------------------------- discussion
doc.add_heading("4. Discussion", 1)
bullet("The course theory predicts what we see. Non-orthogonal keys give the correlation memory a large cross-talk term, and with keys this similar it is useless. The pseudo-inverse fixes exact recall of stored keys and depends only on the span of the keys.")
bullet("The chapter's independence assumption (slide 14) failed for our stored keys, by construction, and numpy's reported rank hid this. The orthogonal-projector view M = A A⁺ remains valid, and recall of the stored keys is still exact in exact arithmetic, but the plain numerical "
       "pseudo-inverse then contains a rounding artifact; a numerical-rank check is needed before quoting rank and condition number. Choosing real cycles as keys removes the issue, but not the weakness in recovery.")
bullet(f"Exact recall of stored keys is not the same as good repair of a damaged cue. In the measured conditions the pseudo-inverse memory is not better than simple alternatives for the hidden sensors: copying the nearest signature scores {f3(m1['nearest_prototype'])} against {f3(m1['pseudo_inverse'])}, and a method that knows the mask scores {f3(m1['masked_ridge'])}. "
       f"On the whole vector, nothing hidden and no noise gives zero error for copying the cue ({f3(f0['zero_fill'])}); with two hidden sensors the memories ({f3(f2['error_correction'])} to {f3(f2['pseudo_inverse'])}) are no better than zero fill ({f3(f2['zero_fill'])}); and at σ = {smax:g} with nothing hidden the mask-aware ridge ({f3(noise0[smax]['masked_ridge'])}) and the nearest signature ({f3(noise0[smax]['nearest_prototype'])}) leave the least noise.")
bullet("The honest outcome for the chapter's methods is therefore mixed: they are far better than the correlation memory and than doing nothing on the hidden sensors, but a one-line baseline is better, and we report this instead of searching for a setting in which the memory wins.")
bullet("The memory's capacity is limited by the dimension p, and in our experiment more stored patterns increased the error long before q could reach p.")
bullet(f"The same stored patterns support a modest gate. Distance to the nearest stored pattern, measured on the observed part of the cue, selects cases whose estimates are on average {pct(1 - G('random', GP, 'rmse_acc') / G('random', GP, 'rmse_random_acc'))} more accurate than a random subset of the same size (pseudo-inverse, ordinary split), consistently across seeds and key rules. "
       "It also flags the one dramatic failure we examined. But it does not identify individual wrong estimates reliably, it gives almost no assurance for PS4, and it cannot distinguish noise from unfamiliarity. A supervisory system should therefore treat 'accepted' as 'less likely to be wrong', never as certified.")
bullet("Taken together, the chapter's three methods behave as the theory says, with one caveat we found only by checking the numerics (Section 3.9). Our own additions, the mask-aware ridge, the truncated pseudo-inverse and the gate, are small, "
       "explainable changes; none is a formula of Chapter 2.")

doc.add_heading("5. Limitations", 1)
for t_ in ["Faults are simulated on clean cycles of one laboratory rig; real sensor failures (drift, stuck values, partial outages) may behave differently. No controller, plant model or closed loop is evaluated, and the dataset contains no actuator commands to build one from.",
           "Features are cycle means and standard deviations. We did not perturb the raw 100 Hz samples before feature extraction.",
           "The stored signatures are k-means centroids (and, in Section 3.11, nearest real cycles). Because of how the centroids are built they are linearly dependent (Section 3.9), and one of the clusters may contain a single cycle. A different choice of signatures could change the ranking.",
           "The protocol is a fixed, documented configuration, not a pre-registration. Within a seed and split type every sweep reuses one test cohort (q, similarity, noise, rank, key choice, gate), and the failure case is selected from test outcomes, so those analyses are descriptive or exploratory; "
           "the best q of Section 3.3 was read off test results and not tuned on validation cycles. Only λ, the truncation rank and the gate threshold were chosen on validation cycles. The gate and key-choice designs were written down before their scores existed (EXPERIMENT_PLAN.md) but run on already-used cohorts.",
           "The truncated pseudo-inverse, the mask-aware ridge and the gate are our own variations; their advantage is shown on one rig, one fault simulation and five seeds.",
           f"With {R.SEEDS} seeds, the paired comparisons describe consistency of the sign, not a significance test, and the five seeds are not independent evidence: seeds share test cycles, and the ordinary and grouped cohorts differ in size and content.",
           "A hidden sensor removes both its mean and its standard deviation; hiding only one of them is a different, easier problem.",
           "The gate threshold targets 80% acceptance on validation cycles; that coverage is a choice, not an optimum, and the gate is not calibrated for noise. Accepted estimates are fallible and a flag does not repair an estimate.",
           "Chapter 2 Exercise 1 (slide 15) has no printed solution in the course PDF; our values for it are our own computation and should be re-derived by hand. Exercise 2 (slide 16) is not reproduced. Our transcription of Exercise 3 has not yet been compared with the original PDF.",
           "This is sensor-validation research on a module. It does not show deployment reliability and it is not a controller."]:
    bullet(t_)

doc.add_heading("6. Reproducibility", 1)
V = R.RES["versions"]
para(f"Code, configuration (hash {R.RES['config_hash']}), the results files and the tests are in the project folder. One command regenerates every number and figure (python -I run_all.py), in a single thread so that a rerun gives "
     f"identical numbers on the same machine and library versions. Versions of the run in this repository: Python {V['python']}, NumPy {V['numpy']}, pandas {V['pandas']}, scikit-learn {V['scikit-learn']}, Matplotlib {V.get('matplotlib', 'n/a')}; requirements-tested.txt pins the whole environment. "
     f"The test suite ({R.N_TESTS} tests, python -m pytest tests -q) checks the mathematics, the absence of leakage (the stored memory is unchanged when test or validation cycles are altered, and the gate threshold and the real-cycle keys use training or validation cycles only), that every λ and rank candidate is scored on "
     "identical validation cues, that the gate's cues and errors equal the main experiment's, the fairness of the corruption and determinism. Numbers that depend on rounding (the computed pseudo-inverse residual, the condition number) differ in later digits between library versions. "
     "Data: UCI dataset 447, zip SHA-256 24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2.")

doc.add_heading("7. Authors, contributions and use of AI assistance", 1)
if R.CONTRIBUTIONS_COMPLETE:
    for c_ in R.CONTRIBUTIONS:
        bullet(c_)
else:
    para("[Author names and individual contributions: to be completed by the authors, truthfully, in project_meta.json. Both authors should be able to explain B Aᵀ, B A⁺, why the stored keys are unit length, what the rank condition means, how the missing sensors "
         "were simulated, how the gate threshold is chosen, and why the nearest-signature baseline is competitive.]", italic=True)
if R.AI_STATEMENT:
    para(R.AI_STATEMENT)
else:
    para("[Statement on the use of AI assistance, according to the course rules: to be completed by the authors in project_meta.json.]", italic=True)

doc.add_heading("References", 1)
for ref in ["H. Y. Kanaan, Artificial Intelligence Based Control Systems, Part II: Neural Networks, Chapter 2, Single-Layer Networks (course slides, 2021-2022), slides 3-18; Exercise 3 (slides 17-18) and Exercise 1 (slide 15) reproduced. Supplemental: final exam, autumn 2021, Exercice 4.",
            "N. Helwig, E. Pignanelli, A. Schütze, Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics, Proc. I2MTC 2015, paper PPS1-39, Pisa, 2015, doi: 10.1109/I2MTC.2015.7151267 (the measurement paper cited by the UCI dataset). Dataset: Condition monitoring of hydraulic systems, UCI Machine Learning Repository, id 447, https://archive.ics.uci.edu/dataset/447",
            "N. Helwig, A. Schütze, Detecting and compensating sensor faults in a hydraulic condition monitoring system, Proc. SENSOR 2015, oral presentation D8.1, Nuremberg, 2015, doi: 10.5162/sensor2015/D8.1 (context only: a different method and objective, listed in the dataset documentation; its scores are not comparable with ours).",
            "NumPy documentation, numpy.linalg.pinv (default rcond 1e-15) and numpy.linalg.matrix_rank (default tolerance max(M, N)·eps). https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html"]:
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

out = HERE / "report_extended.docx"
doc.save(out)
print("wrote", out, "| figures", fig_no[0], "| tables", tab_no[0])
_open = R.placeholders([p.text for p in doc.paragraphs])
if _open:
    print("NOT FINAL: unresolved placeholders for the authors to complete:")
    for _p in _open:
        print("  -", _p[:90].encode("ascii", "replace").decode(), "...")
