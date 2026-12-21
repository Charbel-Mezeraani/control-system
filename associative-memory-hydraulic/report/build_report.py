"""Builds report/report.docx: the eight-page, two-column, IEEE-style submission report. Run: python report/build_report.py   (then export to PDF and count the pages; see FINAL_QA_AND_HANDOFF.md)

Every number is read from results/ (claims.py asserts each qualitative claim against the data first). The live-example numbers are computed by running the real recover() on the saved bundle.
Names, date and contributions come from project_meta.json and are never invented: while a field is empty the report keeps a visible placeholder and this script prints NOT FINAL. An AI-assistance statement is optional: it is printed only if the authors fill it in.
The long technical write-up with every sweep is report/build_report_extended.py (report_extended.docx).
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402

import resultdata as R  # noqa: E402
from claims import *  # noqa: E402,F401,F403  (all numbers and claim checks)
from claims import G, GP, e3, ps4g, sens, smax, noise, noise0, m1, m2, p_pn1, p_rn1, p_rp1, p_ep1, rank8_k1, FR, KD, pct  # noqa: E402,F401
from recovery import RecoveryModel, cycle_cue, learned_estimate, recover  # noqa: E402

ROOT = R.ROOT
FIG = ROOT / "results" / "figures"
TITLE = "Associative Memory for Recovering Missing Hydraulic Sensor Readings"
FONT = "Times New Roman"
COLW = 3.5                                              # inches: one column of the two-column body

from livenums import *  # noqa: E402,F401,F403  (AUD, aud, LAT_INF, LAT_PREP, MODEL, HELD, LIVE, PS4)
from livenums import AUD, aud, LAT_INF, LAT_PREP, LIVE, PS4, MODEL, HELD  # noqa: E402

import pandas as pd  # noqa: E402

# exploratory comparison of the learned masked readout with the ridge (src/masked_learning_experiment.py): one-sensor masks, no noise, five seeds, same cues for every method
_MR = pd.read_csv(ROOT / "results" / "masked_learning_runs.csv")
_MG = pd.read_csv(ROOT / "results" / "masked_learning_gate.csv")
_MC = pd.read_csv(ROOT / "results" / "masked_learning_curve.csv")
_MS = pd.read_csv(ROOT / "results" / "masked_learning_selection.csv")
ML = {}
for _sp in ("random", "grouped"):
    _w = _MR[(_MR.split == _sp) & (_MR.sigma == 0.0)].pivot(index="seed", columns="method", values="masked_rmse")
    _d = _w.lms_selected - _w.masked_ridge
    _g = _MG[_MG.split == _sp].groupby("method")
    ML[_sp] = {"rmse": {m_: (float(_w[m_].mean()), float(_w[m_].std())) for m_ in ("masked_ridge", "lms_selected", "lms_converged", "nearest_prototype")},
               "diff": float(_d.mean()), "better": int((_d < 0).sum()), "neg_std": {m_: float(_g.get_group(m_).negative_std_rate.mean()) for m_ in ("masked_ridge", "lms_selected", "lms_converged", "nearest_prototype")},
               "bad": {m_: (int(_g.get_group(m_).large_errors.sum()), int(_g.get_group(m_).large_errors_passing_gate.sum())) for m_ in ("masked_ridge", "lms_selected")}}
ML_SEL = _MC.selected_epochs.iloc[0]
ML_TRAIN0, ML_TRAIN_SEL = float(_MC[_MC.epoch == 0].train_error.iloc[0]), float(_MC[_MC.epoch == ML_SEL].train_error.iloc[0])
ML_ETA_COUNTS = _MS.eta.value_counts().to_dict()
_PS4n = pd.read_csv(ROOT / "results" / "masked_learning_per_sensor.csv")
_PS4n = _PS4n[(_PS4n.split == "random") & (_PS4n.sensor == "PS4")].set_index("method").rmse
_L = {}
for _k, _c in (("TS3", 405), ("PS4", 0)):
    _h = list(MODEL.missing_features(_k)[1])
    _e = learned_estimate(MODEL, cycle_cue(HELD[_c], _h), _k)
    _L[_k] = float(np.sqrt(np.mean(((_e.repaired[_h] - HELD[_c][_h]) / MODEL.std[_h]) ** 2)))
_L3r, _L4r = _L["TS3"], _L["PS4"]
check(abs(ML["random"]["rmse"]["masked_ridge"][0] - m1["masked_ridge"]) < 1e-9 and abs(ML["grouped"]["rmse"]["masked_ridge"][0] - cell("grouped", "masked_ridge", "masked_rmse", k=1)) < 1e-9,
      "the exploratory experiment reproduces the saved ridge numbers of both splits")
check(ML["random"]["bad"]["masked_ridge"] == (LG["random"]["bad"], LG["random"]["bad"] - round(LG["random"]["pooled"] * LG["random"]["bad"])), "the exploratory experiment has the same 814 large errors, 303 of them passing the gate, as the gate analysis")

# ------------------------------------------------------------------------------------------------ document set-up
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(0.62)
sec.top_margin, sec.bottom_margin = Inches(0.7), Inches(0.85)
st = doc.styles["Normal"]
st.font.name, st.font.size = FONT, Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(0)
st.paragraph_format.space_before = Pt(0)
st.paragraph_format.line_spacing = 1.0
for name, size in (("Heading 1", 10), ("Heading 2", 10), ("Heading 3", 10)):
    h_ = doc.styles[name]
    h_.font.name, h_.font.size, h_.font.bold, h_.font.color.rgb = FONT, Pt(size), False, RGBColor(0, 0, 0)
    h_.element.rPr.rFonts.set(qn("w:ascii"), FONT); h_.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    h_.paragraph_format.keep_with_next = True
    for att in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        h_.element.rPr.rFonts.attrib.pop(qn("w:" + att), None)
doc.styles["Heading 1"].paragraph_format.space_before, doc.styles["Heading 1"].paragraph_format.space_after = Pt(8), Pt(3)
doc.styles["Heading 2"].paragraph_format.space_before, doc.styles["Heading 2"].paragraph_format.space_after = Pt(5), Pt(2)
cp = doc.core_properties
cp.title, cp.subject, cp.author, cp.last_modified_by = TITLE, "Memory neural networks (linear associative memories), AI Based Control Systems", (R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else ""), ""
cp.created = cp.modified = dt.datetime.now()
cp.comments, cp.keywords = "Built by report/build_report.py from results/", "associative memory, pseudo-inverse, sensor recovery, hydraulic test rig"

TOKENS = re.compile(r"(\[b\]|\[/b\]|\[i\]|\[/i\]|_‹[^›]*›|\^‹[^›]*›)")


def fill(p, text, size=None, base_italic=False, font=None):
    """Add `text` to paragraph p. Markup: [b]..[/b] bold, [i]..[/i] italic, _‹x› subscript, ^‹x› superscript."""
    b = i = False
    for tok in TOKENS.split(text):
        if tok == "[b]": b = True
        elif tok == "[/b]": b = False
        elif tok == "[i]": i = True
        elif tok == "[/i]": i = False
        elif tok:
            sub, sup = tok.startswith("_‹"), tok.startswith("^‹")
            r = p.add_run(tok[2:-1] if (sub or sup) else tok)
            r.bold, r.italic = b, (i or base_italic)
            if sub:
                r.font.subscript = True
            if sup:
                r.font.superscript = True
            if size:
                r.font.size = Pt(size)
            if font:
                r.font.name = font
    return p


def para(text, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=3, indent=True, italic=False, keep_next=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.17)
    p.paragraph_format.keep_with_next = keep_next
    fill(p, text, size, italic)
    return p


def h1(text):
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text.upper())
    r.font.size, r.font.name = Pt(9.5), FONT
    return p


def h2(text):
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(text)
    r.italic, r.font.name = True, FONT
    return p


def eq(text, number):
    p = doc.add_paragraph()
    p.paragraph_format.tab_stops.add_tab_stop(Inches(COLW / 2), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(COLW), WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.space_before = Pt(1)
    p.add_run("\t")
    fill(p, text, font="Cambria Math", base_italic=True)
    p.add_run(f"\t({number})")
    return p


def border(cell_, **kw):
    tcPr = cell_._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for edge, sz in kw.items():
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000")
        b.append(e)
    tcPr.append(b)


tab_no, fig_no = [0], [0]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


def table(rows, header, caption, widths, font=7.5, bold_rows=(), left=False):
    tab_no[0] += 1
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before, cap.paragraph_format.space_after, cap.paragraph_format.keep_with_next = Pt(4), Pt(2), True
    r = cap.add_run(f"TABLE {ROMAN[tab_no[0] - 1]}")
    r.font.size = Pt(8)
    cap2 = doc.add_paragraph()
    cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap2.paragraph_format.space_after, cap2.paragraph_format.keep_with_next = Pt(2), True
    fill(cap2, caption, 8)
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h_ in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        pr = c.paragraphs[0]
        pr.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 or left) else WD_ALIGN_PARAGRAPH.CENTER
        fill(pr, f"[b]{h_}[/b]")
        for run in pr.runs:
            run.font.size = Pt(font)
        border(c, top=8, bottom=4)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true"); trPr.append(hdr)
    for ri, row in enumerate(rows):
        r_ = t.add_row()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); r_._tr.get_or_add_trPr().append(cs)
        for i, v in enumerate(row):
            c = r_.cells[i]
            c.text = ""
            pr = c.paragraphs[0]
            pr.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 or left) else WD_ALIGN_PARAGRAPH.CENTER
            fill(pr, f"[b]{v}[/b]" if ri in bold_rows else str(v))
            for run in pr.runs:
                run.font.size = Pt(font)
            if ri == len(rows) - 1:
                border(c, bottom=8)
    tbl = t._tbl                                                    # fixed layout with explicit grid and total width: Word and LibreOffice then agree on the column widths
    for gc, w in zip(tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(round(w * 1440))))
    tblPr = tbl.tblPr
    for old in tblPr.findall(qn("w:tblW")) + tblPr.findall(qn("w:tblLayout")):
        tblPr.remove(old)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(round(sum(widths) * 1440)))); tw.set(qn("w:type"), "dxa"); tblPr.append(tw)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for edge in ("left", "right"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:w"), "40"); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            for pp in c.paragraphs:
                pp.paragraph_format.space_after = Pt(0)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)
    for run in sp.runs:
        run.font.size = Pt(2)
    return t


def figure(name, caption, width=3.4):
    fig_no[0] += 1
    doc.add_picture(str(FIG / name), width=Inches(width))
    p = doc.paragraphs[-1]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(3)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cap.paragraph_format.space_after = Pt(5)
    fill(cap, f"Fig. {fig_no[0]}. {caption}", 8)


def two_columns():
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), "2"); cols.set(qn("w:space"), "360")
    s._sectPr.append(cols)


import walkthrough as W  # noqa: E402
from recovery import chapter2_comparison  # noqa: E402

# ------------------------------------------------------------------------------------------------ the traced examples and the calibration record (each asserted against the real program)
_m, _X, _ids, _prof = W.load()
T3, T4 = W.trace(_m, _X, 405, "TS3"), W.trace(_m, _X, 0, "PS4")
GCAL = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
check(GCAL["checks"]["all_equal"], "the threshold does not depend on test cycles or on hidden values (gate_calibration.json)")
_row0 = next(r for r in GCAL["rows"] if r["split"] == "random" and r["seed"] == 0)
check(abs(_row0["tau"] - MODEL.tau) < 1e-12 and _row0["n_val_scores"] == _row0["n_val"] * _row0["n_masks"] == 6160, "the calibration record is the bundle's threshold and 440 x 14 validation scores")
check(abs(T3["score"] - LIVE["TS3"]["res"].score) < 1e-12 and abs(T4["score"] - LIVE["PS4"]["res"].score) < 1e-12 and T3["status"] == "ACCEPT" and T4["status"] == "FLAG", "the traced examples are the live examples")
check(sorted({f["lambda"] for f in R.FACTS_ALL}) == [0.1], "lambda = 0.1 in all ten setups")
SINGLE = sum(1 for f in R.FACTS_ALL if f["split"] == "random" and f["singleton_clusters"] > 0)
check(SINGLE == 3, "one stored pattern is a single training cycle in three of the five ordinary-split setups")
check(T4["c_norm"] > 5 * T3["c_norm"] and T4["fit_rmse_obs"] > 10 * T3["fit_rmse_obs"] and T3["eig_G"][0] < 1e-3, "the PS4 cue needs a far larger mixture and fits its observed part far worse; A_O'A_O is singular")
check(T4["est"][0] < 0 and T4["truth"][0] == 0.0, "the PS4 estimate is a negative mean pressure although the measured mean is zero")
COR = R.F0["stored_key_recall_error"]["correlation"]
check(COR > 5 and R.F0["mean_abs_similarity"] > 0.4 and R.F0["max_abs_similarity"] > 0.95, "the stored keys are far from orthogonal and the correlation memory cannot recall them")
SAMP = R.RES["dataset"]["samples_per_cycle"]
check(SAMP["PS4"] == 6000 and SAMP["FS1"] == 600 and SAMP["TS3"] == 60 and SAMP["VS1"] == 60 and SAMP["EPS1"] == 6000, "samples per cycle")
CMP = {k: chapter2_comparison(MODEL, T["cue"], T["sensor"]) for k, T in (("TS3", T3), ("PS4", T4))}
CMP_RMSE = {k: {m: float(np.sqrt(np.mean((v - T["truth_z"]) ** 2))) for m, v in CMP[k].items()} for k, T in (("TS3", T3), ("PS4", T4))}
check(abs(CMP_RMSE["TS3"]["masked_ridge"] - T3["rmse"]) < 1e-9 and abs(CMP_RMSE["PS4"]["masked_ridge"] - T4["rmse"]) < 1e-9, "the comparison's ridge row is the proposal")
check(CMP_RMSE["TS3"]["correlation"] > CMP_RMSE["TS3"]["zero_fill"] and CMP_RMSE["PS4"]["nearest_prototype"] < CMP_RMSE["PS4"]["masked_ridge"], "in the examples correlation is worse than zero fill, and for PS4 the nearest pattern beats the ridge")
_nm = _m.names
_z_ps4 = {n: v for n, v in zip([_nm[i] for i in T4["obs"]], T4["z_obs"])}
_z_ts3 = {n: v for n, v in zip([_nm[i] for i in T3["obs"]], T3["z_obs"])}
_top3 = max(_z_ts3, key=lambda n: abs(_z_ts3[n]))
_top4 = max(_z_ps4, key=lambda n: abs(_z_ps4[n]))
_ps5 = {"TS3": _X[405][_nm.index("PS5_mean")], "PS4": _X[0][_nm.index("PS5_mean")]}
ridge_bad_missed = 1 - G("random", "masked_ridge", "bad_flagged_share")
INV = {s: aud.loc[s, "negative_std_rate"] for s in ("random", "grouped")}     # negative standard deviations (non-finite estimates are 0%, asserted in livenums)
etas, fe = list(ec_h.keys()), curve_final
from livenums import LG, NM, NM_RAW, NMT, MOVED, FLOOR, SEEDS_  # noqa: E402
SEEDS_N = SEEDS_



def card(title, items):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(3), Pt(1)
    fill(p, f"[b]{title}[/b]", 9.5)
    for lab, txt in items:
        q = doc.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        q.paragraph_format.left_indent = Inches(0.1)
        q.paragraph_format.space_after = Pt(0.5)
        fill(q, f"[i]{lab}[/i] {txt}", 9.5)


# ------------------------------------------------------------------------------------------------ title block (one column)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(2), Pt(2)
r = p.add_run(TITLE)
r.font.size, r.bold = Pt(20), False
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(5)
r = p.add_run("A supervisory recovery module with an observed-cue accept/flag gate")
r.font.size, r.italic = Pt(11), True
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(1)
fill(p, R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else f"[i]{R.PLACEHOLDER_AUTHORS}[/i]", 11)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
fill(p, f"[i]{R.COURSE}[/i], {R.DATE}", 9)
two_columns()

# ------------------------------------------------------------------------------------------------ abstract
abstract = (f"[b][i]Abstract[/i]—[/b]A supervisory system that loses one hydraulic sensor still receives the others. This paper describes, block by block, a module that proposes the missing sensor’s 60 s mean and standard deviation from the sensors that remain "
            f"and states whether the proposal should be offered. The chain is: a known sensor outage → nine stored patterns of measured cycles, a Chapter 2 auto-associative memory, read through the observed sensors only (a mask-aware ridge extension; a trained error-correction readout of the same patterns came close but was slightly worse) → a proposed reading in physical units → ACCEPT or FLAG by validity checks and a gate calibrated on validation cycles only → an offline reveal of the measured value, for evaluation. On {R.RES['dataset']['cycles']:,} measured cycles of a hydraulic test rig (UCI 447), with outages "
            f"[b]simulated[/b] on held-out cycles over {R.SEEDS} seeds, the correlation memory fails through cross-talk (error {f3(m1['correlation'])}, worse than the training mean, {f3(m1['zero_fill'])}); the pseudo-inverse reaches {f3(m1['pseudo_inverse'])}, "
            f"the nearest stored pattern {f3(m1['nearest_prototype'])} and the mask-aware ridge {f3(m1['masked_ridge'])} (standardized units). The gate accepts {pct(G('random', 'masked_ridge', 'accepted_frac'))} of cases; accepted estimates have error "
            f"{f3(G('random', 'masked_ridge', 'rmse_acc'))} against {f3(G('random', 'masked_ridge', 'rmse_flag'))} for flagged ones, yet {pct(ridge_bad_missed)} of the large errors still pass. We do not claim fault detection, a deployed controller, closed-loop "
            f"performance or real-time response: the inputs are statistics of a complete 60 s cycle.")
p = para(abstract, size=9, after=3, indent=False)
p = para("[b][i]Index Terms[/i]—[/b]associative memory, pseudo-inverse, sensor recovery, supervisory control, accept/flag gate.", size=9, after=4, indent=False)

# ------------------------------------------------------------------------------------------------ I. introduction
h1("I. Introduction")
para("When a pressure, flow, temperature or power sensor of a hydraulic system stops reporting, a supervisory system loses a signal that the remaining sensors partly carry, because all of them respond to the same machine state. "
     "We treat the recovery of that signal as a small engineering module, and for every block we state what goes in and out, what it stores or learns and from which data, the equation implemented, why the block is needed when a sensor is unavailable, and what can fail and how that is handled.")
para("The module takes one measured 60 s cycle in which one or two sensors are [i]known[/i] to be missing and returns (i) a proposed mean and standard deviation for each missing sensor, in physical units, and (ii) ACCEPT or FLAG. The data contain no missing values and no controller "
     "commands, so every outage is [b]simulated[/b] on held-out measured cycles, and the supervisory system that would use the output is a proposal, not something we built. The module is a memory neural network in the sense of Chapter 2 (stored patterns, weighted readouts) with a ridge solve and a distance gate, and it follows one chain: known outage → stored patterns → proposed reading → ACCEPT or FLAG → offline reveal. It has no classifier, no generative AI model and no actuator interface. [b]We do not claim[/b] that the module detects faults or finds which sensor failed (the missing sensor is an input), "
     "that it works in a deployed controller or a closed loop, or that it responds in real time: its inputs are statistics of a complete 60 s cycle, so a proposal can exist only after the cycle has ended.")
para("Contributions: (i) a block-level description of the chain with the equations, the data each block is fitted on, and how its failures are handled; (ii) the correlation, pseudo-inverse and error-correction memories of Chapter 2 [1] implemented from scratch and checked against the course exercises; "
     "(iii) three additions of ours, labelled as such: a mask-aware ridge recall, validity rules, and an observed-cue accept/flag gate; (iv) a leakage-safe evaluation and a live demonstration that computes the proposal first and reveals the measured value second; (v) an exploratory trained observed-to-hidden readout, stored with the model and shown beside the ridge before the reveal as a tested candidate with no ACCEPT / FLAG decision of its own, and scored with the ridge after the reveal.")

para("[b]Related work.[/b] Estimating one failed sensor from redundant ones with an auto-associative neural network has been studied on a simulated turbofan engine [2]; that nonlinear network and its fault-detection results concern a different model and system, and we make no score comparison. "
     "The hydraulic data [3], [4] contain no failed sensors, which is why our outages are simulated.")

# ------------------------------------------------------------------------------------------------ II. the module block by block
h1("II. The Recovery Module, Block by Block")
para("Fig. 1 shows the chain. Block numbers match the cards below; the function that implements each block is listed in TECHNICAL_DEFENSE_GUIDE.md. Orange blocks exist only because the outage is simulated or because the result is being evaluated; blue blocks are the module itself; the dashed block is the proposed supervisory system, which is not built or tested. Read the chain as: known outage → stored patterns → proposed reading → ACCEPT or FLAG → offline reveal. "
     "[b]TRAIN[/b], [b]VAL[/b] and [b]TEST[/b] denote cycles used to fit, to choose settings, and only to evaluate.", keep_next=True)
figure("ieee_fig1_system.png", "The recovery chain. Numbers refer to the block cards of Section II and to the steps of Table I.", width=3.35)

card("Block 1: feature preparation", [
    ("In → out.", f"the raw samples of each sensor over one 60 s cycle ({SAMP['PS4']} for each pressure and the motor power, {SAMP['FS1']} for each flow, {SAMP['TS3']} for each temperature and the vibration sensor) → its mean and population standard deviation; together x ∈ ℝ^‹28› in bar, W, l/min, °C and mm/s."),
    ("Stores/learns.", "nothing."),
    ("Equation.", "x_‹s,mean› = (1/n) Σ_‹t› r_‹s›(t),   x_‹s,std› = √((1/n) Σ_‹t› (r_‹s›(t) − x_‹s,mean›)²)."),
    ("Needed because", "the memory needs one fixed-length vector per cycle; a silent sensor then removes exactly two coordinates, a clean missing block."),
    ("Fails → handled.", "files with different cycle counts or non-finite samples are refused (an error, never a silent fill). A mean and a standard deviation cannot show dynamics inside the 60 s: a limit we state, not one we handle.")])
card("Block 2: outage and mask", [
    ("In → out.", "a measured cycle and the names of the missing sensors → a cue with NaN at the mean and standard deviation of each, and the index sets H (hidden) and O (observed)."),
    ("Stores/learns.", "nothing. The measured values of H are kept aside for scoring only."),
    ("Equation.", "x_‹H› := NaN;   O = {1,…,28} ∖ H."),
    ("Needed because", "the dataset has no gaps, so an outage is imitated on held-out cycles; the mask tells every later block which coordinates may be read. Which sensor is missing is an [i]input[/i]; we do not detect it."),
    ("Fails → handled.", "an empty, duplicated or unknown sensor name or a wrong-length vector raises RecoveryInputError (a programming error). No observed sensor left, a non-finite observed reading, or more than two missing sensors (only one or two were validated) returns FLAG with the reason.")])
card("Block 3: standardization", [
    ("In → out.", "the observed features x_‹O› → z_‹O›."),
    ("Stores/learns.", f"the mean μ and standard deviation σ of every feature, from [b]TRAIN[/b] cycles only ({R.F0['counts']['train']:,} of {R.RES['dataset']['cycles']:,} in seed 0); σ = 0 is replaced by 1."),
    ("Equation.", "z_‹i› = (x_‹i› − μ_‹i›)/σ_‹i›;   back: x_‹i› = σ_‹i› z_‹i› + μ_‹i›."),
    ("Needed because", "the features have different units and scales (W, bar, mm/s; the standard-deviation features are tiny), so without scaling the distances and the ridge would be dominated by the numerically largest sensors, and errors of different sensors could not be pooled."),
    ("Fails → handled.", "a cue far from the training cycles has large |z| (a standardized PS5 standard deviation of +10.9 in the PS4 example); this inflates the gate score, which is how such a cue is flagged.")])
card("Block 4: stored associative memory", [
    ("In → out.", "standardized training cycles and their pump-leakage state → P ∈ ℝ^‹28×9›, nine stored patterns, and A, the same columns scaled to unit length (the keys)."),
    ("Stores/learns.", "k-means centroids of the [b]TRAIN[/b] cycles, three per pump state (3 states × 3 = 9). The pump label only organizes storage and is not an input at run time. In Chapter 2 terms this is auto-association, b_‹j› = a_‹j›."),
    ("Equation.", "P_‹j› = mean of cluster j;   a_‹j› = P_‹j›/‖P_‹j›‖;   B = A."),
    ("Needed because", "with a sensor gone, the only evidence about it is what the other sensors’ readings usually accompany; nine patterns hold those co-occurrences in a memory small enough to inspect."),
    ("Fails → handled.", f"the keys are far from orthogonal (mean |cosine| {f3(R.F0['mean_abs_similarity'])}, largest {f3(R.F0['max_abs_similarity'])}) and linearly dependent by construction (numerical rank {R.F0['numerical_rank']}, because the training data are centred); in {SINGLE} of the 5 ordinary-split setups one stored pattern is a single training cycle. "
                         "The ridge penalty keeps the reconstruction well posed despite the dependence; a cue unlike all nine patterns is flagged.")])
card("Block 5: mask-aware reconstruction (our extension)", [
    ("In → out.", "z_‹O›, A and λ → ẑ_‹H›, the estimate of the hidden standardized coordinates."),
    ("Stores/learns.", f"only λ = {', '.join(f'{x:g}' for x in sorted({f['lambda'] for f in R.FACTS_ALL}))}, chosen on [b]VAL[/b] cycles from {{1e−4, …, 10}} for the lowest hidden-feature error (one and two missing sensors, noise 0 and 0.5); the same value won in all ten setups."),
    ("Equation.", "c = (A_‹O›ᵀ A_‹O› + λI)^‹−1› A_‹O›ᵀ z_‹O›,   ẑ_‹H› = A_‹H› c   (eqs. 5–6)."),
    ("Needed because", f"the {T3['n_obs']} observed coordinates tell which mixture of stored patterns the machine currently resembles; the same mixture predicts the hidden two. A fixed memory matrix has no way to ignore the hidden coordinates (Section IV)."),
    ("Fails → handled.", f"A_‹O›ᵀA_‹O› is numerically singular (smallest eigenvalue {T3['eig_G'][0]:.3f} in the TS3 example), so λ > 0 is required. A cue outside the span of the patterns needs a large mixture (‖c‖ = {T4['c_norm']:.1f} for PS4 against {T3['c_norm']:.1f} for TS3) and gives extreme estimates; the validity checks and the gate are what catch it.")])
card("Blocks 6–7: physical units, repair and validity checks", [
    ("In → out.", "ẑ_‹H› → x̂_‹H› in physical units, a repaired vector (observed readings copied unchanged, hidden ones replaced), and a list of reasons."),
    ("Stores/learns.", "nothing new."),
    ("Equation.", "x̂_‹H› = σ_‹H› ⊙ ẑ_‹H› + μ_‹H›;  checks: observed values finite; ẑ_‹H›, x̂_‹H› and the gate score finite; every estimated standard deviation ≥ 0; every estimated pressure mean ≥ −1.01325 bar (an assumed floor, decision policy v2, added post hoc, Section VI-C); at most two missing sensors."),
    ("Needed because", "the supervisor reads bar and °C, not standardized units, and the ridge has no notion of physics: it can return an impossible negative standard deviation, an implausibly negative pressure, or overflow."),
    ("Fails → handled.", f"any failed check gives FLAG with the reason, and the estimate is reported as computed, never clamped. Separate categories (ordinary / grouped, one hidden sensor): negative standard deviation {pct(INV['random'], 2)} / {pct(INV['grouped'], 2)} of cases; non-finite estimate {pct(aud.loc['random', 'nonfinite_rate'], 0)}; "
                         f"pressure mean below the floor {pct(aud.loc['random', 'implausible_mean_flag_rate'], 2)} / {pct(aud.loc['grouped', 'implausible_mean_flag_rate'], 2)} (PS4 only). "
                         "[b]Not checked:[/b] the means of all other sensors, and pressure means between the assumed floor and 0; Section VI-C states the assumption and its limits.")])
card("Block 8: gate (our addition)", [
    ("In → out.", "z_‹O› and P → a score s ≥ 0."),
    ("Stores/learns.", "the threshold τ, the 80% quantile of validation scores (Section V)."),
    ("Equation.", "s = min_‹j› √((1/|O|) Σ_‹i∈O› (z_‹i› − P_‹ij›)²)."),
    ("Needed because", "an estimate read from nine patterns is trustworthy only near them, and nothing else in the chain says whether the observed cue resembles the patterns the memory was built from. The score measures the [i]familiarity[/i] of the observed cue, not the accuracy of the estimate."),
    ("Fails → handled.", f"it ranks individual errors weakly (rank correlation {G('random', 'masked_ridge', 'spearman'):.2f}), cannot tell noise from unfamiliarity, and says nothing about whether PS4 is zero. It is not a fault detector: it flags cues unlike the stored patterns, not failing sensors or machines.")])
card("Blocks 9–10: decision and reveal", [
    ("In → out.", "the reasons, s and τ → ACCEPT if there is no reason, otherwise FLAG; the result carries the status, the reasons, the estimates, the repaired vector, the model identity and, separately, the name of the decision policy. Reveal: the measured x_‹H› → per-sensor errors and RMSE."),
    ("Stores/learns.", "nothing."),
    ("Equation.", "RMSE_‹H› = √((1/|H|) Σ_‹i∈H› (ẑ_‹i› − z_‹i›^‹true›)²), in standardized units."),
    ("Needed because", "the decision is what a supervisor could act on; the reveal is the only place the truth enters, which keeps the evaluation honest."),
    ("Fails → handled.", "truth leaking into the proposal: recover() has no parameter for it, and the demo opens the hidden sensor’s raw file only inside reveal() (tests spy on file opening and corrupt that file). A FLAG still shows the estimate, labelled “analysis only, not an accepted replacement”.")])

# ------------------------------------------------------------------------------------------------ III. one cycle end to end
h1("III. One Measured Cycle, End to End")
para(f"Table I follows held-out cycle 405 of the seed-0 ordinary split (dataset cycle {int(_ids[405])}) with TS3 missing and, for contrast, cycle 0 (dataset cycle {int(_ids[0])}) with PS4 missing. The model is the one in results/live_demo_bundle.npz: "
     f"nine patterns, λ = {MODEL.lam:g}, τ = {MODEL.tau:.3f}, fitted on {R.F0['counts']['train']:,} training and {R.F0['counts']['val']} validation cycles. Of the test cycle, only its {T3['n_obs']} observed features reach the module.", keep_next=True)
rows = [["1 features", f"{T3['n_obs']} observed features, e.g. PS5 mean {_ps5['TS3']:.3f} bar", f"{T4['n_obs']} observed features, e.g. PS5 mean {_ps5['PS4']:.3f} bar"],
        ["2 outage", "TS3 mean, std := NaN", "PS4 mean, std := NaN"],
        ["3 standardize", f"largest |z|: {_top3.replace('_', ' ')} {_z_ts3[_top3]:+.2f}", f"largest |z|: {_top4.replace('_', ' ')} {_z_ps4[_top4]:+.2f}"],
        ["4 patterns", f"nearest pattern #{T3['nearest_j'] + 1} of 9", f"nearest pattern #{T4['nearest_j'] + 1} of 9"],
        ["5 mixture", f"‖c‖ = {T3['c_norm']:.2f}; observed part fitted to RMSE {T3['fit_rmse_obs']:.2f}; ẑ_‹H› = ({T3['est_z'][0]:+.2f}, {T3['est_z'][1]:+.2f})", f"‖c‖ = {T4['c_norm']:.1f}; observed part fitted only to RMSE {T4['fit_rmse_obs']:.2f}; ẑ_‹H› = ({T4['est_z'][0]:+.2f}, {T4['est_z'][1]:+.2f})"],
        ["6 physical units", f"{T3['est'][0]:.3f} °C, {T3['est'][1]:.4f} °C", f"{T4['est'][0]:.3f} bar, {T4['est'][1]:.3f} bar"],
        ["7 validity", "finite, std ≥ 0, mean above the assumed floor, 1 ≤ 2 missing: pass", f"finite, std ≥ 0, 1 ≤ 2 missing: pass; [b]mean {T4['est'][0]:.2f} bar < {FLOOR:g} bar: reason[/b]"],
        ["8 gate", f"s = {T3['score']:.3f} ≤ τ = {T3['tau']:.3f}", f"s = {T4['score']:.3f} > τ = {T4['tau']:.3f}"],
        ["9 decision", f"[b]{T3['status']}[/b]", f"[b]{T4['status']}[/b]: two reasons, the assumed pressure floor and a gate score above the threshold"],
        ["10 reveal", f"measured {T3['truth'][0]:.3f} °C, {T3['truth'][1]:.4f} °C; error {T3['est'][0] - T3['truth'][0]:+.3f} °C, {T3['est'][1] - T3['truth'][1]:+.4f} °C; RMSE {T3['rmse']:.3f}",
         f"measured {T4['truth'][0]:.0f} bar, {T4['truth'][1]:.0f} bar; error {T4['est'][0] - T4['truth'][0]:+.3f} bar, {T4['est'][1] - T4['truth'][1]:+.3f} bar; RMSE {T4['rmse']:.3f}"]]
table(rows, ["step (block)", "TS3 missing, cycle 405", "PS4 missing, cycle 0"], "The same chain on two held-out cycles. RMSE is over the two hidden coordinates, standardized units (a value above 1 is a “large error” in this paper).", [0.78, 1.36, 1.36], 7, left=True)
para(f"In the TS3 cycle every block behaves as intended: the 26 observed readings are explained by a modest mixture of the stored patterns (‖c‖ = {T3['c_norm']:.1f}), the proposal is {abs(T3['est'][0] - T3['truth'][0]):.2f} °C from the measured mean, and the cue is close to pattern #{T3['nearest_j'] + 1}, so the gate accepts. "
     f"In the PS4 cycle the cue is unlike every pattern (s = {T4['score']:.2f}, about {T4['score'] / T4['tau']:.0f} times the threshold): the ridge, which fits the observed coordinates as hard as it can, needs a huge mixture, extrapolates to {T4['est'][0]:.1f} bar and is flagged. "
     f"The measured PS4 of this cycle is exactly zero. The decision was correct, but the estimate was never usable; it is shown for analysis only. Two chosen cycles illustrate the sequence; they are not evidence about the method.")

# ------------------------------------------------------------------------------------------------ IV. memories
h1("IV. Associative Memories and the Mask-Aware Extension")
para(f"[b]Notation.[/b] p = {R.F0['p']} features, q = {q0} stored patterns, A ∈ ℝ^‹p×q› the keys (unit-length columns), B = A the responses, M ∈ ℝ^‹p×p› the memory matrix. A linear associative memory recalls in one step:", keep_next=True)
eq("b = M a", 1)
para("[b]Correlation memory.[/b] It stores each pair by an outer product,", keep_next=True)
eq("M_‹corr› = B Aᵀ = A Aᵀ", 2)
para(f"and for a stored key M a_‹j› = a_‹j› + v_‹j›, with cross-talk v_‹j› = Σ_‹k≠j› a_‹k› (a_‹k›ᵀ a_‹j›). The cross-talk vanishes when the keys are orthogonal (a sufficient condition). Ours are not (mean |cosine| {f3(R.F0['mean_abs_similarity'])}), so even the stored keys are recalled with a Frobenius error of {COR:.1f}.")
para("[b]Pseudo-inverse memory.[/b] ", keep_next=True)
eq("M_‹pinv› = B A^‹+› = A A^‹+›", 3)
para(f"For B = A this is the orthogonal projector onto the span of the keys: stored keys are recalled exactly and a damaged cue is replaced by the part of it inside the span. With independent keys A^‹+› = (AᵀA)^‹−1›Aᵀ; ours are dependent (rank 8), so the program uses NumPy’s SVD-based pinv, and the computed projector keeps one rounding-level direction (removing it lowers the error from {f3(m1['pseudo_inverse'])} to {f3(rank8_k1)}; extended report [5]). "
     "[b]Error correction.[/b] Starting from M = 0, pairs are visited in a fixed order:", keep_next=True)
eq("M ← M + η (b_‹k› − M a_‹k›) a_‹k›ᵀ", 4)
para(f"One update multiplies pair k’s residual by 1 − η‖a_‹k›‖². It is a strict contraction only for 0 < η‖a_‹k›‖² < 2: at η‖a_‹k›‖² = 2 the residual merely changes sign without shrinking, and above 2 it grows, so the code refuses η‖a_‹k›‖² ≥ 2. The rule approaches the pseudo-inverse memory without inverting a matrix. "
     f"[b]With η = {R.CFG['eta']:g} it has not converged:[/b] it stopped at the {MAXE}-epoch limit with training error {R.F0['ec_final_training_error']:.1e}, above the stopping tolerance {TOL:g}, so the error-correction rows of our tables are the iterate after {MAXE} epochs, {fe[etas[1]][3]:.4f} (Frobenius) from the pseudo-inverse of rank {R.F0['numerical_rank']}; only η = {etas[2]} meets the tolerance, after {int(fe[etas[2]][0])} epochs (Fig. 2a).")
figure("ieee_fig6_course.png", "(a) The error-correction rule from M = 0 for three learning rates (seed 0). (b) Chapter 2, Exercise 3: norms of the error vector and of its two parts, the cross-talk vector present without noise and the effect of the noise; norms of vectors do not add.", width=3.3)
para(f"[b]Check against the course.[/b] Exercise 3 (slides 17–18) applies M̂ = B Aᵀ to the noisy key a₃′. Our code reproduces the matrix and response we transcribed from slide 18" + ("" if R.PDF_CHECKED else " (that transcription has not yet been compared with the original PDF)") +
     f"; the printed norms are ‖b₃′ − b₃‖ = {e3['output_error']:.3f} and ‖a₃′ − a₃‖ = {e3['input_error']:.3f}. The error vector is the [i]sum[/i] of two vectors: the cross-talk already present without noise, M̂a₃ − b₃ (norm {e3['clean_recall_error']:.4f}), and the effect of the noise, M̂(a₃′ − a₃) (norm {e3['perturbation_only_output']:.4f}). "
     f"Norms of vectors do not add (the two norms, {e3['clean_recall_error']:.4f} and {e3['perturbation_only_output']:.4f}, sum to {e3['clean_recall_error'] + e3['perturbation_only_output']:.4f}, more than the total norm {e3['output_error']:.4f}), but the cross-talk vector dominates: the noise itself is enlarged only {e3['perturbation_gain']:.2f} times, not tenfold (Fig. 2b).")
para("[b]Why a masked cue is hard for a fixed matrix.[/b] M must be fed a number at every coordinate. We give the hidden coordinates 0 (the training mean), which M cannot tell from a genuine reading of 0. The projector then looks for a combination of patterns whose [i]whole[/i] 28-vector, including the two invented zeros, is close to the cue: it tends to pull the hidden estimate toward 0 and also changes the observed coordinates; "
     "the correlation memory adds cross-talk on top. A test constructs a cue whose projection moves the hidden coordinate farther from the truth.")
para("[b]Our extension: mask-aware ridge.[/b] Use the mask. Choose the mixture of stored patterns that best explains the observed coordinates only, with a penalty on its size, and read the hidden coordinates from the same mixture:", keep_next=True)
eq("c = (A_‹O›ᵀA_‹O› + λI)^‹−1› A_‹O›ᵀ z_‹O›", 5)
eq("ẑ_‹H› = A_‹H› c", 6)
para("Equation (5) is the minimizer of ‖A_‹O› c − z_‹O›‖² + λ‖c‖². The hidden coordinates never enter (only the cue’s observed part appears in (5); a test changes them and the output is identical). With nothing hidden and λ → 0 it reduces to the pseudo-inverse recall (also tested). The penalty is needed because the nine patterns are dependent, so AᵀA is singular; "
     "λ trades trust in the observed readings against the size of the mixture. This is not a formula of Chapter 2.")
para(f"[b]Why we selected this recovery method.[/b] The module’s task is to propose the 60 s mean and standard deviation of one known-missing sensor from the sensors that still report, while passing the observed readings through unchanged. We therefore compared six estimators on the same simulated outages: zero fill, the nearest stored signature, the three Chapter 2 memories (correlation, pseudo-inverse, error correction) and the mask-aware ridge. "
     "The fixed memories receive a zero-filled partial cue, and a zero can mean “missing” or a genuinely measured 0. For the pseudo-inverse memory this is not a failure to recall: for B = A it recalls every stored key exactly, even though ours are dependent (A A^‹+› A = A), so its test error concerns a damaged cue, which is not a stored key. "
     f"The ridge instead solves, for each cue, on the observed coordinates only, and gave the lowest hidden-feature RMSE in the saved evaluation ({f3(m1['masked_ridge'])} in standardized units, ordinary split, mean of {R.SEEDS} seeds, against {f3(m1['nearest_prototype'])} for the nearest pattern, {f3(m1['pseudo_inverse'])} for the pseudo-inverse and {f3(m1['zero_fill'])} for zero fill; {f3(cell('grouped', 'masked_ridge', 'masked_rmse', k=1))} with whole operating conditions held out; Section VI-A). "
     f"Because a proposal can still be wrong, a separate gate with a threshold calibrated on validation cycles, together with a validity policy, marks it ACCEPT or FLAG; the gate measures familiarity, not accuracy, and about {round(100 * (1 - LG['random']['share']))}% of large errors (hidden-feature RMSE above 1) still pass it (Section VI-B), so it is not a safety guarantee. "
     "The outages were simulated on measured data, and no actuator controller or closed-loop performance was implemented: the result is a supervisory sensor-recovery module for a hydraulic control workflow.")
rows = []
for m_, lab in (("zero_fill", "Zero fill"), ("nearest_prototype", "Nearest pattern"), ("correlation", "Correlation B Aᵀ"), ("pseudo_inverse", "Pseudo-inverse B A⁺"), ("error_correction", "Error correction"), ("masked_ridge", "Mask-aware ridge")):
    rows.append([lab, f"{CMP['TS3'][m_][0] * _m.std[T3['h'][0]] + _m.mean[T3['h'][0]]:.1f} / {CMP_RMSE['TS3'][m_]:.2f}", f"{CMP['PS4'][m_][0] * _m.std[T4['h'][0]] + _m.mean[T4['h'][0]]:.1f} / {CMP_RMSE['PS4'][m_]:.2f}"])
table(rows, ["method, same cue", f"TS3 (truth {T3['truth'][0]:.1f} °C)", f"PS4 (truth {T4['truth'][0]:.0f} bar)"], "Estimated mean / hidden-feature RMSE for the two cycles of Table I, every method on the same cue. The mask-aware row is the module’s proposal.", [1.3, 1.1, 1.1], 7.5, bold_rows=(5,))
para(f"Table II connects the equations to the program. In TS3 the theory shows directly: the correlation memory’s cross-talk gives {CMP['TS3']['correlation'][0] * _m.std[T3['h'][0]] + _m.mean[T3['h'][0]]:.1f} °C (worse than the training mean, {CMP['TS3']['zero_fill'][0] * _m.std[T3['h'][0]] + _m.mean[T3['h'][0]]:.1f} °C); the pseudo-inverse and error correction land within one degree; the ridge is closer than all three of the Chapter 2 memories (the nearest pattern, {CMP['TS3']['nearest_prototype'][0] * _m.std[T3['h'][0]] + _m.mean[T3['h'][0]]:.1f} °C, happens to be closer still). "
     f"In PS4 the nearest stored pattern, which happens to have PS4 ≈ 0, is best, and the ridge is worse than the pseudo-inverse: it believes the observed coordinates more, and they are unlike the patterns.")

para("[b]A learned masked readout (exploratory).[/b] Equation (5) is a closed-form solve; the chapter’s own way to obtain a weight matrix is to learn it. For one known mask we therefore also trained a single-layer readout W from W = 0 on the observed-to-hidden parts of the nine stored patterns, u_‹k› = a_‹k›[O] → v_‹k› = a_‹k›[H] (this is not the case B = A), "
     "with the error-correction rule of Chapter 2, and recalled ẑ_‹H› = W z_‹O›:", keep_next=True)
eq("W ← W + η (v_‹k› − W u_‹k›) u_‹k›ᵀ", 7)
para(f"Only the stored training-derived keys are used for learning. The learning rate (0.1, 0.5 or 1) and the stopping epoch (a fixed grid up to {max(__import__('masked_learning').EPOCH_GRID)}) were chosen on validation cycles, one choice per seed and split, on the same cues as the ridge λ. "
     "Because A_‹H›(A_‹O›ᵀA_‹O› + λI)^‹−1›A_‹O›ᵀ is the exact minimizer of ‖A_‹H› − W A_‹O›‖² + λ‖W‖², training with that penalty to convergence returns the ridge (tested), and early stopping acts like λ, but the selected early-stopped weights are close to, not identical with, the ridge: equivalence, not improvement, is the expected outcome (Section VII). The selected weights are trained once, when the model is built, and stored with it under an identity that covers the keys, the two settings and the weights; at run time nothing is refitted. The demonstration applies them to the same masked cue before the reveal, next to the ridge proposal and labelled a tested candidate with no decision (an invalid estimate is labelled invalid, not clamped), scores both after the reveal, and recover() with its gate and validity policy uses the ridge only.")

# ------------------------------------------------------------------------------------------------ V. gate calibration
h1("V. Calibrating the Gate Without Hidden Readings")
para(f"The gate must decide before the measured value exists, so everything it uses must be available then. Procedure (selective.calibrate_threshold):")
for n_, t_ in enumerate([f"split the cycles first and fit the scaler and the nine patterns on TRAIN cycles;",
                         f"take every [b]VAL[/b] cycle ({_row0['n_val']} in seed 0) and every single-sensor outage (14 masks): {_row0['n_val_scores']:,} cues whose hidden coordinates are withheld, no noise;",
                         f"score each cue with s of Block 8, which reads observed coordinates only;",
                         f"set τ to the {pct(GCAL['target_accept_fraction'])} quantile of these scores (τ = {_row0['tau']:.3f}; {pct(_row0['val_accept'])} of the validation scores are at or below it);",
                         "freeze τ and apply it unchanged to TEST cycles and at run time: ACCEPT only if s ≤ τ and every validity check passes."], 1):
    q_ = doc.add_paragraph()
    q_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    q_.paragraph_format.left_indent, q_.paragraph_format.first_line_indent, q_.paragraph_format.space_after = Inches(0.22), Inches(-0.17), Pt(1)
    fill(q_, f"{n_}.  {t_}", 9.5)
figure("ieee_fig_calibration.png", f"Seed 0, ordinary split. The threshold is read from the validation scores (filled); test scores (line) are not used. The two cases of Table I are marked.", width=3.35)
para(f"[b]No hidden reading is used.[/b] The score is a function of the cue and the stored patterns only, and a threshold needs no label and no error. We verified three consequences (results/gate_calibration.json): τ is unchanged when the TEST cycles are replaced by random numbers; "
     f"τ is unchanged when the hidden values of the VAL cycles are replaced by random numbers; and the score of a test case is unchanged when its hidden true value is replaced ({GCAL['checks']['tau']:.3f} in all variants). "
     f"[b]The 80% is a policy, not a tuned optimum[/b]: it fixes the coverage we are willing to reject and is not chosen to minimize error. On test cycles the gate alone accepts {pct(aud.loc['random', 'gate_accept_rate'], 1)} (ordinary) and {pct(aud.loc['grouped', 'gate_accept_rate'], 1)} (grouped) of the single-outage cases; "
     f"τ is refitted for each split (seed 0: {_row0['tau']:.3f} ordinary, {next(r for r in GCAL['rows'] if r['split'] == 'grouped' and r['seed'] == 0)['tau']:.3f} grouped). It is calibrated without noise, so a noisier cue is flagged more often (Section VI).")

# ------------------------------------------------------------------------------------------------ VI. evidence
h1("VI. Evidence About Recovery and the Decision")
para(f"[b]Protocol.[/b] Cycles are split 60/20/20 into train, validation and test, stratified by pump state, before anything is fitted; a second split holds out whole operating conditions (cooler, valve, pump, accumulator). Both are repeated over {R.SEEDS} seeds, and every method and the gate see identical corrupted cues. "
     f"The pump states have {R.RES['dataset']['pump_counts']['0']}, {R.RES['dataset']['pump_counts']['1']} and {R.RES['dataset']['pump_counts']['2']} cycles. Errors are root-mean-square errors on the hidden coordinates in standardized units; zero fill (the training mean) and the nearest stored pattern are the baselines. "
     "The configuration is documented, not pre-registered, and the seeds share test cycles, so paired comparisons describe the consistency of a sign, not significance.")
h2("A. Recovering the hidden sensor")
SHORT = {"masked_ridge": "Mask-aware ridge (ours)", "nearest_prototype": "Nearest stored pattern", "error_correction": "Error correction", "pseudo_inverse": "Pseudo-inverse B A^‹+›", "zero_fill": "Zero fill", "correlation": "Correlation B Aᵀ"}
rows = [[SHORT[m], pm("main", m, "masked_rmse", k=1), pm("main", m, "masked_rmse", k=2), pm("grouped", m, "masked_rmse", k=1)] for m in
        ("masked_ridge", "nearest_prototype", "error_correction", "pseudo_inverse", "zero_fill", "correlation")]
table(rows, ["Method", "1 hidden, ordinary", "2 hidden, ordinary", "1 hidden, grouped"], f"Hidden-feature RMSE (standardized units), test cycles, mean ± standard deviation over {R.SEEDS} seeds; lower is better.", [1.2, 0.77, 0.77, 0.77], 7.5)
para(f"The theory predicts the order. The correlation memory is worse than filling in the training mean ({f3(m1['correlation'])} against {f3(m1['zero_fill'])}) because of cross-talk. The pseudo-inverse repairs it ({f3(m1['pseudo_inverse'])}) and error correction does slightly better ({f3(m1['error_correction'])}, better in {p_ep1['wins']} of {R.SEEDS} seeds), "
     f"but copying the nearest stored pattern is better still ({f3(m1['nearest_prototype'])}; the pseudo-inverse is worse in every seed). The mask-aware ridge is lowest ({f3(m1['masked_ridge'])}): below the nearest pattern by {f3(-p_rn1['diff'])} and the pseudo-inverse by {f3(-p_rp1['diff'])} in all {R.SEEDS} seeds. "
     f"Its advantage is for this mask and metric. With whole conditions held out every method is on average worse (ridge {f3(cell('grouped', 'masked_ridge', 'masked_rmse', k=1))}); per seed the grouped cohorts differ in size ({', '.join(str(x) for x in GSIZES)} cycles) and the plain pseudo-inverse beats the nearest pattern in {pg[1]['wins']} of {R.SEEDS}. "
     f"[b]Noise and pattern count.[/b] Noise on the observed features hurts the pseudo-inverse more than the nearest pattern; the ridge is best up to σ = 0.5 but not at σ = {smax:g} ({f3(noise[smax]['masked_ridge'])} against {f3(noise[smax]['nearest_prototype'])}), because it trusts the noisy readings. "
     f"More patterns do not help the chapter’s memories (pseudo-inverse {f3(qs_pinv[best_q_pinv])} at q = {best_q_pinv}, {f3(qs_pinv[max(qs)])} at q = {max(qs)}), while the nearest pattern and the ridge keep improving to q = 15. These sweeps reuse the test cohorts and are descriptive; q = 9 was fixed in the configuration, not chosen by them.")
h2("B. The supervisory decision")
rows = []
for m, short in (("masked_ridge", "ridge"), ("pseudo_inverse", "pseudo-inv.")):
    for split, nm in (("random", "ord."), ("grouped", "grp.")):
        rows.append([f"{short}, {nm}", pct(G(split, m, "accepted_frac")), f3(G(split, m, "rmse_all")), f3(G(split, m, "rmse_acc")), f3(G(split, m, "rmse_flag")), pct(G(split, m, "bad_flagged_share"))])
table(rows, ["method, split", "accept", "RMSE all", "RMSE accepted", "RMSE flagged", "large errors flagged"],
      f"Gate results, one hidden sensor, no noise, mean over {R.SEEDS} seeds (ord. = ordinary, grp. = grouped). “Large errors flagged” is the gate alone on the ridge estimate (ordinary split: {pct(1 - LG['random']['share'])} of large errors pass); a large error is a case with hidden-feature RMSE above {R.CFG['gate']['bad_case_rmse']:g}.", [0.9, 0.45, 0.45, 0.6, 0.55, 0.55], 7)
figure("ieee_fig3_gate.png", "(a) Error of the accepted cases when the lowest-score cases are accepted first. (b) Accepted and flagged error per hidden sensor (ridge); PS4 has the largest accepted error.", width=3.3)
para(f"Accepted cases have lower error than both the flagged cases and a random subset of the same size in every seed, for both splits, with one and two hidden sensors, and for all four estimators tested; the gate reaches about {gain_vs_oracle:.0%} of the gain an oracle would. "
     f"[b]The gate measures familiarity, not guaranteed accuracy.[/b] A [i]large error[/i] is a case, one test cycle with one sensor hidden (all 14 sensors in turn, no noise), whose hidden-feature RMSE over the two hidden coordinates exceeds {R.CFG['gate']['bad_case_rmse']:g} standardized unit. "
     f"On the ordinary split these are {LG['random']['bad']} of {LG['random']['n']:,} cases ({LG['random']['bad'] / LG['random']['n']:.1%}, five seeds pooled). The gate flags {pct(LG['random']['share'])} of them (mean of the five per-seed shares; pooled {pct(LG['random']['pooled'])}), so {pct(1 - LG['random']['share'])} have a score at or below τ and pass. "
     f"This is the gate alone, applied to the ridge estimate. The runtime ACCEPT before the post-hoc pressure check passes the same share on the ordinary split (the validity rules flag none of the others); with the check it passes {pct(1 - aud.loc['random', 'bad_flagged_share'])}. On the grouped split the gate alone passes {pct(1 - LG['grouped']['share'])}, the runtime ACCEPT before the check {pct(1 - aud.loc['grouped', 'bad_flagged_share_before_mean_check'])} and with it {pct(1 - aud.loc['grouped', 'bad_flagged_share'])}. "
     f"Accepted cases still contain {pct(G('random', 'masked_ridge', 'bad_rate_acc'), 1)} large errors; the rank correlation between score and error is {G('random', 'masked_ridge', 'spearman'):.2f}; "
     f"and a threshold set without noise accepts only {pct(G('random', GP, 'accepted_frac', sigma=0.5), 1)} of the pseudo-inverse cases at σ = 0.5. Running the real recover() over every test case reproduces the benchmark (hidden RMSE {f3(aud.loc['random', 'hidden_rmse_all'])} against {f3(cell('main', 'masked_ridge', 'masked_rmse', k=1))}); "
     f"the validity rules (negative standard deviation, non-finite estimate, and the post-hoc pressure floor) lower the acceptance from the gate alone, {pct(aud.loc['random', 'gate_accept_rate'], 1)}, to {pct(aud.loc['random', 'accept_rate_before_mean_check'], 1)} before and {pct(aud.loc['random', 'accept_rate'], 1)} after the pressure check (ordinary).")
h2("C. PS4: where the gate has little to say")
para(f"PS4 reads exactly zero (mean and standard deviation) in {PS4['n_zero']:,} of {PS4['n_cycles']:,} cycles ({pct(PS4['share_zero'])}): {pct(PS4['by_cooler']['3']['share_zero'])} and {pct(PS4['by_cooler']['20']['share_zero'])} of the cycles with the cooler at 3% and 20% efficiency, {pct(PS4['by_cooler']['100']['share_zero'])} at full efficiency. "
     f"A PS4 outage is therefore a choice between two very different values, and the nine patterns are a poor guide to which. Accepted ridge errors are {PS4['cells']['zero_accepted']['rmse']:.2f} when the true PS4 is zero but {PS4['cells']['nonzero_accepted']['rmse']:.2f} when it is not "
     f"({PS4['cells']['zero_accepted']['n']} and {PS4['cells']['nonzero_accepted']['n']} cases, five ordinary splits): the gate separates better from worse, but an accepted non-zero PS4 estimate is still unreliable.")
para(f"[b]A post-hoc, assumption-based screen on pressure means (exploratory).[/b] recover() originally checked only the sign of an estimated standard deviation. Examining test outcomes we noticed negative PS4 means: the ridge returns one in {NM['random']['negative_mean']} of {NM['random']['n']:,} ordinary-split outage cases ({NM['random']['negative_mean'] / NM['random']['n']:.0%}), "
     f"{NM['random']['negative_mean_accept_before_floor_check']} of them with runtime ACCEPT, and in {NM['grouped']['negative_mean']} of {NM['grouped']['n']:,} grouped cases ({NM['grouped']['negative_mean_accept_before_floor_check']} ACCEPTed); no other sensor ever does. "
     "The dataset documentation says only “Pressure, bar”: it gives no range, no gauge or absolute convention and no explanation of PS4’s exact zeros, so we do not call every negative value impossible. No raw sample of any sensor is negative and no training set contains a negative PS4 mean, but that describes this data and is not a physical limit. "
     "We therefore added, as decision policy v2, an [i]assumption-based[/i] screen and not a physical limit: it assumes a gauge sensor at standard atmosphere, for which a perfect vacuum would read −1.01325 bar, and FLAGs a pressure mean below it, with a reason and without clamping. "
     "The assumption can fail in both directions. A gauge sensor references the local ambient pressure, which varies by a few percent, so the exact threshold is conventional; and if PS4 is an absolute sensor the true floor is 0, so values between the floor and 0 are impossible too but are not flagged. "
     "model_id still identifies only the stored memory and threshold; the result names the decision policy separately (validity-v1 before, validity-v2+assumed-pressure-floor after), so the two decisions stay distinguishable on the same model. "
     f"Table V shows its effect: it moves {MOVED['random']} ordinary and {MOVED['grouped']} grouped cases, all PS4, from ACCEPT to FLAG. It does [i]not[/i] exclude estimates between {str(FLOOR).replace('-', '−')} bar and 0: {NM['random']['negative_mean_accept_after_floor_check']} ordinary and {NM['grouped']['negative_mean_accept_after_floor_check']} grouped negative-mean estimates are still ACCEPTed. "
     "Before this module could serve a real controller, the valid range of each sensor, PS4 in particular, would have to be established from the rig’s sensor specification and the meaning of its exact zeros; until then an ACCEPT does not mean a plausible pressure.")
rows = []
for sp_, nm_ in (("random", "ordinary"), ("grouped", "grouped")):
    a_ = aud.loc[sp_]
    rows.append([nm_, f"{pct(a_['gate_accept_rate'], 1)}", f"{pct(a_['accept_rate_before_mean_check'], 1)} → {pct(a_['accept_rate'], 1)}", f"{a_['hidden_rmse_accepted_before_mean_check']:.3f} → {a_['hidden_rmse_accepted']:.3f}",
                 f"{a_['hidden_rmse_flagged_before_mean_check']:.3f} → {a_['hidden_rmse_flagged']:.3f}", f"{MOVED[sp_]} ({MOVED[sp_] / (a_['n_cases'] * SEEDS_N):.1%}), {a_['hidden_rmse_moved_cases']:.2f}"])
table(rows, ["split", "gate alone", "runtime ACCEPT, v1 → v2", "RMSE accepted", "RMSE flagged", "moved: n (share), RMSE"],
      f"Effect of the post-hoc, assumption-based pressure floor (policy v1 → v2), one hidden sensor, no noise, mean over {R.SEEDS} seeds, hidden-feature RMSE in standardized units. Negative standard deviations: {pct(INV['random'], 2)} / {pct(INV['grouped'], 2)} (ordinary / grouped) of cases; non-finite estimates: 0%; these are counted separately and already FLAGged in both columns.",
      [0.5, 0.45, 0.8, 0.6, 0.6, 0.55], 6.5)

# ------------------------------------------------------------------------------------------------ VII. failures and scope
h1("VII. Design Choices, Failure Handling and What Was Tested")
para("[b]Design choices.[/b] Table VI lists each choice, the reason, and what the evidence does and does not say; none was tuned on test cycles, but the pressure floor was added post hoc.", keep_next=True)
rows = [["associative memory", "the course topic; one linear recall step; every number inspectable; the stored patterns also serve the gate", "compared only with zero fill and nearest pattern, not with other learners: no claim it is the best estimator"],
        ["standardize on TRAIN", "units and scales differ; test statistics must not leak", "leakage tests"],
        ["nine patterns, 3 per pump state", "fixed in config.json before the sweeps; q < p = 28", f"pseudo-inverse best at q = {best_q_pinv}; ridge and nearest still improve at q = 15 (descriptive)"],
        ["k-means centroids as keys", "averages out cycle noise", "real-cycle keys are independent but not better; ridge worse"],
        ["ridge with λ from VAL", "A_‹O›ᵀA_‹O› is singular; λ stabilizes it", f"λ = {MODEL.lam:g} in all ten setups"],
        ["copy observed readings", "they are measurements; A c would rewrite them", f"repaired-vector full RMSE {aud.loc['random', 'full_vector_rmse_runtime_repaired']:.2f}"],
        ["assumed pressure floor −1.01325 bar (policy v2)", "assumes a gauge sensor at standard atmosphere; the documentation gives no range or reference", "post hoc, exploratory, not a guaranteed limit; does not exclude −1.013 to 0"],
        ["gate on observed coordinates, 80%", "needs no hidden value; coverage is a policy", "weak ranking; blind to PS4 state; no noise recalibration"]]
table(rows, ["choice", "reason", "evidence and limit"], "Design choices of the module.", [0.95, 1.3, 1.25], 7, left=True)
rows = [["hidden truth reaches the proposal", "impossible by interface: recover() has no such parameter; hidden raw file opened only at reveal", "no-truth-parameter test; corrupted-raw-file test"],
        ["malformed call (shape, unknown, duplicate, empty mask)", "RecoveryInputError", "malformed-calls test"],
        ["no observed sensor, non-finite observed reading, > 2 missing", "FLAG with reason", "all-missing and more-missing tests"],
        ["non-finite estimate (also in physical units)", "FLAG, no NaN score", "non-finite and infinite-estimate tests"],
        ["negative standard deviation", f"FLAG, reported unclamped ({pct(INV['random'], 2)} of cases)", "negative-std test; audit"],
        ["pressure mean below the assumed floor −1.01325 bar (post hoc)", f"FLAG, reported unclamped ({pct(aud.loc['random', 'implausible_mean_flag_rate'], 2)} of cases, PS4 only)", "pressure-floor tests; audit"],
        ["mean between the assumed floor and 0, or any other sensor’s mean", "not checked: still ACCEPTed", "Section VI-C"],
        ["cue unlike all stored patterns (PS4 example)", "gate FLAG", "real TS3/PS4 test"],
        ["accepted but wrong (large error passes)", f"not handled: {pct(ridge_bad_missed)} of large errors pass", "results, Table IV"],
        ["observed readings changed by the repair", "observed copied through unchanged", "copy-through test"]]
table(rows, ["failure", "behaviour", "guarded by"], "Failure modes of the module and their handling; every row is covered by an automated test except the accepted-but-wrong case.", [1.35, 1.35, 0.8], 7, left=True)
_R, _G = ML["random"], ML["grouped"]
para(f"[b]An exploratory learned readout.[/b] Table VIII and Fig. 5 compare the learned masked readout of Section IV with the ridge on the same cues, masks and seeds. It does learn the stored pairs (for TS3, seed 0, the stored-pair error falls from {ML_TRAIN0:.2f} to {ML_TRAIN_SEL:.2f} in {ML_SEL} epochs) "
     f"but it is not better: {_R['rmse']['lms_selected'][0]:.3f} against {_R['rmse']['masked_ridge'][0]:.3f} on the ordinary and {_G['rmse']['lms_selected'][0]:.3f} against {_G['rmse']['masked_ridge'][0]:.3f} on the grouped split, "
     f"better than the ridge in {_R['better']} of {R.SEEDS} ordinary and {_G['better']} of {R.SEEDS} grouped seeds, with a seed-to-seed spread of about {_R['rmse']['masked_ridge'][1]:.2f}. Trained to convergence it is worse ({_R['rmse']['lms_converged'][0]:.3f}), so the stopping epoch is the regulariser. "
     f"Its gate behaviour is similar: {_R['bad']['lms_selected'][1]} of its {_R['bad']['lms_selected'][0]} large errors pass the gate, against {_R['bad']['masked_ridge'][1]} of {_R['bad']['masked_ridge'][0]} for the ridge. We therefore keep the ridge as the module’s estimator. "
     f"On the two demonstration cues the trained readout gives {_L3r:.2f} (TS3) and {_L4r:.2f} (PS4) against {T3['rmse']:.2f} and {T4['rmse']:.2f} for the ridge, but averaged over every PS4 test case it is slightly worse ({_PS4n['lms_selected']:.2f} against {_PS4n['masked_ridge']:.2f}); nothing was tuned on PS4. "
     "These test cohorts were already used, so the comparison is exploratory; two-sensor masks were not tried.")
rows = [["Mask-aware ridge (module)", *(f"{ML[sp_]['rmse']['masked_ridge'][0]:.3f} ± {ML[sp_]['rmse']['masked_ridge'][1]:.3f}" for sp_ in ("random", "grouped")), f"{pct(ML['random']['neg_std']['masked_ridge'], 2)} / {pct(ML['grouped']['neg_std']['masked_ridge'], 2)}"],
        ["Learned masked readout", *(f"{ML[sp_]['rmse']['lms_selected'][0]:.3f} ± {ML[sp_]['rmse']['lms_selected'][1]:.3f}" for sp_ in ("random", "grouped")), f"{pct(ML['random']['neg_std']['lms_selected'], 2)} / {pct(ML['grouped']['neg_std']['lms_selected'], 2)}"],
        ["Same, trained to convergence", *(f"{ML[sp_]['rmse']['lms_converged'][0]:.3f} ± {ML[sp_]['rmse']['lms_converged'][1]:.3f}" for sp_ in ("random", "grouped")), f"{pct(ML['random']['neg_std']['lms_converged'], 2)} / {pct(ML['grouped']['neg_std']['lms_converged'], 2)}"],
        ["Nearest stored pattern", *(f"{ML[sp_]['rmse']['nearest_prototype'][0]:.3f} ± {ML[sp_]['rmse']['nearest_prototype'][1]:.3f}" for sp_ in ("random", "grouped")), "0% / 0%"],
        ["Learned − ridge, paired", *(f"{ML[sp_]['diff']:+.3f} (better in {ML[sp_]['better']} of {R.SEEDS})" for sp_ in ("random", "grouped")), ""]]
table(rows, ["Method", "1 hidden, ordinary", "1 hidden, grouped", "negative std (ord. / grp.)"], f"Exploratory comparison, hidden-feature RMSE (standardized units), mean ± standard deviation over {R.SEEDS} seeds; the learning rate and stopping epoch were chosen on validation cycles.", [1.2, 0.78, 0.78, 0.74], 7, bold_rows=(0,))
figure("ieee_fig7_masked_curve.png", "Learned masked readout for one mask (TS3 hidden, seed 0, ordinary split): validation RMSE and stored-pair error against the epoch; the ridge and the unstopped interpolant are references.", width=3.3)
para(f"[b]Tested.[/b] The mathematics against the course exercises and hand examples; absence of leakage (the model is unchanged when test cycles are altered); the runtime path against the benchmark over all test cases; the compute-then-reveal demonstration offline, with an offline replay of eight held-out cycles through the same function; and the computation time of the module on one laptop: a median of {LAT_INF:.2f} ms for the call and {LAT_PREP:.2f} ms to compute the 28 features of the 13 observed sensors from raw samples already in memory. "
     "[b]Not tested:[/b] any closed loop, plant model or actuator command; real failures (drift, stuck values, partial outages); detecting or locating a failing sensor; robustness to noise in the raw samples; other machines. "
     "Because the features summarize a whole 60 s cycle, the earliest a proposal can exist is the end of the cycle; the millisecond figures are computation time, not a response time, and are no evidence of real-time control.")
para("[b]Reproducibility.[/b] One command regenerates every number and figure from the saved data, the tested environment is pinned, and the demonstration runs offline; the commands are in the project README and the function-level map is in TECHNICAL_DEFENSE_GUIDE.md.")

# ------------------------------------------------------------------------------------------------ VIII. conclusion
h1("VIII. Limitations and Conclusion")
para(f"Outages are simulated on clean cycles of one laboratory rig and the missing sensor is given. Five seeds share test cohorts, the sweeps reuse them and the PS4 example was chosen from test outcomes, so the analyses are descriptive; only λ and τ were chosen on validation data. The ridge and the gate are our additions, shown on one rig, and the valid range of PS4 is not established: the pressure floor is an assumption, and a pressure mean between −1.01325 bar and 0 is not excluded. "
     f"Within these limits the chain behaves as designed: the correlation memory is ruined by cross-talk, the pseudo-inverse and error correction repair it, a mask-aware recall that uses the known outage is best here ({f3(m1['masked_ridge'])}) and a trained error-correction readout of the same patterns comes close but is slightly worse, which is why the ridge stays live, and the same stored patterns give a usable but imperfect accept/flag decision. "
     "The result is a supervisory sensor-recovery module for AI-based control systems, evaluated on simulated outages on measured cycles; it is not a tested closed-loop controller, and making it a tested supervisory function would need real failures, a plant model and a closed-loop study.")

# ------------------------------------------------------------------------------------------------ declarations
h1("Declarations")
if R.CONTRIBUTIONS_COMPLETE:
    para("[b]Author contributions.[/b] " + " ".join(R.CONTRIBUTIONS), indent=False)
else:
    para("[b]Author contributions.[/b] [i][Individual contributions: to be completed by the authors, truthfully, in project_meta.json.][/i]", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
if R.AI_STATEMENT:                                                           # optional: no placeholder is printed when the authors have no statement to make
    para("[b]Use of AI assistance.[/b] " + R.AI_STATEMENT, indent=False)
para("[b]Data and code.[/b] UCI dataset 447 (Helwig, Pignanelli, Schütze; CC BY 4.0), archive SHA-256 24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2. Code, configuration, results and tests are in the project folder.", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)

# ------------------------------------------------------------------------------------------------ references
h1("References")
refs = ["H. Y. Kanaan, “Artificial Intelligence Based Control Systems, Part II: Neural Networks, Chapter 2: Single-layer networks,” course slides, USJ Master AI, 2021–2022, slides 3–18.",
        "D. L. Mattern, L. C. Jaw, T.-H. Guo, R. Graham, and W. McCoy, “Using neural networks for sensor validation,” NASA Tech. Memo. NASA/TM-1998-208483, AIAA Paper 98-3547, Jul. 1998. [Online]. Available: https://ntrs.nasa.gov/citations/19980209658",
        "N. Helwig, E. Pignanelli, and A. Schütze, “Condition monitoring of a complex hydraulic system using multivariate statistics,” in Proc. IEEE I2MTC, Pisa, Italy, 2015, doi: 10.1109/I2MTC.2015.7151267.",
        "“Condition monitoring of hydraulic systems,” UCI Machine Learning Repository, dataset 447. [Online]. Available: https://archive.ics.uci.edu/dataset/447",
        "This project, extended technical report (every sweep, numerical-rank analysis, real-cycle keys): report/report_extended.docx; and TECHNICAL_DEFENSE_GUIDE.md."]
for i_, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.25)
    p.paragraph_format.space_after = Pt(1)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fill(p, f"[{i_}]\t{ref}", 8)

out = HERE / "report.docx"
doc.save(out)
print("wrote", out, "| figures", fig_no[0], "| tables", tab_no[0])
open_ph = R.placeholders([p.text for p in doc.paragraphs])
if open_ph or R.AUTHORS == R.PLACEHOLDER_AUTHORS:
    print("NOT FINAL: unresolved placeholders for the authors to complete:")
    for _p in sorted(set(open_ph)):
        print("  -", _p[:100].encode("ascii", "replace").decode())
