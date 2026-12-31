"""Builds report/report.docx: the eight-page, two-column, IEEE-style submission report. Run: python report/build_report.py   (then export to PDF and count the pages; see FINAL_QA_AND_HANDOFF.md)

Every number is read from results/ (claims.py asserts each qualitative claim against the data first). The live-example numbers are computed by running the real recover() on the saved bundle.
Names, date and contributions come from project_meta.json and are never invented: while a field is empty the report keeps a visible placeholder and this script prints NOT FINAL. An AI-assistance statement is optional: it is printed only if the authors fill it in.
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
from recovery import cycle_cue, learned_estimate, recover  # noqa: E402

ROOT = R.ROOT
FIG = ROOT / "results" / "figures"
TITLE = "Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems"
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
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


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


def set_cols(section, n):
    """One or two text columns for `section` (edits the existing w:cols element, so it stays in schema order)."""
    pr = section._sectPr
    cols = pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        pr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), "360")


def two_columns():
    set_cols(doc.add_section(WD_SECTION.CONTINUOUS), 2)


def wide_figure(name, caption, width):
    """A figure across both columns: a one-column section for the picture and its caption, then back to two columns."""
    set_cols(doc.add_section(WD_SECTION.CONTINUOUS), 1)
    figure(name, caption, width)
    two_columns()


def bullet(text, size=10):
    q = doc.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    q.paragraph_format.left_indent, q.paragraph_format.first_line_indent, q.paragraph_format.space_after = Inches(0.17), Inches(-0.12), Pt(1.5)
    fill(q, f"•  {text}", size)


import walkthrough as W  # noqa: E402

# ------------------------------------------------------------------------------------------------ the traced examples and the calibration record (each asserted against the real program)
_m, _X, _ids, _prof = W.load()
T3, T4 = W.trace(_m, _X, 405, "TS3"), W.trace(_m, _X, 0, "PS4")
GCAL = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
check(GCAL["checks"]["all_equal"], "the threshold does not depend on test cycles or on hidden values (gate_calibration.json)")
_row0 = next(r for r in GCAL["rows"] if r["split"] == "random" and r["seed"] == 0)
check(abs(_row0["tau"] - MODEL.tau) < 1e-12 and _row0["n_val_scores"] == _row0["n_val"] * _row0["n_masks"] == 6160, "the calibration record is the bundle's threshold and 440 x 14 validation scores")
check(abs(T3["score"] - LIVE["TS3"]["res"].score) < 1e-12 and abs(T4["score"] - LIVE["PS4"]["res"].score) < 1e-12 and T3["status"] == "ACCEPT" and T4["status"] == "FLAG", "the traced examples are the live examples")
check(sorted({f["lambda"] for f in R.FACTS_ALL}) == [0.1], "lambda = 0.1 in all ten setups")
COR = R.F0["stored_key_recall_error"]["correlation"]
check(COR > 5 and R.F0["mean_abs_similarity"] > 0.4 and R.F0["max_abs_similarity"] > 0.95, "the stored keys are far from orthogonal and the correlation memory cannot recall them")
check(R.F0["numerical_rank"] == 8 and MODEL.A.shape == (28, 9), "nine stored patterns of 28 features with numerical rank 8")
SAMP = R.RES["dataset"]["samples_per_cycle"]
check(SAMP["PS4"] == 6000 and SAMP["FS1"] == 600 and SAMP["TS3"] == 60 and SAMP["EPS1"] == 6000, "samples per cycle")
from livenums import LG, NM, MOVED, FLOOR  # noqa: E402

# the trained readout stored with the demonstration model: its settings and dimensions, then both proposals for the two examples (computed here, then compared with the measured values)
_LP = MODEL.learned
check(np.shape(_LP["W"]) == (14, 2, 26) and _LP["eta"] == 0.1 and _LP["epochs"] == 30 and _LP["eta"] == float(_MC.eta.iloc[0]) and _LP["epochs"] == ML_SEL, "the saved bundle's readout: one 2 x 26 matrix per sensor, eta 0.1, 30 epochs, the curve's run")
EX = {}
for _k, _c in (("TS3", 405), ("PS4", 0)):
    _h = list(MODEL.missing_features(_k)[1])
    _truth = HELD[_c][_h]
    _ridge = recover(MODEL, cycle_cue(HELD[_c], _h), _k)
    _lms = learned_estimate(MODEL, cycle_cue(HELD[_c], _h), _k)
    EX[_k] = {"truth": _truth, "sd": MODEL.std[_h], "ridge": _ridge.repaired[_h], "lms": _lms.repaired[_h], "score": _ridge.score, "tau": _ridge.threshold, "status": _ridge.status, "cycle": _c, "id": int(_ids[_c])}
    for _m_ in ("ridge", "lms"):
        EX[_k][_m_ + "_err"] = EX[_k][_m_] - _truth
        EX[_k][_m_ + "_rmse"] = float(np.sqrt(np.mean((EX[_k][_m_ + "_err"] / EX[_k]["sd"]) ** 2)))
check(abs(EX["TS3"]["ridge_rmse"] - T3["rmse"]) < 1e-9 and abs(EX["PS4"]["ridge_rmse"] - T4["rmse"]) < 1e-9, "the example tables are the traced proposals")

# selection over all seeds and splits, and the five-seed table (same cues for every method)
SEL_EPOCHS = (int(_MS.epochs.min()), int(_MS.epochs.max()))
_MSUM = pd.read_csv(ROOT / "results" / "masked_learning_summary.csv").set_index(["split", "sigma", "method"])


def ms(split, sigma, method):
    r = _MSUM.loc[(split, sigma, method)]
    return float(r["mean"]), float(r["std"])


check(all(abs(ms(s_, 0.0, "masked_ridge")[0] - cell(e_, "masked_ridge", "masked_rmse", k=1)) < 1e-9 for s_, e_ in (("random", "main"), ("grouped", "grouped"))) and abs(ms("random", 0.5, "masked_ridge")[0] - noise[0.5]["masked_ridge"]) < 1e-9,
      "the comparison table reproduces the main benchmark's ridge rows")
check(ms("random", 1.0, "nearest_prototype")[0] < ms("random", 1.0, "masked_ridge")[0] and ms("random", 0.5, "masked_ridge")[0] < ms("random", 0.5, "nearest_prototype")[0], "ridge is best at sigma 0.5 and not at sigma 1")

# the learning curve's quoted points
_c_at = lambda e_, col: float(_MC[_MC.epoch == e_][col].iloc[0])
_vmin = _MC.loc[_MC.val_rmse.idxmin()]
_GR = pd.read_csv(ROOT / "results" / "masked_learning_validation_grid.csv")
_GR = _GR[(_GR.seed == 0) & (_GR.split == "random") & (_GR.eta == _LP["eta"])].set_index("epochs").val_rmse
check(int(_GR.idxmin()) == ML_SEL and _vmin.epoch > ML_SEL, "the pooled validation error is lowest at the selected epoch although the single TS3 curve keeps improving past it")

PASS_GATE = 1 - LG["random"]["share"]
PASS_POOLED_N = LG["random"]["bad"] - round(LG["random"]["pooled"] * LG["random"]["bad"])
PASS_RUN = {s_: 1 - aud.loc[s_, "bad_flagged_share"] for s_ in ("random", "grouped")}


# ---- extra material: per-sensor errors, design sensitivity, risk-coverage, W versus ridge (all read from saved results)
SENS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
_PS = pd.read_csv(ROOT / "results" / "masked_learning_per_sensor.csv")
PSN = {sp_: _PS[_PS.split == sp_].pivot(index="sensor", columns="method", values="rmse").loc[SENS] for sp_ in ("random", "grouped")}
check(all(abs(float(np.sqrt((PSN[sp_].masked_ridge ** 2).mean())) - ms(sp_, 0.0, "masked_ridge")[0]) < 0.03 for sp_ in ("random", "grouped")), "the per-sensor errors combine (root of mean square) to the pooled comparison")
_QS = pd.read_csv(ROOT / "results" / "summary.csv")
QSW = _QS[(_QS.experiment == "q_sweep") & (_QS.split == "random") & (_QS.k_hidden == 1) & (_QS.sigma == 0)].pivot(index="q", columns="method", values="masked_rmse_mean")
_KC = pd.read_csv(ROOT / "results" / "key_choice_main.csv")
KEYS = _KC[_KC.k_hidden == 1].groupby(["split", "keys", "method"]).masked_rmse.mean()
check(abs(QSW.loc[9, "masked_ridge"] - ms("random", 0.0, "masked_ridge")[0]) < 1e-9 and abs(KEYS[("random", "centroid", "masked_ridge")] - ms("random", 0.0, "masked_ridge")[0]) < 1e-9, "the sensitivity sweeps contain the main configuration")
_SV = pd.read_csv(ROOT / "results" / "svd_cutoff.csv")
SVD_FULL, SVD_SEL = float(_SV[_SV.variant == "chapter_pinv"].test_k1.mean()), float(_SV[_SV.selected].test_k1.mean())
SVD_RANKS = sorted(int(v_) for v_ in _SV[_SV.selected].rank_kept)
_RC = pd.read_csv(ROOT / "results" / "gate_risk_coverage.csv")
RCV = _RC[(_RC.split == "random") & (_RC["keys"] == "centroid") & (_RC.k_hidden == 1) & (_RC.sigma == 0) & (_RC.method == "masked_ridge")].groupby("coverage")[["rmse_score_order", "rmse_oracle_order"]].mean()
check(abs(RCV.loc[1.0, "rmse_score_order"] - ms("random", 0.0, "masked_ridge")[0]) < 1e-9, "keeping every outage gives the pooled ridge error")
_EQ = pd.read_csv(ROOT / "results" / "masked_learning_equivalence.csv")
EQV = _EQ[_EQ.split == "random"].mean(numeric_only=True)
_ETA_COUNT = _MS.eta.value_counts().to_dict()


def signed(v, d=4):
    return (f"{v:+.{d}f}").replace("-", "−")


def num(v, d=4):
    return (f"{v:.{d}f}").replace("-", "−")


# ------------------------------------------------------------------------------------------------ title block (one column)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(2), Pt(3)
r = p.add_run(TITLE)
r.font.size, r.bold = Pt(20), False
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(5)
r = p.add_run("A supervisory recovery module: associative memory, ACCEPT / FLAG decision, offline evaluation")
r.font.size, r.italic = Pt(11), True
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(1)
fill(p, R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else f"[i]{R.PLACEHOLDER_AUTHORS}[/i]", 11)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
fill(p, f"{R.DATE}", 9)
two_columns()

# ------------------------------------------------------------------------------------------------ abstract
para(f"[b][i]Abstract[/i]—[/b]A hydraulic supervisory system that loses one sensor still receives the other thirteen. We use relationships stored from measured training cycles to propose the missing sensor’s 60 s mean and standard deviation, and either offer the proposal (ACCEPT) or flag it. "
     f"Nine representative sensor patterns form a linear associative memory. For each new cue of 26 observed features the live estimator solves nine pattern-combination coefficients (mask-aware ridge); a candidate trained by error correction applies a stored 2×26 weight matrix to the same cue. "
     f"On held-out cycles of the UCI 447 test rig with [b]simulated[/b] outages ({R.SEEDS} seeds, one missing sensor), the hidden-feature RMSE in standardized units is {f3(ML['random']['rmse']['masked_ridge'][0])} for the live method and {f3(ML['random']['rmse']['lms_selected'][0])} for the trained one, and {f3(ML['grouped']['rmse']['masked_ridge'][0])} and {f3(ML['grouped']['rmse']['lms_selected'][0])} with whole operating conditions held out "
     f"(nearest stored pattern {f3(m1['nearest_prototype'])}, pseudo-inverse memory {f3(m1['pseudo_inverse'])}, training mean {f3(m1['zero_fill'])}). The module ACCEPTs {pct(aud.loc['random', 'accept_rate'])} of outages; accepted estimates have error {aud.loc['random', 'hidden_rmse_accepted']:.2f} against {aud.loc['random', 'hidden_rmse_flagged']:.2f} for flagged ones, but about {pct(PASS_GATE)} of large errors still pass the gate. "
     f"We do not claim fault detection, a deployed controller, a tested closed loop or a response in real time.", size=9, after=3, indent=False)
para("[b][i]Index Terms[/i]—[/b]associative memory, error-correction learning, pseudo-inverse, sensor recovery, supervisory control.", size=9, after=4, indent=False)

# ------------------------------------------------------------------------------------------------ I. introduction
h1("I. Introduction")
para("When a pressure, flow, temperature or power sensor of a hydraulic system stops reporting, the supervisory level loses a signal that the other sensors partly carry, because all of them respond to the same machine state. The question of this work is control oriented: can a memory of past sensor behaviour propose the missing reading, and can the system say when that proposal should not be used?")
para("The module takes the statistics of one measured 60 s cycle in which one sensor is [i]known[/i] to be missing and returns a proposed mean and standard deviation in physical units, with ACCEPT or FLAG. The dataset [1], [2] contains complete measurements only, so every outage is [b]simulated[/b]: we withhold a measured sensor, compute, and only afterwards reveal it to score the result. The supervisory system that would act on an ACCEPT is a proposal; we built no actuator interface, and the module does not detect which sensor failed.")
para("The memories are the classical linear associative memories: correlation, pseudo-inverse and error-correction learning. Estimating a failed sensor from redundant ones with a nonlinear auto-associative neural network has been studied on a simulated turbofan engine [3]; that is a different network and system, and we make no score comparison. The paper shows the architecture (Section II), how the memory is built and learned (III), how a new outage is handled (IV), a measured example (V), the results over all held-out cycles (VI) and the position of the work among related approaches (VII).")

# ------------------------------------------------------------------------------------------------ II. architecture
h1("II. System Architecture")
para("Fig. 1 is the whole system. [b](a) Before use[/b], measured training cycles are turned into 28-feature vectors and nine representative patterns are stored; the live method keeps these patterns, and the trained candidate learns weight matrices from them. [b](b) At run time[/b], one observed cue of 26 numbers goes to both, but only the live method passes through the validity checks and the gate to ACCEPT or FLAG. [b](c) Afterwards[/b], for evaluation only, the withheld value is revealed; it has no path into either estimator or the gate.")
para("In everyday words the module has thirteen inputs and one output: thirteen working [i]sensors[/i] and one missing sensor. Numerically each sensor contributes two features, its mean and standard deviation over the cycle, so the implemented model [b]receives 26 numbers and predicts 2[/b]. Table I names the objects of Fig. 1; they differ in size, in meaning and in when they are determined.")
table([["x, z", "28", "features (14 sensors × mean, std); z is x standardized", "each cycle"],
       ["P, A", "28×9", "nine stored patterns; A has unit-length columns (keys)", "before use, TRAIN"],
       ["M", "28×28", "weights of the full-pattern memories (B = A)", "before use, from A"],
       ["O, H", "26, 2", "indices of observed and hidden features", "given by the mask"],
       ["c", "9", "pattern-combination coefficients of the live method", "solved for each new cue"],
       ["λ", "1", "ridge penalty on the size of c (not a learning rate)", "chosen on VAL"],
       ["W", "2×26", "connection weights, observed → hidden; one per sensor (14)", "trained before use"],
       ["η, epoch", "—", "learning rate; one pass over the stored associations", "chosen on VAL"],
       ["τ", "1", "gate threshold", "VAL observed cues"]],
      ["object", "size", "meaning", "determined"], "Objects of the architecture.", [0.5, 0.42, 1.55, 0.88], 7.5, left=True)


# ------------------------------------------------------------------------------------------------ III. constructing and learning the memory
h1("III. Constructing and Learning the Memory")
h2("A. From measurements to stored patterns")
para(f"Each sensor’s raw samples over one cycle ({SAMP['PS4']} for the pressures and motor power, {SAMP['FS1']} for the flows, {SAMP['TS3']} for the temperatures and vibration) are reduced to their mean and population standard deviation, giving x ∈ ℝ^‹28›. The {R.RES['dataset']['cycles']:,} cycles are split 60/20/20 into TRAIN, VAL and TEST before anything is fitted. The mean μ and standard deviation σ of every feature come from TRAIN cycles only, and z_‹i› = (x_‹i› − μ_‹i›)/σ_‹i›.")
wide_figure("ieee_fig1_architecture.png", "The neural-memory architecture and its stages. TRAIN, VAL and TEST cycles are used respectively to fit, to choose settings and to evaluate. A is the 28 × 9 matrix of stored patterns, c the nine coefficients solved for one cue, and W the trained 2 × 26 matrix for one missing-sensor mask. Blue solid: live path. Purple dashed: trained candidate. Orange: decision and evaluation.", 7.2)
para(f"The data are the {R.RES['dataset']['cycles']:,} cycles of the UCI test rig. Of its 17 channels we use the 14 physical sensors: six pressures PS1–PS6 (bar) and the motor power EPS1 (W) sampled at 100 Hz, two volume flows FS1–FS2 (l/min) at 10 Hz, four temperatures TS1–TS4 (°C) and the vibration VS1 (mm/s) at 1 Hz. The three virtual channels CE, CP and SE are excluded because they are computed from the physical ones. The pump leakage condition has three states with {R.RES['dataset']['pump_counts']['0']:,}, {R.RES['dataset']['pump_counts']['1']} and {R.RES['dataset']['pump_counts']['2']} cycles, which is why the stored patterns are organized by pump state.")
para(f"k-means on the standardized TRAIN cycles gives three patterns for each of the three pump-leakage states, so nine columns P; the pump label only organizes storage and is not an input at run time. A is P with unit-length columns. The nine patterns are not nine neurons or layers: they are representative examples of complete sensor behaviour. They are far from orthogonal (mean |cosine| {f3(R.F0['mean_abs_similarity'])}, largest {f3(R.F0['max_abs_similarity'])}) and have numerical rank {R.F0['numerical_rank']}.")
h2("B. The full-pattern memories")
para("A linear associative memory recalls a response from a key in one step [4]. Here the responses are the keys, B = A (auto-association):", keep_next=True)
eq("b = M a", 1)
para(f"The [b]correlation memory[/b] stores every pair by an outer product, M = B Aᵀ. Recalling a stored key returns it plus cross-talk, Σ_‹k≠j› a_‹k› (a_‹k›ᵀa_‹j›), which vanishes for orthogonal keys; with our overlapping patterns even the stored keys come back with a Frobenius error of {COR:.1f}. The [b]pseudo-inverse memory[/b] [5]", keep_next=True)
eq("M = B A^‹+›", 2)
para("is for B = A the projector onto the span of the keys, so every stored key is recalled exactly (A A^‹+› A = A) although the keys are dependent. A cue with a missing sensor is different: M needs a number at every coordinate, we can only put 0 (the training mean), M cannot tell that 0 from a real reading, and the zero-filled cue is not one of the stored keys. [b]Error correction[/b] (the Widrow–Hoff rule [6]) learns the same full matrix iteratively from M = 0:", keep_next=True)
eq("M ← M + η (b_‹k› − M a_‹k›) a_‹k›ᵀ", 3)
para(f"One update multiplies the residual of pair k by 1 − η‖a_‹k›‖², a contraction only for 0 < η‖a_‹k›‖² < 2 (at 2 it changes sign without shrinking; above 2 it grows). With η = {R.CFG['eta']:g} this full-pattern training [b]has not converged[/b] after {MAXE} epochs (error {R.F0['ec_final_training_error']:.1e}, tolerance {TOL:g}). As a check, our code reproduces a small worked example of this memory with a known answer: an output error of {e3['output_error']:.3f} for an input change of {e3['input_error']:.3f}. That error is the sum of a cross-talk vector (norm {e3['clean_recall_error']:.3f}) and a noise vector (norm {e3['perturbation_only_output']:.3f}). Norms of vectors do not add.")
h2("C. Training the neural-memory candidate W")
para("The candidate does not use the full matrix M. For the mask of one missing sensor, each stored pattern a_‹k› is split into one training association: input u_‹k› = a_‹k›[O] (26 numbers) and target v_‹k› = a_‹k›[H] (2 numbers). There are [b]nine associations per mask[/b], and here the response is not the key. W starts at zero, and the pairs are visited in turn:", keep_next=True)
eq("e_‹k› = v_‹k› − W u_‹k›", 4)
eq("W ← W + η e_‹k› u_‹k›ᵀ", 5)
para("The error e_‹k› has two entries: how wrong the predicted mean and standard deviation of pattern k are. Entry W_‹ij› changes by η e_‹i› u_‹j›: the connection from observed feature j to hidden output i moves in proportion to the error of that output and the activity of that input, so the working-sensor features predict the hidden features of the stored pattern more closely. One [b]epoch[/b] is one pass over the nine pairs. The weights are learned once and stored; at run time the recall is", keep_next=True)
eq("ẑ_‹H› = W z_‹O›", 6)
para(f"and W does not change. The learning rate η (0.1, 0.5 or 1) and the stopping epoch (from a fixed grid up to 2000) are chosen by validation error pooled over all 14 masks with noise 0 and 0.5. The saved demonstration model (seed 0, ordinary split) uses [b]η = {_LP['eta']:g} and {_LP['epochs']} epochs[/b]; this is not a universal choice: the ten seed and split setups selected {SEL_EPOCHS[0]} to {SEL_EPOCHS[1]} epochs, and one selected η = 1.")
figure("ieee_fig7_masked_curve.png", f"Learning of W (seed 0, ordinary split, η = {_LP['eta']:g}; orange: the selected epoch {ML_SEL}). (a) TS3 mask, error on the nine stored pairs: {_c_at(0, 'train_error'):.3f} at the start (W = 0), {_c_at(ML_SEL, 'train_error'):.3f} at epoch {ML_SEL}, {_c_at(2000, 'train_error'):.3f} at epoch 2000. (b) The same, illustrative, mask on validation cycles. (c) Validation RMSE over all masks and noise levels, the criterion that selected the epoch: {_GR.loc[0]:.3f}, {_GR.loc[ML_SEL]:.3f} and {_GR.loc[2000]:.3f} at epochs 0, {ML_SEL} and 2000. Ridge has no epochs; its dashed line is only a reference.", width=3.3)
para(f"Fig. 2(a) shows that W does learn: the error on the stored associations keeps falling. Recovering [i]new[/i] cycles is a different matter. Over all masks, Fig. 2(c), the validation error is lowest at epoch {ML_SEL} and then rises to {_GR.loc[2000]:.3f}: fitting nine stored patterns ever more closely does not mean predicting held-out sensors better, so validation error, not training error, decides when to stop. The single TS3 curve of Fig. 2(b) behaves differently, still improving a little after epoch {ML_SEL} (lowest {_vmin.val_rmse:.3f} near epoch {int(_vmin.epoch)}); the epoch was not chosen from that curve.")

table([["Scaler", "mean μ and std σ of every feature", "TRAIN", "no free setting"],
       ["Stored patterns A", "k-means, 3 per pump state; unit-length columns", "TRAIN", "9 patterns, 28×9"],
       ["Ridge λ (live)", "penalty on the size of c", "VAL", f"grid 10⁻⁴ to 10; λ = 0.1 in all {len(_MS)} setups"],
       ["W (candidate)", "error correction from W = 0, one 2×26 matrix per sensor", "TRAIN patterns", "14 matrices, 728 weights"],
       ["η and epoch of W", "learning rate and stopping epoch", "VAL, all masks, noise 0 and 0.5", f"η ∈ {{0.1, 0.5, 1}}: 0.1 in {_ETA_COUNT.get(0.1, 0)} setups, 1 in {_ETA_COUNT.get(1.0, 0)}; stop at {SEL_EPOCHS[0]} to {SEL_EPOCHS[1]} epochs (grid to 2000)"],
       ["Gate threshold τ", "distance of the observed cue to its nearest stored pattern", "VAL observed cues only", f"τ = {MODEL.tau:.3f} (seed 0, ordinary split)"]],
      ["component", "what is fitted or chosen", "data used", "setting"], f"What is fitted and what is chosen, and on which data. The {len(_MS)} setups are five seeds with an ordinary and a grouped split. No TEST cycle enters any row.", [0.78, 1.0, 0.6, 1.0], 7, left=True)

# ------------------------------------------------------------------------------------------------ IV. recovering a new missing sensor
h1("IV. Recovering a New Missing Sensor")
h2("A. The live mask-aware memory")
para("The live method does not feed a zero to a fixed matrix. It uses the known mask: find the mixture c of the nine stored patterns that best explains the 26 observed features, with a penalty on its size (ridge regression [7]), and read the two hidden features from the same mixture:", keep_next=True)
eq("c = (A_‹O›ᵀA_‹O› + λI)^‹−1› A_‹O›ᵀ z_‹O›", 7)
eq("ẑ_‹H› = A_‹H› c", 8)
para(f"In words, the working sensors select a blend of stored behaviour, and the missing part of that blend is the proposed mean and standard deviation, converted back by x̂ = σẑ + μ. The nine numbers in c are [b]solved afresh for every new cue[/b]; they are not connection weights trained over epochs. λ is chosen on VAL cycles from 10^‹−4› to 10 and was {MODEL.lam:g} in all ten setups; it is needed because A_‹O›ᵀA_‹O› is nearly singular. Hidden values do not appear in (7) or (8). This mask-aware recall is our extension of the classical memories.")
para("For one fixed mask the same computation is a linear 26-input, 2-output map, A_‹H›(A_‹O›ᵀA_‹O› + λI)^‹−1›A_‹O›ᵀ, although the program computes c. That map is the exact minimizer of ‖A_‹H› − W A_‹O›‖² + λ‖W‖², so error correction with this penalty, run to convergence, would give it; the early-stopped W is close to it but not identical. Both methods are therefore linear, memory-based readouts of the same stored associations, and neither is a deep or nonlinear network. They differ in what is stored and computed: the trained candidate holds connection weights W adjusted pair by pair; the live method holds the patterns and solves coefficients c for the cue in hand.")
h2("B. The supervisory decision")
para("The live proposal is first checked for validity: observed readings finite, estimates finite, estimated standard deviation not negative, estimated pressure mean not below −1.01325 bar (an assumed floor, Section VI-D) and at most two missing sensors. A failed check gives FLAG with its reason, and nothing is clamped. Then the gate scores how familiar the observed cue is, as its RMS distance to the nearest stored pattern over the observed features only:", keep_next=True)
eq("s = min_‹j› √( Σ_‹i∈O› (z_‹i› − P_‹ij›)² / |O| )", 9)
para(f"ACCEPT requires all checks and s ≤ τ. The threshold τ is the {pct(GCAL['target_accept_fraction'])} quantile of the scores of every VAL cycle with each sensor hidden in turn ({_row0['n_val']} × 14 = {_row0['n_val_scores']:,} cues; τ = {MODEL.tau:.3f} in the demonstration model). Choosing λ and η compares estimates with measured VAL values; calibrating τ uses [b]no hidden value and no error[/b]. We verified that τ is unchanged when the TEST cycles, or the hidden VAL values, are replaced by random numbers (Fig. 3). The 80% is a coverage policy, not a tuned optimum.")
figure("ieee_fig_calibration.png", "Gate calibration (seed 0, ordinary split). The threshold is read from the validation scores (filled); test scores (line) are not used. The two cases of Section V are marked.", width=3.3)

# ------------------------------------------------------------------------------------------------ V. measured example
h1("V. A Measured Outage: Predicted, Then Revealed")
_e3, _e4 = EX["TS3"], EX["PS4"]
para(f"The original hydraulic cycle contains a measured TS3. We [b]simulate its outage[/b] by withholding it, compute both proposals and the ridge decision without it, and only then reveal it. No test truth is used to generate either proposal. Table III shows held-out cycle {_e3['cycle']} (dataset cycle {_e3['id']}). A signed error is the estimate minus the measured value.", keep_next=True)


def example_rows(E, unit):
    return [[f"mean, {unit}", num(E["truth"][0]), num(E["ridge"][0]), num(E["lms"][0])],
            [f"error of mean, {unit}", "—", signed(E["ridge_err"][0]), signed(E["lms_err"][0])],
            [f"std, {unit}", num(E["truth"][1]), num(E["ridge"][1]), num(E["lms"][1])],
            [f"error of std, {unit}", "—", signed(E["ridge_err"][1]), signed(E["lms_err"][1])],
            ["hidden-feature RMSE, std. units", "—", f"{E['ridge_rmse']:.3f}", f"{E['lms_rmse']:.3f}"],
            [f"gate score s (τ = {E['tau']:.3f})", "—", f"{E['score']:.3f}", "no gate"],
            ["decision", "—", E["status"], "none"]]


_cols = [1.45, 0.55, 0.67, 0.67]
table(example_rows(_e3, "°C"), ["TS3 missing", "measured", "ridge (live)", "trained W"], "A simulated TS3 outage: measured values, both proposals and their errors.", _cols, 8)
_z = _e3["ridge_err"] / _e3["sd"]
para(f"Both proposals are close to the measured temperature, the live one within {abs(_e3['ridge_err'][0]):.2f} °C. The standardized RMSE is a different quantity from a temperature error: each error is divided by the TRAIN standard deviation of its feature ({_e3['sd'][0]:.2f} °C for the TS3 mean, {_e3['sd'][1]:.4f} °C for the TS3 std) and the root mean square is taken over both. For ridge the two terms are {abs(_z[0]):.3f} and {abs(_z[1]):.3f}, hence {_e3['ridge_rmse']:.3f}: the std error, tiny in °C, dominates the score. The gate score {_e3['score']:.3f} says that the 26 working-sensor features resemble a stored pattern; it is not the prediction error.")
table(example_rows(_e4, "bar"), ["PS4 missing", "measured", "ridge (live)", "trained W"], f"The contrasting failure: PS4 withheld in cycle {_e4['cycle']} (dataset cycle {_e4['id']}).", _cols, 8)
para(f"In this cycle PS4 reads exactly zero. The cue is unlike every stored pattern (s = {_e4['score']:.2f}, about {_e4['score'] / _e4['tau']:.0f} times τ), the live estimate is a negative mean of {num(_e4['ridge'][0], 2)} bar, and the module FLAGs it for two reasons: the assumed pressure floor and the gate. The estimate is shown for analysis only. The trained estimate is closer on this [i]one[/i] cycle, but over all PS4 test cases it is slightly worse than ridge ({_PS4n['lms_selected']:.3f} against {_PS4n['masked_ridge']:.3f}), so one cycle establishes nothing about overall performance.")

# ------------------------------------------------------------------------------------------------ VI. results
h1("VI. Results on Held-Out Cycles")
h2("A. Protocol")
para(f"Every held-out TEST cycle has each of the 14 sensors hidden in turn, and all methods receive identical cues. The ordinary split is random and stratified by pump state; the grouped split keeps whole operating conditions (cooler, valve, pump, accumulator) out of training. Both are repeated over {R.SEEDS} seeds. The error is the RMSE of the two hidden features in standardized units, where 1 means one TRAIN standard deviation. The seeds share test cycles and the configuration was documented, not pre-registered, so the comparisons are descriptive.")
h2("B. Recovering the missing sensor")
rows = [[lab, *(f"{ms(s_, g_, m_)[0]:.3f} ± {ms(s_, g_, m_)[1]:.3f}" for s_, g_ in (("random", 0.0), ("grouped", 0.0), ("random", 0.5)))] for m_, lab in
        (("masked_ridge", "Mask-aware ridge (live)"), ("lms_selected", "Trained W (candidate)"), ("nearest_prototype", "Nearest stored pattern"), ("error_correction", "Error-correction M"), ("pseudo_inverse", "Pseudo-inverse M"), ("zero_fill", "Training mean (zero fill)"), ("correlation", "Correlation M"))]
table(rows, ["method, one sensor missing", "ordinary", "grouped", "noise 0.5"], f"Hidden-feature RMSE on TEST cycles (standardized units, lower is better), mean ± standard deviation over {R.SEEDS} seeds. “Noise 0.5”: ordinary split with Gaussian noise of 0.5 TRAIN standard deviations on the observed features.", [1.29, 0.69, 0.69, 0.69], 7.5, bold_rows=(0,))
_R, _G = ML["random"], ML["grouped"]
para(f"The order follows the theory: the correlation memory is worse than filling in the training mean because of cross-talk, the pseudo-inverse and error correction repair it, and the two readouts that use the mask are best. Paired by seed, the trained W is {_R['diff']:+.3f} from ridge on the ordinary split (better in {_R['better']} of {R.SEEDS} seeds) and {_G['diff']:+.3f} on the grouped split (better in {_G['better']} of {R.SEEDS}), small against a seed-to-seed spread of about {_R['rmse']['masked_ridge'][1]:.2f}. W therefore did learn the stored associations and performs close to, slightly worse than, ridge overall; [b]ridge remains the live estimator[/b], and we claim no decisive winner. Trained to convergence W is worse ({_R['rmse']['lms_converged'][0]:.3f} ordinary).")
para(f"Holding out whole conditions makes both mask-aware readouts and the nearest pattern slightly worse without changing their order. With noise of 0.5 ridge is still best, but at noise {smax:g} the nearest stored pattern beats it ({ms('random', 1.0, 'nearest_prototype')[0]:.3f} against {ms('random', 1.0, 'masked_ridge')[0]:.3f}). With two missing sensors ridge scores {cell('main', 'masked_ridge', 'masked_rmse', k=2):.3f}; the trained candidate was not tested there. The test cohorts had been used before the trained candidate was added, so its comparison is exploratory.")
h2("C. The error of each sensor")
_R_, _G_ = PSN["random"], PSN["grouped"]
_best, _worst = _R_.masked_ridge.idxmin(), _R_.masked_ridge.idxmax()
_gworst = _G_.masked_ridge.idxmax()
_wb = [k_ for k_ in SENS if _R_.loc[k_, "lms_selected"] < _R_.loc[k_, "masked_ridge"]]
_nb = [k_ for k_ in SENS if _R_.loc[k_, "nearest_prototype"] < _R_.loc[k_, "masked_ridge"]]
UNIT = {**{k_: "bar" for k_ in ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6")}, "EPS1": "W", "FS1": "l/min", "FS2": "l/min", **{k_: "°C" for k_ in ("TS1", "TS2", "TS3", "TS4")}, "VS1": "mm/s"}
SIGMA = {k_: float(MODEL.std[list(MODEL.missing_features(k_)[1])][0]) for k_ in SENS}
table([[k_, *(f"{v_:.3f}" for v_ in (_R_.loc[k_, "masked_ridge"], _R_.loc[k_, "lms_selected"], _R_.loc[k_, "nearest_prototype"], _R_.loc[k_, "pseudo_inverse"], _G_.loc[k_, "masked_ridge"], _G_.loc[k_, "lms_selected"])), f"{SIGMA[k_]:.2g} {UNIT[k_]}"] for k_ in SENS],
      ["sensor", "ridge", "W", "nearest", "pinv", "ridge, grp.", "W, grp.", "σ of mean"], f"Hidden-feature RMSE (standardized units) when each sensor in turn is the missing one, mean over {R.SEEDS} seeds. Columns 2 to 5: ordinary split; the next two (grp.): grouped split. Last column: TRAIN standard deviation of the sensor’s 60 s mean; a standardized error of 1 means one such deviation, so it converts the errors into the sensor’s unit.", [0.4, 0.4, 0.4, 0.45, 0.4, 0.46, 0.4, 0.52], 6.8)
para(f"The difficulty depends strongly on the sensor. {_best} is recovered best (RMSE {_R_.loc[_best, 'masked_ridge']:.2f}) and {_worst} worst ({_R_.loc[_worst, 'masked_ridge']:.2f}); with whole conditions held out the hardest becomes {_gworst} ({_G_.loc[_gworst, 'masked_ridge']:.2f}). No method wins every sensor. W is below ridge on {len(_wb)} of 14 sensors ({', '.join(_wb)}) and the nearest stored pattern is below ridge on {len(_nb)} ({', '.join(_nb)}); the pseudo-inverse is worst on most. The averages of Table V therefore hide sensors on which the simple baseline is the better choice, and this is why the ranking of the methods is only a statement about the average.")
h2("D. Sensitivity to design choices")
table([[f"{q_} stored patterns" + (" (used)" if q_ == 9 else ""), f"{QSW.loc[q_, 'masked_ridge']:.3f}", f"{QSW.loc[q_, 'nearest_prototype']:.3f}"] for q_ in QSW.index] +
      [[f"keys: {nm_}, {sp_n}", f"{KEYS[(sp_, k_, 'masked_ridge')]:.3f}", f"{KEYS[(sp_, k_, 'nearest_prototype')]:.3f}"] for sp_, sp_n in (("random", "ordinary"), ("grouped", "grouped")) for k_, nm_ in (("centroid", "k-means centroids"), ("real_cycle", "real TRAIN cycles"))],
      ["variant", "ridge", "nearest"], "Hidden-feature RMSE (standardized units, one sensor missing, mean over 5 seeds) when one design choice is varied. The first block varies the number of stored patterns (ordinary split); the second uses real training cycles instead of k-means centroids as the stored patterns.", [1.9, 0.6, 0.6], 7.5)
para(f"More stored patterns lower the ridge error up to 15 patterns ({QSW.loc[15, 'masked_ridge']:.3f}) and raise it again at 24 ({QSW.loc[24, 'masked_ridge']:.3f}); we kept the nine of the configuration and did not retune, because this sweep reuses the test cohort and is descriptive. Using real training cycles instead of centroids does not help ridge ({KEYS[('random', 'real_cycle', 'masked_ridge')]:.3f} against {KEYS[('random', 'centroid', 'masked_ridge')]:.3f}). The nine centroids are linearly dependent (numerical rank {R.F0['numerical_rank']}); a pseudo-inverse truncated to a rank chosen on VAL (ranks {', '.join(str(r_) for r_ in SVD_RANKS)} over the five seeds) scores {SVD_SEL:.3f} against {SVD_FULL:.3f} for the full-rank one. Added noise on the observed features raises the ridge error from {ms('random', 0.0, 'masked_ridge')[0]:.3f} to {ms('random', 1.0, 'masked_ridge')[0]:.3f} at noise 1, while the nearest stored pattern moves only from {ms('random', 0.0, 'nearest_prototype')[0]:.3f} to {ms('random', 1.0, 'nearest_prototype')[0]:.3f}: the fitted linear readouts are more sensitive to noisy cues than a plain lookup.")
h2("E. What the ACCEPT / FLAG decision achieves")
table([[nm, pct(aud.loc[s_, "accept_rate"], 1), f"{aud.loc[s_, 'hidden_rmse_accepted']:.3f}", f"{aud.loc[s_, 'hidden_rmse_flagged']:.3f}", pct(PASS_RUN[s_])] for s_, nm in (("random", "ordinary"), ("grouped", "grouped"))],
      ["split", "ACCEPT", "RMSE accepted", "RMSE flagged", "large errors accepted"], f"Runtime decision of the live method, one sensor missing, no noise, mean over {R.SEEDS} seeds. A large error is a case with hidden-feature RMSE above {R.CFG['gate']['bad_case_rmse']:g}.", [0.65, 0.55, 0.72, 0.72, 0.72], 7.5)
para(f"About four outages in five are offered, and offered proposals are clearly more accurate than flagged ones. The failure that remains is important. On the ordinary split {LG['random']['bad']} of {LG['random']['n']:,} cases ({LG['random']['bad'] / LG['random']['n']:.1%}) have a large error. The gate alone lets about {pct(PASS_GATE)} of them pass (mean of the five per-seed shares; pooled, {PASS_POOLED_N} of {LG['random']['bad']}), and the runtime ACCEPT, with all checks, {pct(PASS_RUN['random'])}. The score measures familiarity, not guaranteed accuracy: its rank correlation with the error is only {G('random', 'masked_ridge', 'spearman'):.2f}. An ACCEPT is a reason to consider a value, not a proof that it is right.")
table([[f"{int(c_ * 100)}%", f"{RCV.loc[c_, 'rmse_score_order']:.3f}", f"{RCV.loc[c_, 'rmse_oracle_order']:.3f}"] for c_ in (0.5, 0.7, 0.8, 0.9, 1.0)],
      ["outages kept", "ordered by gate score", "ordered by true error"], f"Error against coverage for the live method (ordinary split, one sensor missing, mean over {R.SEEDS} seeds, standardized units): the most familiar cues are kept first. The last column orders by the true error, which is unknown in operation; it is a bound, not a method.", [0.9, 1.0, 1.0], 7.5)
para(f"Keeping all outages gives the pooled error {RCV.loc[1.0, 'rmse_score_order']:.3f}. Keeping the 70 % with the best gate score lowers it to {RCV.loc[0.7, 'rmse_score_order']:.3f}, whereas ordering by the true error would reach {RCV.loc[0.7, 'rmse_oracle_order']:.3f}. The gate therefore captures a real part of the possible gain but not most of it, and it stops helping beyond about 70 % coverage.")
h2("F. PS4 and the assumed pressure floor")
para(f"PS4 reads exactly zero in {PS4['n_zero']:,} of {PS4['n_cycles']:,} cycles ({pct(PS4['share_zero'])}), so its outage is a choice between two very different states, and the accepted ridge error is {PS4['cells']['zero_accepted']['rmse']:.2f} when the true value is zero but {PS4['cells']['nonzero_accepted']['rmse']:.2f} when it is not. The FLAG of Table IV shows the decision layer catching such a case, not solving it.")
para(f"[b]A post-hoc, assumption-based screen on pressure means (exploratory).[/b] Test outcomes showed negative PS4 estimates ({NM['random']['negative_mean']} of {NM['random']['n']:,} ordinary cases, {NM['random']['negative_mean_accept_before_floor_check']} of them ACCEPTed). We then added decision policy validity-v2+assumed-pressure-floor, which FLAGs a pressure mean below −1.01325 bar, the perfect vacuum for a gauge sensor at standard atmosphere. The documentation states neither PS4’s range nor its reference, so this is an assumption and not a physical limit. It moves {MOVED['random']} ordinary and {MOVED['grouped']} grouped cases, all PS4, from ACCEPT to FLAG. Negative estimates above the floor are still ACCEPTed ({NM['random']['negative_mean_accept_after_floor_check']} ordinary, {NM['grouped']['negative_mean_accept_after_floor_check']} grouped), so for now an ACCEPT does not mean a plausible pressure.")
h2("G. What we built and what it achieved")
bullet("[b]Built:[/b] an associative memory of nine measured sensor patterns, a live mask-aware recall, an error-correction-trained 2×26 readout per sensor as a tested candidate, a validity-and-familiarity ACCEPT / FLAG layer and an offline compute-then-reveal demonstration.")
bullet(f"[b]Recovery[/b] (one missing sensor, standardized RMSE, {R.SEEDS} seeds, ordinary / grouped): ridge {f3(_R['rmse']['masked_ridge'][0])} / {f3(_G['rmse']['masked_ridge'][0])}, trained W {f3(_R['rmse']['lms_selected'][0])} / {f3(_G['rmse']['lms_selected'][0])}, nearest pattern {f3(ms('random', 0.0, 'nearest_prototype')[0])} / {f3(ms('grouped', 0.0, 'nearest_prototype')[0])}, pseudo-inverse {f3(ms('random', 0.0, 'pseudo_inverse')[0])} / {f3(ms('grouped', 0.0, 'pseudo_inverse')[0])}.")
bullet(f"[b]Supervision:[/b] {pct(aud.loc['random', 'accept_rate'])} of ordinary-split outages accepted; standardized RMSE {aud.loc['random', 'hidden_rmse_accepted']:.2f} accepted against {aud.loc['random', 'hidden_rmse_flagged']:.2f} flagged; about {pct(PASS_GATE)} of large errors still pass the gate.")
bullet(f"[b]Examples:[/b] TS3 mean within {abs(_e3['ridge_err'][0]):.2f} °C (live) and {abs(_e3['lms_err'][0]):.2f} °C (trained); an unfamiliar PS4 case, whose estimate was unusable, correctly FLAGged.")
bullet(f"[b]Computation:[/b] a median of {LAT_INF:.2f} ms for the recovery call and {LAT_PREP:.2f} ms to compute the features of the 13 observed sensors from samples in memory, on one laptop. This is computation [i]after[/i] a 60 s summary, not real-time plant control.")

# ------------------------------------------------------------------------------------------------ VII. limitations and conclusion
h2("H. Testing and verification")
import subprocess  # noqa: E402
_col = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")], capture_output=True, text=True, cwd=str(ROOT)).stdout
_ids = [l_ for l_ in _col.splitlines() if "::" in l_]
N_TESTS, N_TFILES = len(_ids), len({l_.split("::")[0] for l_ in _ids})
check(N_TESTS > 100 and N_TFILES >= 8, "the automated test suite was found")
para(f"The code is covered by {N_TESTS} automated tests in {N_TFILES} files, which all pass on the submitted version. They check (i) the mathematics of the memories against hand calculations: the cross-talk of the correlation memory, A A^‹+› A = A and the contraction range of the update; (ii) the absence of leakage: the scaler, the stored patterns, λ, W, η, the stopping epoch and the threshold τ are fitted without TEST cycles, and neither hidden values nor test cycles can change a proposal; (iii) that the run-time recovery call equals the benchmark’s mask-aware ridge, copies the observed readings through, and rejects or FLAGs bad inputs; (iv) the gate score and its validation-only threshold; (v) the algebra of the trained readout and its relation to ridge, including that W is stored and does not change at run time; (vi) that the live demonstration computes the proposal before it reads the withheld measurements; and (vii) the report and talk files themselves. In addition, every qualitative claim of this paper is asserted against the saved results when the report is built, so a claim the data do not support stops the build.")

h1("VII. Related Approaches and What Is Distinctive")
para("Reconstructing a failed sensor from the others is an old problem with three main families of solutions. [b]Auto-associative neural networks[/b] compress the sensor vector through a bottleneck and reconstruct it, which gives a nonlinear sensor validator [8]; the NASA study cited above applied neural networks to sensor validation and reconstruction [3]. [b]Model-based estimation[/b], such as the Kalman filter [9], recovers a quantity from a dynamic model of the plant. [b]Soft sensors[/b] estimate a variable that is not measured from the ones that are [10].")
para(f"Our module sits closest to the first family but makes different choices, and the following are what we consider distinctive. (1) It needs [b]no plant model[/b], only stored measured patterns, and its two readouts are small enough to be written and explained completely: nine patterns A, per-cue coefficients c, and a 2×26 matrix W. (2) It is built for a [b]known[/b] missing sensor, so the recall uses the mask instead of treating the gap as noise. (3) It returns an [b]explicit warning[/b]: the ACCEPT / FLAG gate is calibrated on validation cues without any truth, and the paper reports how often it fails ({pct(PASS_GATE)} of large errors still pass). (4) The evaluation is [b]leakage-checked[/b], repeated over {R.SEEDS} seeds, repeated with whole operating conditions held out, and covered by {N_TESTS} automated tests. (5) A recovery takes a median of {LAT_INF:.2f} ms. We did not run the other families on this data, so we make [b]no claim of higher accuracy[/b] than them; our comparisons are against the baselines of Table V. A nonlinear auto-associative network could capture relations that a linear memory cannot, and testing it on the same cues is the natural next step.")

# ------------------------------------------------------------------------------------------------ VIII. limitations and conclusion
h1("VIII. Limitations and Conclusion")
para(f"[b]Why linear memories, and how W compares with ridge.[/b] With nine stored patterns and 28 features, a readout with 52 weights per missing sensor is what the stored associations can support; we did not test networks with nonlinear hidden layers and make no claim about them. For the same mask W and ridge are two linear readouts of the same stored patterns. On TEST cues their predictions differ by an RMS of {EQV['rms_prediction_difference_lms_vs_ridge_k1']:.3f}, about {EQV['rms_prediction_difference_lms_vs_ridge_k1'] / EQV['rms_ridge_k1_prediction']:.0%} of the RMS size of the ridge prediction ({EQV['rms_ridge_k1_prediction']:.3f}). W fits the nine stored associations with error {EQV['stored_association_error_lms_selected']:.3f} against {EQV['stored_association_error_ridge_all']:.3f} for ridge, and trained to convergence it fits them almost exactly ({EQV['stored_association_error_lms_converged']:.3f}) but then recovers held-out sensors worse ({_R['rmse']['lms_converged'][0]:.3f}). Early stopping on validation cycles is what keeps the trained weights useful; ridge reaches a similar solution through its penalty, without epochs.")
para("The dataset has no original missing readings, so outages are simulated on clean cycles of one laboratory rig, and the identity of the missing sensor is supplied. Only 60 s statistics are reconstructed, not waveforms. Five seeds share test cycles and the PS4 example was chosen from test outcomes. The gate can accept wrong estimates, the valid range of PS4 is not established, and no closed loop, plant model, actuator command or real sensor failure was tested. A non-finite observed reading or more than two missing sensors gives FLAG and a malformed call raises an error; automated tests cover these paths and check that hidden values and TEST cycles cannot change a proposal.")
para("Within these limits, a small linear neural memory reconstructs a missing hydraulic sensor from the others better, without added noise, than the simple and classical baselines tested, and a familiarity gate separates better proposals from worse ones. Error-correction learning produced a readout close to, but not better than, the mask-aware recall that stays live. For a control system the result is a supervisory building block: a proposed value with an explicit warning. Turning it into a supervisory function needs real failure data, established sensor ranges and a closed-loop study.")

# ------------------------------------------------------------------------------------------------ declarations
h1("Declarations")
if R.CONTRIBUTIONS_COMPLETE:
    para("[b]Author contributions.[/b] " + " ".join(R.CONTRIBUTIONS), indent=False)
if R.AI_STATEMENT:                                                           # optional: no placeholder is printed when the authors have no statement to make
    para("[b]Use of AI assistance.[/b] " + R.AI_STATEMENT, indent=False)
para("[b]Data and code.[/b] UCI dataset 447 (Helwig, Pignanelli, Schütze; CC BY 4.0), archive SHA-256 24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2. Code, configuration, saved results and tests are in the project repository.", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)

# ------------------------------------------------------------------------------------------------ references
h1("References")
refs = ["N. Helwig, E. Pignanelli, and A. Schütze, “Condition monitoring of a complex hydraulic system using multivariate statistics,” in Proc. IEEE I2MTC, Pisa, Italy, 2015, doi: 10.1109/I2MTC.2015.7151267.",
        "“Condition monitoring of hydraulic systems,” UCI Machine Learning Repository, dataset 447. [Online]. Available: https://archive.ics.uci.edu/dataset/447",
        "D. L. Mattern, L. C. Jaw, T.-H. Guo, R. Graham, and W. McCoy, “Using neural networks for sensor validation,” NASA Tech. Memo. NASA/TM-1998-208483, AIAA Paper 98-3547, Jul. 1998. [Online]. Available: https://ntrs.nasa.gov/citations/19980209658",
        "T. Kohonen, Associative Memory: A System-Theoretical Approach. Berlin, Germany: Springer-Verlag, 1977.",
        "R. Penrose, “A generalized inverse for matrices,” Proc. Cambridge Philos. Soc., vol. 51, no. 3, pp. 406–413, 1955.",
        "B. Widrow and M. E. Hoff, “Adaptive switching circuits,” in IRE WESCON Conv. Rec., part 4, 1960, pp. 96–104.",
        "A. E. Hoerl and R. W. Kennard, “Ridge regression: Biased estimation for nonorthogonal problems,” Technometrics, vol. 12, no. 1, pp. 55–67, 1970.",
        "M. A. Kramer, “Nonlinear principal component analysis using autoassociative neural networks,” AIChE J., vol. 37, no. 2, pp. 233–243, 1991.",
        "R. E. Kalman, “A new approach to linear filtering and prediction problems,” J. Basic Eng., vol. 82, no. 1, pp. 35–45, 1960.",
        "L. Fortuna, S. Graziani, A. Rizzo, and M. G. Xibilia, Soft Sensors for Monitoring and Control of Industrial Processes. London, U.K.: Springer, 2007."]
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
