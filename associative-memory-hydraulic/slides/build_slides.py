"""Builds slides/presentation ai based.pptx (the authors' name for the final navy deck): the NAVY version of the 11-slide, 10:00 main talk (10 minutes with the live demo, well under 12:00).
The earlier light version is slides/build_slides_light.py -> presentation.pptx (unchanged); the technical backup is slides/build_backup.py -> presentation_backup.pptx.
Run: python slides/navy_figures.py && python slides/build_slides.py

Every number comes from results/ through report/claims.py and report/livenums.py (qualitative claims are asserted against the data first); the diagrams and charts come from slides/navy_figures.py, drawn on
the slide's own navy so no white rectangles appear. The builder checks that no text box is estimated to overflow and that every picture stays on the slide. Names and date come from
project_meta.json and are never invented. The cover shows only the title, the subtitle, the names and a small conceptual node motif (the course line, the PENDING date box and the bottom scope sentence were removed by the authors on purpose).

What is on the slides is only what can be explained aloud; derivations, qualifications, commands and fallback file names are in the speaker notes ("TECHNICAL POINTS AND IF ASKED") and in TECHNICAL_DEFENSE_GUIDE.md.

Speaking route (Loutchiana: slides 1-6, Charbel: slides 7-11 and the live demo; the notes carry the same times; TECHNICAL_DEFENSE_GUIDE.md section 9 repeats this table and a test keeps them equal):
   0:00 1 title  0:20 2 problem  1:00 3 solution  1:50 4 architecture  3:00 5 memory neural networks  4:00 6 mask-aware reconstruction   (Loutchiana)
   5:10 7 decision logic  6:00 8 simulation protocol  6:40 9 LIVE DEMO  8:15 10 evidence and failure  9:25 11 conclusion  -> 10:00   (Charbel)
"""
import datetime as dt
import re as _re
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))
sys.path.insert(0, str(HERE))

import resultdata as R  # noqa: E402
from claims import *  # noqa: E402,F401,F403
from livenums import FLOOR, GCAL, HELD, LG, LIVE, MODEL, NM, PS4  # noqa: E402
import recovery as REC  # noqa: E402
import navykit as K_  # noqa: E402
from navykit import AMBER, BG, CYAN, INK, MUTED, PANEL, PANEL_HI, SLATE, DEEP, callout, card, notes, picture, slide, text  # noqa: E402

OUT_NAME = "presentation ai based.pptx"
prs = K_.prs
cp = prs.core_properties
TITLE = "Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems"
cp.title = TITLE
cp.author = R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else ""
cp.last_modified_by, cp.subject, cp.keywords = "", "Memory neural networks, AI Based Control Systems", "associative memory, sensor recovery, supervisory control"
cp.created = cp.modified = dt.datetime.now()
cp.comments = "Built by slides/build_slides.py (navy theme) from results/"

L3, L4 = LIVE["TS3"], LIVE["PS4"]
etas, fe = list(ec_h.keys()), curve_final
CAL = next(r for r in GCAL["rows"] if r["split"] == "random" and r["seed"] == 0)
check(abs(CAL["tau"] - L3["res"].threshold) < 1e-12, "the calibration record is the demo model's threshold")
check(abs(e3["clean_recall_error"] + e3["perturbation_only_output"] - e3["output_error"]) > 0.003, "the two part-norms do not add up to the total norm")
MINUS = lambda v: str(v).replace("-", "−")  # noqa: E731
SH = {"A": "Loutchiana", "B": "Charbel"}               # A: slides 1-6, B: slides 7-11 and the live demo
LAMBDA = sorted({f["lambda"] for f in R.FACTS_ALL})[0]

# the large-error numbers of slide 10: ordinary split, mask-aware ridge, one hidden sensor, no noise, pooled over the five seeds
BAD, NCASE = LG["random"]["bad"], LG["random"]["n"]
PASS_SHARE = 1 - LG["random"]["share"]                                  # mean of the per-seed shares of large errors that the gate lets through (the value used in the report and the guide)
PASS_POOLED = 1 - LG["random"]["pooled"]                                # the same share pooled over all cases of the five seeds
check(BAD == 814 and NCASE == 30940 and round(100 * PASS_SHARE) == 38 and round(100 * PASS_POOLED) == 37, "814 of 30,940 cases had a large error; 38% (per-seed mean) / 37% (pooled) of them passed the gate")
PASS_N = BAD - round(LG["random"]["pooled"] * BAD)
ERR_TS3 = (L3["est"].mean - L3["truth"][0])


import pandas as pd  # noqa: E402
_ML = pd.read_csv(HERE.parent / "results" / "masked_learning_runs.csv")
_mlw = {sp_: _ML[(_ML.split == sp_) & (_ML.sigma == 0.0)].pivot(index="seed", columns="method", values="masked_rmse") for sp_ in ("random", "grouped")}
LMS_R, LMS_G = float(_mlw["random"].lms_selected.mean()), float(_mlw["grouped"].lms_selected.mean())
LMS_BETTER_R, LMS_BETTER_G = int((_mlw["random"].lms_selected < _mlw["random"].masked_ridge).sum()), int((_mlw["grouped"].lms_selected < _mlw["grouped"].masked_ridge).sum())
LMS_CONV_R = float(_mlw["random"].lms_converged.mean())
LMS_RIDGE_R, LMS_RIDGE_G = float(_mlw["random"].masked_ridge.mean()), float(_mlw["grouped"].masked_ridge.mean())
check([round(v, 3) for v in (LMS_RIDGE_R, LMS_R, LMS_RIDGE_G, LMS_G)] == [0.461, 0.465, 0.467, 0.474], "slide 10 compares ridge 0.461 vs trained 0.465 (ordinary) and 0.467 vs 0.474 (grouped)")
check(abs(float(_mlw["random"].masked_ridge.mean()) - m1["masked_ridge"]) < 1e-9, "the exploratory experiment reproduces the saved ridge number")


sys.path.insert(0, str(HERE.parent / "demo"))
import live_demo as LD  # noqa: E402
_RP = LD.replay_rows(LD.LiveSession(*LD.load_bundle()))          # the real offline replay (the same rows the slide-8 figure shows)
_RP_ACC, _RP_FLAG = sum(r["status"] == "ACCEPT" for r in _RP), sum(r["status"] == "FLAG" for r in _RP)
check(len(_RP) == 8 and (_RP_ACC, _RP_FLAG) == (7, 1), "the saved offline replay: eight cases, 7 ACCEPT and 1 FLAG")
_LRN = {k: REC.learned_estimate(MODEL, REC.cycle_cue(HELD[c], MODEL.missing_features(k)[1]), k) for k, c in (("TS3", 405), ("PS4", 0))}
_LRN_RMSE = {k: float(np.sqrt(np.mean(((_LRN[k].repaired[list(MODEL.missing_features(k)[1])] - LIVE[k]["truth"]) / MODEL.std[list(MODEL.missing_features(k)[1])]) ** 2))) for k in _LRN}
_PSN = pd.read_csv(HERE.parent / "results" / "masked_learning_per_sensor.csv")
_PSN = _PSN[(_PSN.split == "random") & (_PSN.sensor == "PS4")].set_index("method").rmse
check(abs(_LRN["TS3"].mean - 38.79) < 0.005 and abs(_LRN_RMSE["PS4"] - 0.603) < 0.001, "the trained comparison on the two demo cues is the one the scripts quote")


def note(slide_, who, t0, text_):
    notes(slide_, f"[{t0}, {SH[who] if who in SH else who}]  {text_}")


# ==================================================================================================== 1 title (0:00-0:20, A)
s = K_.bare_slide()
bar = s.shapes.add_shape(K_.MSO_SHAPE.RECTANGLE, K_.Inches(0.8), K_.Inches(1.25), K_.Inches(1.6), K_.Inches(0.07))
bar.fill.solid(); bar.fill.fore_color.rgb = CYAN; bar.line.fill.background()
text(s, TITLE, 0.8, 1.45, 11.8, 2.0, size=40, color=INK, bold=True, bullet=False, name="s1 title")
text(s, "A supervisory recovery module: associative-memory reconstruction of a known missing sensor, with an ACCEPT / FLAG decision", 0.8, 3.5, 11.8, 1.1, size=22, color=MUTED, bullet=False, name="s1 sub")
if R.AUTHORS == R.PLACEHOLDER_AUTHORS:
    text(s, "PENDING: " + R.PLACEHOLDER_AUTHORS, 0.8, 4.75, 11.8, 0.6, size=20, color=AMBER, bold=True, bullet=False, name="s1 authors")
else:
    text(s, R.AUTHORS, 0.8, 4.75, 11.8, 0.6, size=22, color=CYAN, bold=True, bullet=False, name="s1 authors")
# the course line, the PENDING date box and the bottom amber sentence were removed by the authors and must not return
K_.node_motif(s, 9.15, 5.5, 3.45, 1.5, n_in=5, n_out=4, missing=2, name="Cover motif: single-layer weighted links (conceptual)")
if R.DATE == R.PLACEHOLDER_DATE:
    print("NOTE: the submission date is still empty in project_meta.json; the cover no longer shows a date box.")
note(s, "A", "0:00-0:20", "Introduce the project: Memory Neural Networks, applied to AI Based Control Systems. One sentence: when a hydraulic sensor is known to be missing, can a memory of typical machine patterns propose its value and say whether to trust it. "
     "Say both names and who covers what: Loutchiana covers slides 1 to 6 (the problem, the solution, the architecture, the three Chapter 2 memories and the mask-aware reconstruction); Charbel covers slides 7 to 11 (the decision, the test protocol, the live demo, the evidence and the conclusion) and runs the live demo. "
     "The picture in the lower right is only conceptual artwork: inputs on the left linked to outputs on the right by weighted connections, with one amber node for the unavailable sensor. It is not a diagram of the 14 sensors.")

# ==================================================================================================== 2 problem (0:20-1:05, A)
s = slide("A sensor reading is unavailable", "The missing sensor is known; can we offer a value that a control workflow can trust?")
picture(s, "navy_problem.png", 0.45, 1.7, 12.4, 4.0)
card(s, "In scope", ["A known missing sensor; outages simulated on real measurements"], 0.5, 5.9, 5.0, 1.3, size=17, edge=CYAN, name="s2 scope")
card(s, "Out of scope", ["Finding which sensor failed · commanding actuators · closed-loop control"], 5.7, 5.9, 7.1, 1.3, size=17, edge=SLATE, title_color=MUTED, dashed=True, name="s2 out")
note(s, "A", "0:20-1:00", "A hydraulic rig has 14 physical sensors. In this cycle TS3 does not report, and we know it is TS3: the missing sensor is an input to our module, we do not detect it. "
     "A control workflow that lost a reading has two acceptable options: a value it can trust or a clear warning. A silent guess is not acceptable. State the scope early: no failed-sensor detection, no actuator commands, no closed loop. "
     "The data are real 60-second measurements of a laboratory test rig; they contain no missing values, so every outage in our tests is simulated.")

# ==================================================================================================== 3 solution (1:05-2:00, A)
s = slide("Our solution: reconstruct, then ACCEPT or FLAG", "Known outage → stored patterns → proposed reading → ACCEPT / FLAG → offline reveal")
picture(s, "navy_idea.png", 0.45, 1.7, 12.4, 3.9)
# the "Stored memory" box of the picture spans x 3.08-5.80 in, y 2.23-3.84 in; its text sits high so that a tiny weighted-link icon (no hidden layer) fits in the strip below it
K_.node_motif(s, 3.99, 3.36, 0.9, 0.38, n_in=3, n_out=3, node_d=0.1, name="Stored-memory icon: weighted links, no hidden layer")
callout(s, [{"text": "A fixed memory expects a complete input.", "size": 26}, {"text": "Mask-aware recall uses the working sensors.", "size": 26}], 0.6, 5.8, 12.1, 1.4, size=26, name="s3 callout")
note(s, "A", "1:00-1:50", "The whole story in one chain: a known sensor outage, the stored neural-memory patterns read through the observed sensors, a proposed reading, ACCEPT or FLAG, and then an offline reveal of the measured value to score it. The idea before the equations: the module stores typical patterns of the machine, learned from past cycles. For a new cycle, the 13 working sensors form a partial cue; the stored patterns that match them tell what the missing sensor usually reads. "
     "The output has two parts: a proposed value and a decision, ACCEPT or FLAG. A supervisor would use the value only on ACCEPT; that supervisory system is proposed, we did not build it. "
     "The slide says the concept in plain words: a fixed associative memory expects a complete input, and mask-aware recall uses the working sensors. Be precise about the course link, and keep two things apart. The course material is Chapter 2, single-layer networks, and the memory is the linear associative memory b = M a with a fixed matrix M. Fixed-matrix recall is in that chapter, and Chapter 2 does discuss recall from partial or noisy cues. The difficulty in our setting is different: a missing sensor has to be filled with some number, and a zero-filled coordinate can look like a real measured zero, so M cannot know which coordinates are missing. Our mask-aware recall is an extension: for each cue we solve a small ridge problem over the observed coordinates only, "
     "c = (A_O^T A_O + lambda I)^-1 A_O^T z_O, then read the hidden coordinates from the same mixture, z_H = A_H c. It is a closed-form solve per cue, not one fixed matrix, and there is no iterative training at run time. The small node-and-link icon in the Stored memory box is a linear associative memory: weighted links from inputs to outputs, no hidden layer.")

# ==================================================================================================== 4 how the module works (1:50-3:00, A): editable shapes, no picture
s = slide("How the recovery module works")
BLUE = K_.rgb("7FA8FF")
text(s, "BEFORE USE: stored once", 0.55, 1.2, 8.0, 0.55, size=18, color=MUTED, bold=True, bullet=False, name="s4 label1")
K_.node(s, "Nine stored sensor patterns", 0.55, 1.75, 3.95, 1.05, size=24, fill=PANEL_HI, edge=CYAN, bold=True, name="s4 patterns")
K_.node(s, "Trained-memory weights", 4.69, 1.75, 3.95, 1.05, size=24, fill=DEEP, edge=BLUE, dashed=True, name="s4 weights")
K_.node(s, "Fixed scale and decision settings", 8.83, 1.75, 3.95, 1.05, size=24, fill=DEEP, edge=SLATE, name="s4 settings")
text(s, "FOR ONE KNOWN OUTAGE", 0.55, 2.95, 8.0, 0.55, size=18, color=MUTED, bold=True, bullet=False, name="s4 label2")
K_.node(s, "Working sensors + mask", 0.55, 3.55, 3.5, 1.2, size=24, fill=DEEP, edge=CYAN, name="s4 cue")
K_.node(s, "Mask-aware ridge proposal", 4.85, 3.55, 4.0, 1.2, size=24, fill=PANEL_HI, edge=CYAN, bold=True, lw=3.0, name="s4 ridge")
K_.node(s, "ACCEPT / FLAG", 9.65, 3.55, 3.1, 1.2, size=26, fill=CYAN, edge=CYAN, color=BG, bold=True, name="s4 decision")
K_.arrow(s, 4.1, 4.175, 4.8, 4.175, color=CYAN, name="s4 arrow 1")
K_.arrow(s, 8.9, 4.175, 9.6, 4.175, color=CYAN, name="s4 arrow 2")
K_.arrow(s, 2.3, 4.75, 2.3, 5.6, color=BLUE, dashed=True, head=False, name="s4 branch line")
K_.arrow(s, 2.3, 5.6, 4.8, 5.6, color=BLUE, dashed=True, name="s4 branch arrow")
K_.node(s, [{"text": "Trained-memory estimate", "size": 22, "bold": True}, {"text": "for comparison · no decision of its own", "size": 18, "color": MUTED}], 4.85, 4.95, 5.2, 1.3, size=22, fill=DEEP, edge=BLUE, dashed=True, name="s4 trained")
K_.node(s, "Offline reveal: the measured hidden value is read only after the decision", 0.55, 6.45, 12.2, 0.75, size=20, fill=BG, edge=AMBER, dashed=True, color=INK, name="s4 reveal")
note(s, "A", "1:50-3:00", "Walk the picture top to bottom; every box is an editable shape. BEFORE USE, three things are stored once and fixed at run time. The nine stored sensor patterns are the unit-length keys A, found by k-means on training cycles, three per pump state (RecoveryModel.A and .P). The trained-memory weights are one 2 x 26 matrix W per sensor (RecoveryModel.learned), learned on the stored training pairs with the Chapter 2 error-correction rule; the learning rate and the stopping epoch were chosen on validation cycles. They are a tested comparison, not part of the decision. "
     "The fixed scale and decision settings are the scaler (mean and standard deviation of the 28 features, from 1,323 training cycles), the ridge parameter lambda = 0.1, the gate threshold tau = 0.464 and the validity policy, the last three chosen on validation cycles. "
     "FOR ONE KNOWN OUTAGE, one 60-second cycle: the raw samples become 28 features (mean and standard deviation of each of 14 sensors); the outage mask marks the known missing sensor's two features as NaN; the observed coordinates are standardized with the stored scaler. That gives ONE observed cue z_O. The cue goes to the mask-aware ridge: recover() reconstructs the missing values from the observed coordinates only, scores the cue against the nearest stored pattern and applies the validity policy, and outputs the proposal with ACCEPT or FLAG. "
     "The small blue branch: learned_estimate() applies the stored weights to the SAME cue, z-hat_H = W z_O. It has no decision gate of its own; it is only compared. Only the ridge carries ACCEPT or FLAG. "
     "The amber footer is evaluation only: the outage is simulated, and only after the decision does the offline reveal read the measured hidden value to score the estimates; the hidden measurement never enters either path. The supervisory system that would use ACCEPT is proposed, not built. "
     "Technical points Loutchiana must be able to explain: what is stored and fitted on which split (train: patterns, scaler, weights; validation: lambda, tau, learning rate, stopping epoch); standardize, then reconstruct, then decide; why nothing hidden is used at run time; that only the ridge decides.")

# ==================================================================================================== 5 memory neural networks (3:00-4:00, A)
s = slide("Memory neural networks: three learning rules", "Associative memory: keys A, responses B, recall b = M a")
cw5, ch5, ct5 = 4.0, 3.3, 1.8
card(s, "Correlation", [{"text": "M = B A^{T}", "size": 34, "bold": True, "space": 14}, {"text": "Overlapping patterns cause cross-talk", "size": 24}], 0.45, ct5, cw5, ch5, size=22, name="s5 card1")
card(s, "Pseudo-inverse", [{"text": "M = B A^{+}", "size": 34, "bold": True, "space": 14}, {"text": "For B = A, stored keys recall exactly; a damaged cue is different", "size": 24}], 4.67, ct5, cw5, ch5, size=22, name="s5 card2")
card(s, "Error correction", [{"text": "M ← M + η (b − M a) a^{T}", "size": 26, "bold": True, "space": 14}, {"text": "Repeated updates learn associations", "size": 24}], 8.89, ct5, cw5, ch5, size=22, name="s5 card3")
callout(s, "Desired (1, 0); correlation recall (1, 0.6): the extra 0.6 is cross-talk", 0.45, 5.5, 12.44, 1.2, size=26, name="s5 example")
note(s, "A", "3:00-4:00", "Three memories, all from the course chapter on single-layer networks (Chapter 2), all with keys A and responses B. Be precise about what B is. In our three FULL-PATTERN baselines (correlation, pseudo-inverse, error correction) B = A: the memory recalls a stored pattern from a damaged one. The newly trained masked readout on the next slide is different: it learns the relation A_O -> A_H (observed rows to hidden rows) with the error-correction rule, so it is NOT B = A. "
     "Correlation memory, M = B A^T: learn by summing outer products in one pass. If the keys are not orthogonal, recalling one key also returns parts of the others: cross-talk, v_j = sum over k of b_k (a_k^T a_j). "
     "The one-line example on the slide is a GENERAL associative example with B different from A. The input vectors, not on the slide: a1 = (1, 0, 0) and a2 = (0.6, 0.8, 0) with desired responses b1 = (1, 0) and b2 = (0, 1). Correlation recall of a1 gives b1 + 0.6 b2 = (1, 0.6) instead of (1, 0); the pseudo-inverse memory gives (1, 0). The 0.6 is cross-talk. The same idea with B = A, as in our full-pattern baselines: correlation recall of a1 is a1 + 0.6 a2 = (1.36, 0.48, 0) instead of (1,0,0), while the pseudo-inverse memory, a projector for B = A, returns (1,0,0). "
     "Our nine keys are similar, mean absolute cosine 0.467, so the theory predicts that the correlation memory fails: 2.248, worse than filling in the training mean, 0.976. "
     "Pseudo-inverse memory M = B A^+: least squares. For B = A, M = A A^+ and A A^+ A = A holds at any rank, so every stored key is recalled exactly (up to rounding) even though our nine keys are dependent. Independence of the keys is what makes M A = B exact for arbitrary responses B; it is not needed for B = A. "
     "What the dependence does mean: the nine keys have numerical rank 8, so the Gram formula (A^T A)^-1 A^T is not valid and we use the SVD-based pinv (and A_O^T A_O is singular, which is why the ridge needs lambda). It does not stop stored keys from being recalled. "
     "The 0.561 is therefore NOT a failure to recall the stored keys. Our missing-sensor test supplies a zero-filled partial cue, a stored-style pattern with the hidden sensor's two coordinates replaced by 0, and that cue is not a stored key (a zero-filled cue is not a stored key); the projector explains the whole zero-filled vector, pulling the hidden estimate toward zero and altering observed coordinates (slide 6). So 0.561 measures reconstruction from a damaged cue. "
     "Error-correction memory, M <- M + eta (b - M a) a^T: pair by pair, repeated. Each update multiplies that pair's residual by 1 minus eta times the squared key length, so it contracts only for 0 < eta times that length < 2; at 2 the residual changes sign without shrinking, above 2 it grows. "
     "With eta 0.5 it has NOT converged after 2000 epochs (training error 3.8e-04), so the tables use that iterate; eta 1 converges. "
     "Bridge to our own tests: we also trained this error-correction rule on the observed-to-hidden parts of the nine stored patterns, W <- W + eta (v_k - W u_k) u_k^T with u_k = a_k[O] and v_k = a_k[H], from W = 0, one 2 x 26 readout per outage mask. That relation is A_O -> A_H; it is NOT B = A. "
     "It learned the stored pairs and was close on held-out cues, but the ridge was slightly better and is the live estimator (slide 10). With an L2 penalty trained to convergence it is exactly ridge (tested); early stopping acts like lambda, but the early-stopped weights we use are not identical to the ridge. "
     "Technical points Loutchiana must be able to explain: cross-talk, why the projector is exact on stored keys at any rank (A A^+ A = A), why a zero-filled cue is not a stored key, the eta bound, which of our methods use B = A and which learns A_O -> A_H. Exercise 3 is in the backup deck.")

# ==================================================================================================== 6 reading the memory when a sensor is missing (4:00-5:10, A): editable shapes, no picture
s = slide("Reading the memory when a sensor is missing")
K_.node(s, [{"text": "Same observed cue", "size": 24, "bold": True}, {"text": "the working sensors", "size": 20, "color": MUTED}], 0.45, 2.8, 2.9, 1.9, size=24, fill=DEEP, edge=CYAN, name="s6 cue")
K_.arrow(s, 3.38, 3.5, 4.0, 2.7, color=CYAN, name="s6 arrow ridge")
K_.arrow(s, 3.38, 4.0, 4.0, 4.9, color=BLUE, dashed=True, name="s6 arrow trained")
card(s, "Mask-aware ridge · LIVE", [{"text": "Match the working sensors to a mixture of stored patterns; read the missing value from that mixture", "size": 22, "space": 8}, {"text": "ẑ_{H} = A_{H} c", "size": 24, "bold": True}],
     4.05, 1.4, 8.85, 2.4, size=22, fill=PANEL, edge=CYAN, title_color=CYAN, name="s6 ridge")
card(s, "Trained neural memory · TESTED", [{"text": "Error-correction learning creates an observed-to-hidden readout", "size": 22, "space": 8}, {"text": "ẑ_{H} = W z_{O}", "size": 24, "bold": True}],
     4.05, 3.95, 8.85, 2.1, size=22, fill=DEEP, edge=BLUE, title_color=BLUE, dashed=True, name="s6 trained")
callout(s, "Only the ridge carries ACCEPT / FLAG. Neither method sees the missing value", 0.45, 6.2, 12.44, 1.1, size=24, name="s6 key")
note(s, "A", "4:00-5:10", "The difficulty, which is why a plain memory is not enough: a fixed memory matrix must be fed a number at every input coordinate. For the hidden coordinates we have to put zero, the training mean, and the matrix cannot tell that invented zero from a real reading of zero. The projector then tries to explain the whole 28-vector, including the invented zeros: it pulls the hidden estimate toward zero and also changes the observed coordinates. "
     "So we use the mask, and the slide shows ONE observed cue feeding two readouts of the SAME nine stored patterns (26 observed coordinates z_O); neither readout ever reads a hidden coordinate, and neither sees the missing value. "
     "TOP, the ridge, is LIVE: it solves for the mixture c of the stored patterns that explains the observed coordinates, c = (A_O^T A_O + lambda I)^-1 A_O^T z_O, then reads the two hidden coordinates from the same mixture, z-hat_H = A_H c; observed readings are never rewritten, and lambda (λ = 0.1) comes from validation cycles. Its output is the proposal that gets ACCEPT or FLAG. "
     "BOTTOM, the trained neural memory, is TESTED: stored TRAIN pairs u_k = a_k[O] -> v_k = a_k[H] teach a 2 x 26 weight matrix W_{H,O} (one per outage mask) from W = 0 with the Chapter 2 error-correction rule, W <- W + eta (v_k - W u_k) u_k^T; the learning rate and stopping epoch are selected on validation cycles; the learned estimate is W z_O on the same cue. This is A_O -> A_H, not B = A, and it has no gate of its own. "
     "The honest relation between them: the ridge is the exact solution of a penalised least-squares problem for the same relation, so training with an L2 penalty to convergence gives exactly the ridge (tested), and stopping early acts like a penalty. But the validation-selected, early-stopped weights are NOT numerically identical to the ridge: they give slightly different estimates. "
     "The result, with the scores on slide 10 (five seeds, one hidden sensor): the trained readout learned the stored associations and was close on held-out cues; ridge remained live, because it was slightly better and has no stopping epoch to choose. The decision is the ridge's only. "
     "In code: masked_learning.train_error_correction learns W from the stored keys; masked_learning.fit_choice picks the learning rate and stopping epoch on validation cycles when the model bundle is built; the weights are stored in the bundle with an identity, and recovery.learned_estimate applies them to the same cue in the demo, before the reveal. Nothing is refitted at run time, and recover() uses the ridge only. Worked cue, for the demo: cycle 405, TS3 missing, the norm of c is 2.44, the estimate is 39.01 degrees C; the measured value is revealed only in the demo. Lambda is needed because the nine patterns are dependent, so A_O^T A_O is singular. "
     "Technical points Loutchiana must be able to explain: why zero-fill fails, both equations and how they are related, what lambda and the stopping epoch do, why hidden values never enter, why the ridge stays live.")

# ==================================================================================================== 7 decision logic (5:30-6:25, B)
s = slide("Decision logic: familiarity score, then validity policy", "Two layers decide, calibrated on validation cycles only")
picture(s, "navy_calibration.png", 0.35, 1.65, 6.5, 3.75)
picture(s, "navy_decision.png", 7.2, 1.65, 5.9, 3.75)
text(s, "ACCEPT needs both: a familiar cue (s ≤ τ) and a passing validity policy", 0.5, 5.5, 12.3, 0.8, size=24, bullet=False, align=K_.PP_ALIGN.CENTER, name="s7 bullets")
callout(s, "The score measures familiarity, not accuracy", 2.4, 6.42, 8.5, 0.72, size=21, name="s7 key")
note(s, "B", "5:10-6:00", "Two layers decide ACCEPT or FLAG. First the gate: the score s is the root-mean-square distance between the observed readings and the nearest stored pattern, using observed coordinates only. A cue unlike every stored pattern gets a large score. "
     f"The threshold tau is the 80 percent quantile of the scores on validation cycles: for seed 0, {CAL['n_val']} cycles times {CAL['n_masks']} sensors hidden in turn, {CAL['n_val_scores']:,} scores, tau {CAL['tau']:.3f}. It is then frozen. We checked that tau does not change when test cycles or the hidden validation values are replaced by random numbers. The 80 percent is a policy, not an optimum. "
     f"Second the validity policy: the estimate must be finite, the standard deviation non-negative, at most two sensors missing, and, added after we noticed negative pressure estimates in test outcomes, an assumed pressure floor of {MINUS(FLOOR)} bar. That floor is an assumption, not a guaranteed limit, and it is labelled post hoc and exploratory. "
     "The result carries a decision-policy name next to the model id, so the decisions stay traceable. Say the key sentence: the gate measures familiarity, not accuracy; slide 10 puts a number on that. Technical points Charbel must be able to explain: score, calibration without hidden values, the two layers.")

# ==================================================================================================== 8 simulation protocol (6:00-6:40, B)
s = slide("Simulation protocol: real data, simulated outages", "One case, then an eight-cycle offline replay of the real recover()")
picture(s, "navy_protocol.png", 0.45, 1.65, 12.4, 4.55)
callout(s, "Measured 60-second cycles with simulated outages: not a live plant or a controller. Closed-loop control was not tested", 0.6, 6.28, 12.1, 0.95, size=19, name="s8 callout")
note(s, "B", "6:00-6:40", "How we test the workflow. The cycles are real 60-second measurements of a hydraulic test rig, UCI dataset 447, 2,205 cycles, no missing values, so the outage is SIMULATED: on a held-out test cycle we withhold the known sensor's mean and standard deviation (HIDE). The module receives only the 13 observed sensors and the stored patterns, proposes the missing reading (PROPOSE) and decides ACCEPT or FLAG (DECIDE). "
     "Only afterwards is the measured value revealed, offline, to score the proposal (REVEAL): that step is evaluation, not part of the module. Nothing hidden is used in between. This is a recovery module for a supervisory workflow; no plant, no controller and no actuator is involved, and closed-loop control was not tested. "
     f"The row of eight cells is the offline replay from demo/live_demo.py (python demo/live_demo.py --replay --save, saved in results/live_demo_replay.txt): the real recover() path, the same propose, decide, reveal functions as the live demo, on eight held-out test cycles chosen BEFORE running (every 50th, cycle 0 to 350; the sensor of case i is sensors[(5 i) mod 14]), not picked by their outcomes. "
     f"It produced {_RP_ACC} ACCEPT and {_RP_FLAG} FLAG (the FLAG is PS1 at cycle 0, an unfamiliar cue). Say it plainly: eight selected cases are a demo trace, NOT an acceptance-rate estimate, and not evidence of accuracy; the cells are drawn from the replay's own rows. It is offline replay of 60-second cycles, not real-time and not closed-loop. "
     "The data split is not drawn on the slide; it is the discipline that keeps this fair: we split into train, validation and test before anything is fitted, stratified by pump state; the scaler, the nine patterns and the trained readout weights come from training cycles, lambda, the gate threshold and the readout's learning rate and stopping epoch from validation cycles, test cycles only evaluate. "
     "Every method sees exactly the same cue: zero fill, nearest stored pattern, the three Chapter 2 memories, the trained observed-to-hidden memory and our mask-aware ridge; error is the RMSE on the hidden features in standardized units. A second, harder split holds out whole operating conditions. Be upfront: five seeds share test cycles, so this is evidence about this module, consistency of a sign, not a significance test.")

# ==================================================================================================== 9 live demo (7:10-8:55, A+B)
s = slide("Live demo: hide TS3, propose, decide, then reveal", "Before Enter: two proposals, one decision. After: the measurement")
picture(s, "navy_demo.png", 0.45, 1.85, 12.4, 5.2)
_E_TR = _LRN["TS3"].mean - L3["truth"][0]
note(s, "B", "6:40-8:15", "COMMANDS: python demo/live_demo.py --pause --preset typical_accepted   (then python demo/live_demo.py --pause --preset ps4_failure for the FLAG case; python demo/live_demo.py --replay --save writes and shows the eight-cycle offline replay, results/live_demo_replay.txt). "
     "Run with --pause. Charbel runs the demo: he types, explains and presses Enter. This runs the actual code: cycle_cue() withholds the sensor (NaN) and LiveSession.propose() then calls recover() and learned_estimate() on the SAME masked cue; LiveSession.reveal() reads the measured value only afterwards. "
     "BEFORE ENTER the terminal shows section 1, the simulated outage, and section 2, TWO proposals: 'RIDGE - the live proposal' with its gate score and ACCEPT or FLAG, and 'TRAINED NEURAL MEMORY - a tested candidate' with its own estimate and the statement that it has NO ACCEPT / FLAG decision: no gate, no validity policy; if its estimate were invalid (non-finite or a negative standard deviation) the screen would say INVALID and still show the number, never hide or clamp it. "
     "Neither estimate reads the hidden sensor's saved value or its raw file. The slide shows both estimates but deliberately not the measured value or either error; they appear only after Enter. Say first: the module now receives only the 13 observed sensors; the two TS3 coordinates are NaN. "
     f"Point at: the ridge estimate {L3['est'].mean:.2f} degrees, the score {L3['res'].score:.3f} against the threshold {L3['res'].threshold:.3f}, the decision policy name, ACCEPT; then the trained candidate, {_LRN['TS3'].mean:.2f} degrees, close, but it decides nothing: the ridge proposal drives the decision. "
     f"Then press Enter yourselves: AFTER ENTER the terminal shows the withheld measured value, {L3['truth'][0]:.2f} degrees, and the error of each method: ridge {MINUS(f'{ERR_TS3:+.2f}')} degrees (hidden-feature RMSE {L3['rmse']:.2f}), trained memory {MINUS(f'{_E_TR:+.2f}')} degrees (RMSE {_LRN_RMSE['TS3']:.2f}). Show the line with the Chapter 2 memories on the same cue: correlation is far off, the pseudo-inverse and error correction are close, the nearest pattern is closest on this one case. "
     f"Section 5 is labelled TESTED COMPARISON, not the live decision (on the slide: SCORE BOTH). The trained weights were learned beforehand and stored (identity {MODEL.learned_id}), not refitted in the demo. "
     "Do not claim that one example proves anything. NEXT: the PS4 FLAG case, from the saved transcript on the next slide, or run it live. "
     "FALLBACK if anything fails: show the saved transcripts results/live_demo_transcript_typical_accepted.txt (TS3, ACCEPT), results/live_demo_transcript_ps4_failure.txt (PS4, FLAG) and results/live_demo_replay.txt (eight cycles, offline replay, not real time); they are the same code. Both partners must be able to read every number on the screen.")

# ==================================================================================================== 10 evidence and failure (8:15-9:25, B)
s = slide("Evidence, and a failure we show on purpose", "The PS4 FLAG first, then one small comparison")
card(s, "PS4: a FLAG, on purpose", [{"text": "Unlike every stored pattern → FLAG", "size": 24, "space": 8}, {"text": f"Ridge said {MINUS(f'{L4['est'].mean:.1f}')} bar; measured 0", "size": 24}], 0.45, 1.75, 6.3, 2.2, size=24, edge=AMBER, title_color=AMBER, name="s10 card1")
card(s, "The limit of the gate", [{"text": [(f"About {round(100 * PASS_SHARE)}%", {"size": 40, "bold": True, "color": CYAN})], "space": 0}, {"text": "of large-error cases still passed the gate", "size": 22, "space": 10},
                                 {"text": "Familiarity is not guaranteed accuracy.", "size": 24, "bold": True}], 0.45, 4.2, 6.3, 3.0, size=24, name="s10 card2")
picture(s, "navy_choice.png", 7.0, 1.7, 5.9, 3.3)
callout(s, "Close, and exploratory: the ridge stays live", 7.0, 5.4, 5.9, 1.2, size=24, edge=K_.rgb("7FA8FF"), name="s10 why")
note(s, "B", "8:15-9:25", f"Lead with the failure we show on purpose. PS4 is a two-state sensor: it reads exactly zero in {pct(PS4['share_zero'])} of cycles, tied to the cooler condition. In the PS4 example the observed readings are unlike every stored pattern, the gate score is {L4['res'].score:.2f} against a threshold of {L4['res'].threshold:.2f}, so the module FLAGs it; the ridge says {MINUS(f'{L4['est'].mean:.1f}')} bar while the measured value is exactly zero, so the estimate is shown for analysis only. "
     f"Even ACCEPTed PS4 estimates have error {PS4['cells']['zero_accepted']['rmse']:.2f} when the truth is 0 and {PS4['cells']['nonzero_accepted']['rmse']:.2f} when it is not. "
     f"The honest limit, stated exactly. A large error is a case (test cycle, one hidden sensor, ordinary split, ridge, no noise) whose hidden RMSE is above 1 in standardized units; {BAD} of {NCASE:,} cases had one. The slide's sentence, about {round(100 * PASS_SHARE)} percent of large-error cases passed the gate, is the mean across the five seeds of each seed's share (this is the figure in the report). "
     f"The pooled calculation is separate: {PASS_N} of those {BAD} large-error cases passed the gate, which is {100 * PASS_POOLED:.1f} percent pooled over all five seeds. Both say the same thing: the gate measures familiarity, which is not a guarantee of accuracy. "
     f"And negative PS4 means between {MINUS(FLOOR)} bar and zero still receive ACCEPT: {NM['random']['negative_mean_accept_after_floor_check']} ordinary and {NM['grouped']['negative_mean_accept_after_floor_check']} grouped cases. The floor is an assumption added after we saw this in test outcomes. "
     f"Then the ONE comparison on the right: five-seed mean hidden-feature RMSE, one hidden sensor, no noise, the same cues for both. Ordinary split: ridge {LMS_RIDGE_R:.3f}, trained readout {LMS_R:.3f}. Grouped split: ridge {LMS_RIDGE_G:.3f}, trained readout {LMS_G:.3f}. The trained readout is the Chapter 2 error-correction rule on the stored observed-to-hidden pairs, with learning rate and stopping epoch chosen on validation cycles only; it was better than the ridge in {LMS_BETTER_R} of 5 ordinary seeds and {LMS_BETTER_G} of 5 grouped seeds. "
     f"The gaps ({LMS_R - LMS_RIDGE_R:.3f} and {LMS_G - LMS_RIDGE_G:.3f}) are small, far below the seed spread of about 0.1, and the test cohorts were reused, so this is exploratory; two-sensor masks were not tried. Trained to convergence it is worse, {LMS_CONV_R:.3f}. For scale, on the same cues the nearest stored pattern is {m1['nearest_prototype']:.3f} and zero fill {m1['zero_fill']:.3f}. "
     f"On the single PS4 demo cue the trained estimate happens to be closer (hidden-feature RMSE {_LRN_RMSE['PS4']:.2f} against {L4['rmse']:.2f}), but averaged over all PS4 test cases it is slightly worse ({_PSN['lms_selected']:.2f} against {_PSN['masked_ridge']:.2f}); we did not tune on PS4, did not pick that cue to claim a win, and the FLAG is the ridge's decision. "
     "The ridge stays live because it was slightly better here and is closed form: it has no stopping epoch to choose. "
     "Technical points Charbel must be able to explain: why PS4 is hard, what the gate does not guarantee, why the ridge stays live.")

# ==================================================================================================== 11 conclusion (9:25-10:00, B)
s = slide("Conclusion")
cw3, ct3, ch3 = 4.0, 1.5, 4.0
card(s, "Built", ["Stored patterns as a neural memory", "Mask-aware reconstruction", "ACCEPT / FLAG gate with a validity policy", "Compute-then-reveal demo"], 0.5, ct3, cw3, ch3, size=21, bullet=True, name="s11 built")
card(s, "Found", ["Theory predicted the correlation memory's failure", "We trained and tested a masked neural-memory readout; ridge remained the selected live estimator", "The gate shows familiarity, not accuracy"], 4.67, ct3, cw3, ch3, size=19, bullet=True, name="s11 found")
card(s, "Not built (future)", ["Real failure data", "Valid sensor ranges", "Failed-sensor detection", "Plant model and closed-loop study"], 8.84, ct3, cw3, ch3, size=21, edge=SLATE, title_color=MUTED, dashed=True, bullet=True, name="s11 future")
callout(s, "A recovery proposal for a supervisory workflow, not an implemented controller: outages simulated, closed-loop control not tested", 0.5, 5.7, 12.33, 1.25, size=22, name="s11 key")
note(s, "B", "9:25-10:00", "Three sentences. We built a supervisory sensor-recovery module for AI-based control systems: a known outage, stored neural-memory patterns, a proposed reading, ACCEPT or FLAG, and an offline reveal. We trained and tested a masked neural-memory readout with the Chapter 2 error-correction rule; it learned the stored associations and was close on held-out cues, but the ridge was slightly better, so the ridge remained the selected live estimator. "
     "It was tested with simulated outages on measured cycles; closed-loop control was not tested. A supervisory system could use ACCEPT proposals and escalate FLAGs, but a closed-loop study would first need real failure data, valid sensor ranges, a way to detect which sensor failed and a plant model with a closed-loop test; none of that is done here. Thank the audience and invite questions.")

# ==================================================================================================== say scripts: what is spoken inside each slot (about 2 words per second); the rest of each note is "technical points and if asked"
SAY = {
    1: "Our project: Memory Neural Networks for missing sensor recovery in hydraulic control systems. When a sensor is known to be missing, a memory of typical machine patterns proposes its value and says whether to trust it.",
    2: "A hydraulic rig has 14 sensors. In this cycle TS3 does not report, and we know it is TS3. A control workflow then has two acceptable options: a value it can trust, or a clear warning. A silent guess is not acceptable. We do not detect failures and we do not command actuators. The data are real 60-second measurements; the outages are simulated for testing.",
    3: "The whole story is one chain: a known sensor outage, stored patterns read through the working sensors, a proposed reading, ACCEPT or FLAG, and an offline reveal. The module stores typical patterns of the machine. The 13 working sensors form a partial cue, and the stored patterns that match them tell what the missing sensor usually reads. A fixed associative memory expects a complete input, and a zero-filled missing sensor can look like a real zero. So our mask-aware recall uses only the working sensors. A supervisor would use the value only on ACCEPT; that part is proposed, not built.",
    4: "Three parts, top to bottom. Before use, we store three things once: nine typical sensor patterns, the weights of a trained memory, and fixed scale and decision settings. Then, for one known outage, the working sensors and the mask go into the mask-aware ridge, which proposes the missing value; then the decision, ACCEPT or FLAG. The small blue branch uses the same working sensors to give a trained-memory estimate, only for comparison: it has no decision of its own. Finally, in amber, the measured value is revealed only after the decision, offline, to evaluate. Nothing hidden is used to propose.",
    5: "Three memories from the course, all with keys A and responses B. Correlation memory sums outer products; overlapping patterns leak into each other: cross-talk. Pseudo-inverse is least squares; in our case B equals A, so stored keys are recalled exactly, but a damaged cue is a different problem. Error correction learns by repeated small updates. The example: we want one, zero; correlation recall gives one, 0.6. The extra 0.6 is cross-talk. We also use the error-correction rule differently, to learn observed to hidden. That is the next slide.",
    6: "A fixed memory needs a number at every input, and a zero for the missing sensor looks like a real zero. So we read only the working sensors. One observed cue feeds two readouts of the same stored patterns. The mask-aware ridge is live: it matches the working sensors to a mixture of stored patterns, and reads the missing value from that mixture. The trained neural memory is tested: error-correction learning builds an observed-to-hidden readout. Only the ridge carries ACCEPT or FLAG, and neither method sees the missing value.",
    7: "Two layers decide, and ACCEPT needs both. First the gate: the score s is the distance of the observed readings to the nearest stored pattern. Its threshold comes from validation cycles only: the 80 percent quantile of 6,160 scores, 0.464, then frozen. Second the validity policy: finite estimate, non-negative standard deviation, at most two missing, and an assumed pressure floor added after we saw negative pressure estimates. The key sentence: the score measures familiarity, not accuracy.",
    8: "How we test it. The data are real 60-second cycles with no missing values, so the outage is simulated: we hide the known sensor's mean and standard deviation. The module proposes and decides; only then is the measured value revealed, offline. We also replayed eight cycles, chosen in advance, through the real recover function: seven ACCEPT, one FLAG. A demo trace, not an acceptance rate. Measured cycles, simulated outages: not a live plant, and closed-loop control was not tested.",
    9: "Run with pause. This is the actual code. Step one, hide: the module gets only the 13 observed sensors; TS3's two values are NaN. Step two, two proposals from the same cue. The ridge, live: 39.01 degrees, score 0.113 against the threshold 0.464, decision ACCEPT. The trained neural memory, a tested candidate: 38.79 degrees, and no ACCEPT or FLAG decision of its own. Before Enter, that is all the audience sees. Now press Enter ourselves. Only now the measured value, 39.23, is read. Ridge error minus 0.22 degrees; trained memory error minus 0.44. Close, but the ridge drives the proposal. One example proves nothing. Then PS4, the FLAG case.",
    10: "First the failure we show on purpose. PS4 reads exactly zero in 56 percent of cycles; here the cue is unlike every stored pattern, so the module flags it. The ridge said minus 5.2 bar; the measurement is zero. The limit: about 38 percent of large-error cases still passed the gate. Familiarity is not guaranteed accuracy. Right, one small comparison, five-seed mean error. Ordinary: ridge 0.461, trained 0.465. Grouped: 0.467, 0.474. Close, and exploratory: the ridge stays live.",
    11: "We built a supervisory sensor-recovery module: a known outage, stored neural-memory patterns, a proposed reading, ACCEPT or FLAG, and an offline reveal. We trained and tested a masked neural-memory readout; ridge remained the selected live estimator. The gate shows familiarity, not accuracy. Outages were simulated on measured cycles. A closed-loop study would need real failure data, valid sensor ranges, failed-sensor detection and a plant model.",
}
for _i, _sl in enumerate(prs.slides, 1):
    _old = _sl.notes_slide.notes_text_frame.text
    _m = _re.match(r"(\[[^\]]+\])\s*(.*)", _old, _re.S)
    assert _m, f"slide {_i}: notes lack the [time, speaker] header"
    _sl.notes_slide.notes_text_frame.text = f"{_m.group(1)}  SAY: {SAY[_i]}\n\nTECHNICAL POINTS AND IF ASKED: {_m.group(2)}"

# ==================================================================================================== checks and save
_all_text = [r.text for sl in prs.slides for sh in sl.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs for r in p.runs]
_open = R.placeholders(_all_text)
if _open or R.AUTHORS == R.PLACEHOLDER_AUTHORS:
    print("NOT FINAL: unresolved placeholders for the authors to complete:")
    for _p in sorted(set(_open)):
        print("  -", _p[:90].encode("ascii", "replace").decode())
if K_.problems:
    print("LAYOUT PROBLEMS:")
    for p_ in K_.problems:
        print("  -", p_)
    sys.exit(1)
out = Path(os.environ["DECK_OUT"]) if os.environ.get("DECK_OUT") else HERE / OUT_NAME
prs.save(out)
print("wrote", out, "|", len(prs.slides), "slides (navy main talk; light version: slides/build_slides_light.py; backup: slides/build_backup.py)")
