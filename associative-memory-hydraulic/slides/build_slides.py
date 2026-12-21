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
from navykit import AMBER, CYAN, INK, MUTED, PANEL, SLATE, DEEP, callout, card, notes, picture, slide, text  # noqa: E402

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
callout(s, "Chapter 2 learns a fixed associative-memory matrix M. A zero-filled missing sensor can look like a real zero; our mask-aware recall uses only observed sensors", 0.6, 5.8, 12.1, 1.35, size=20, name="s3 callout")
note(s, "A", "1:00-1:50", "The whole story in one chain: a known sensor outage, the stored neural-memory patterns read through the observed sensors, a proposed reading, ACCEPT or FLAG, and then an offline reveal of the measured value to score it. The idea before the equations: the module stores typical patterns of the machine, learned from past cycles. For a new cycle, the 13 working sensors form a partial cue; the stored patterns that match them tell what the missing sensor usually reads. "
     "The output has two parts: a proposed value and a decision, ACCEPT or FLAG. A supervisor would use the value only on ACCEPT; that supervisory system is proposed, we did not build it. "
     "Be precise about the course link, and keep two things apart. Fixed-matrix recall, b = M a, is Chapter 2, and Chapter 2 does discuss recall from partial or noisy cues. The difficulty in our setting is different: a missing sensor has to be filled with some number, and a zero-filled coordinate can look like a real measured zero, so M cannot know which coordinates are missing. Our mask-aware recall is an extension: for each cue we solve a small ridge problem over the observed coordinates only, "
     "c = (A_O^T A_O + lambda I)^-1 A_O^T z_O, then read the hidden coordinates from the same mixture, z_H = A_H c. It is a closed-form solve per cue, not one fixed matrix, and there is no iterative training at run time. The small node-and-link icon in the Stored memory box is a linear associative memory: weighted links from inputs to outputs, no hidden layer.")

# ==================================================================================================== 4 architecture (2:00-3:15, A)
s = slide("Architecture: stored versus available at run time")
picture(s, "navy_arch.png", 0.5, 1.25, 12.3, 6.1)
note(s, "A", "1:50-3:00", "Walk the picture. LEFT, what is STORED in the module, fitted before use and fixed at run time, in four visibly different boxes. Cyan: the nine stored patterns (the unit-length keys A, fitted on training cycles; RecoveryModel.A and .P). White outline: the ridge and decision settings: lambda, the gate threshold tau and the validity policy, chosen on validation cycles. Grey: the scaler. "
     "Dashed blue: the validation-selected trained readout weights W (one 2 x 26 matrix per sensor, RecoveryModel.learned), learned on the stored training pairs, with the learning rate and stopping epoch chosen on validation cycles; they are a tested comparison, not part of the decision. "
     "RIGHT, what is AVAILABLE at run time for one 60-second cycle. The cue: the raw samples become 28 features, mean and standard deviation of each of 14 sensors; the outage mask: the known missing sensor's two features are NaN; the observed coordinates are standardized with the stored scaler. That gives ONE observed cue z_O. "
     "Top, cyan, the LIVE path: recover() reconstructs the missing values with the ridge from the observed coordinates only, decides ACCEPT or FLAG (the score is the distance of the observed readings to the nearest stored pattern, against tau, plus the validity policy), and outputs the proposal. "
     "Bottom, dashed blue, the comparison branch: learned_estimate() applies the stored weights to the SAME cue, z-hat_H = W z_O; it has no decision gate of its own, it is only compared. "
     "Amber, evaluation only: after the decision the offline reveal reads the measured hidden value and scores both estimates; the hidden measurement never enters either path. The outage is simulated. "
     "Technical points Loutchiana must be able to explain: what is fitted on which split; why nothing hidden is used at run time; that only the ridge decides.")

# ==================================================================================================== 5 course connection (3:15-4:15, A)
s = slide("Memory neural networks: three learning rules", "Keys A, responses B, recall b = M a. Our three full-pattern baselines use B = A")
cw, ch, ct = 4.05, 3.75, 1.75
EQ = dict(size=26, bold=True, space=2)
card(s, "Correlation memory", [{"text": "M = B A^{T}", **EQ}, {"text": "sum of outer products, one pass", "size": 16, "color": MUTED}, "Issue: cross-talk when keys overlap",
                               {"text": [("Ours: worse than filling in the mean", {"bold": True, "color": CYAN})], "size": 18}], 0.4, ct, cw, ch, size=19, name="s5 card1")
card(s, "Pseudo-inverse memory", [{"text": "M = B A^{+}", **EQ}, {"text": "least squares", "size": 16, "color": MUTED}, {"text": "For B = A, A A^{+} A = A: stored keys are recalled exactly, even if dependent", "size": 17},
                                  {"text": "Issue: our test cue is zero-filled, not a stored key", "size": 17},
                                  {"text": [("Ours: repairs most damage", {"bold": True, "color": CYAN})], "size": 17}], 4.64, ct, cw, ch, size=19, name="s5 card2")
card(s, "Error-correction memory", [{"text": "M ← M + η (b − M a) a^{T}", "size": 22, "bold": True, "space": 6}, {"text": "pair by pair, repeated", "size": 16, "color": MUTED}, {"text": f"Issue: η = {etas[1]} not converged after {MAXE} epochs", "size": 17},
                                    {"text": [("Ours: close to the pseudo-inverse", {"bold": True, "color": CYAN})], "size": 17},
                                    {"text": "Also trained on A_{O} → A_{H}, not B = A (slide 6)", "size": 14, "color": K_.rgb("7FA8FF")}], 8.88, ct, cw, ch, size=19, name="s5 card3")
callout(s, [{"text": "HAND EXAMPLE, B ≠ A (any keys and responses)", "size": 15, "color": CYAN, "bold": True},
            {"text": "a_{1} = (1, 0, 0),  a_{2} = (0.6, 0.8, 0)  →  b_{1} = (1, 0),  b_{2} = (0, 1)", "size": 20},
            {"text": "Recall of a_{1}:  correlation (1, 0.6)   ·   pseudo-inverse (1, 0).   The extra 0.6 is cross-talk.", "size": 20}], 0.4, 5.56, 12.5, 1.67, size=20, name="s5 example")
note(s, "A", "3:00-4:00", "Three memories, all from Chapter 2, all with keys A and responses B. Be precise about what B is. In our three FULL-PATTERN baselines (correlation, pseudo-inverse, error correction) B = A: the memory recalls a stored pattern from a damaged one. The newly trained masked readout on the next slide is different: it learns the relation A_O -> A_H (observed rows to hidden rows) with the error-correction rule, so it is NOT B = A. "
     "Correlation memory: learn by summing outer products in one pass. If the keys are not orthogonal, recalling one key also returns parts of the others: cross-talk, v_j = sum over k of b_k (a_k^T a_j). "
     "The hand example on the slide is a GENERAL associative example with B different from A: recall of the first key gives (1, 0.6) instead of (1, 0); the 0.6 is cross-talk. The same idea with B = A, as in our full-pattern baselines: a1 = (1,0,0), a2 = (0.6,0.8,0); correlation recall of a1 is a1 + 0.6 a2 = (1.36, 0.48, 0) instead of (1,0,0), while the pseudo-inverse memory, a projector for B = A, returns (1,0,0). "
     "Our nine keys are similar, mean absolute cosine 0.467, so the theory predicts that the correlation memory fails: 2.248, worse than filling in the training mean, 0.976. "
     "Pseudo-inverse memory M = B A^+: least squares. For B = A, M = A A^+ and A A^+ A = A holds at any rank, so every stored key is recalled exactly (up to rounding) even though our nine keys are dependent. Independence of the keys is what makes M A = B exact for arbitrary responses B; it is not needed for B = A. "
     "What the dependence does mean: the nine keys have numerical rank 8, so the Gram formula (A^T A)^-1 A^T is not valid and we use the SVD-based pinv (and A_O^T A_O is singular, which is why the ridge needs lambda). It does not stop stored keys from being recalled. "
     "The 0.561 is therefore NOT a failure to recall the stored keys. Our missing-sensor test supplies a zero-filled partial cue, a stored-style pattern with the hidden sensor's two coordinates replaced by 0, and that cue is not a stored key; the projector explains the whole zero-filled vector, pulling the hidden estimate toward zero and altering observed coordinates (slide 6). So 0.561 measures reconstruction from a damaged cue. "
     "Error-correction memory: each update multiplies that pair's residual by 1 minus eta times the squared key length, so it contracts only for 0 < eta times that length < 2; at 2 the residual changes sign without shrinking, above 2 it grows. "
     "With eta 0.5 it has NOT converged after 2000 epochs (training error 3.8e-04), so the tables use that iterate; eta 1 converges. "
     "Bridge to our own tests: we also trained this error-correction rule on the observed-to-hidden parts of the nine stored patterns, W <- W + eta (v_k - W u_k) u_k^T with u_k = a_k[O] and v_k = a_k[H], from W = 0, one 2 x 26 readout per outage mask. That relation is A_O -> A_H; it is NOT B = A. "
     "It learned the stored pairs and was close on held-out cues, but the ridge was slightly better and is the live estimator (slide 10). With an L2 penalty trained to convergence it is exactly ridge (tested); early stopping acts like lambda, but the early-stopped weights we use are not identical to the ridge. "
     "Technical points Loutchiana must be able to explain: cross-talk, why the projector is exact on stored keys at any rank (A A^+ A = A), why a zero-filled cue is not a stored key, the eta bound, which of our methods use B = A and which learns A_O -> A_H. Exercise 3 is in the backup deck.")

# ==================================================================================================== 6 mask-aware reconstruction (4:00-5:10, A)
s = slide("Our extension: mask-aware reconstruction", "Two readouts of the same stored patterns, reading the same observed cue; only the ridge is live")
picture(s, "navy_readouts.png", 0.45, 1.6, 12.4, 3.3)
card(s, "Why a fixed memory struggles", ["M needs a number at every input: a hidden coordinate becomes 0, which looks like a real 0", "So the estimate is pulled toward 0"],
     0.4, 4.98, 3.85, 2.42, size=15, edge=AMBER, title_color=AMBER, name="s6 card1")
card(s, "Ridge: the live readout", [{"text": "c = (A_{O}^{T} A_{O} + λI)^{−1} A_{O}^{T} z_{O}", "size": 16, "bold": True, "space": 2}, {"text": "ẑ_{H} = A_{H} c", "size": 16, "bold": True, "space": 4},
                                    "Closed form for every cue; one setting, λ, chosen on validation cycles"],
     4.35, 4.98, 3.8, 2.42, size=15, name="s6 card2")
card(s, "Trained memory: tested", [{"text": "W ← W + η (v_{k} − W u_{k}) u_{k}^{T}", "size": 16, "bold": True, "space": 4}, "Learns A_{O} → A_{H} from stored TRAIN pairs; η, epoch from validation",
                                   {"text": "It learned the stored associations and was close on held-out cues; ridge remained live", "size": 14, "color": K_.rgb("7FA8FF")}], 8.3, 4.98, 4.65, 2.42, size=15, edge=K_.rgb("7FA8FF"), title_color=K_.rgb("7FA8FF"), name="s6 card3")
note(s, "A", "4:00-5:10", "The difficulty: a fixed memory matrix must be fed a number at every input coordinate. For the hidden coordinates we have to put zero, the training mean, and the matrix cannot tell that invented zero from a real reading of zero. The projector then tries to explain the whole 28-vector, including the invented zeros: it pulls the hidden estimate toward zero and also changes the observed coordinates. "
     "So we use the mask, and the picture shows two paths that start from the SAME nine stored patterns and read the SAME observed cue z_O (26 observed coordinates); neither path ever reads a hidden coordinate. "
     "TOP, the ridge, is the live estimator: it solves for the mixture c of the stored patterns that explains the observed coordinates, c = (A_O^T A_O + lambda I)^-1 A_O^T z_O, then reads the two hidden coordinates from the same mixture, z-hat_H = A_H c; observed readings are never rewritten, and lambda comes from validation cycles. Its output is the proposal that gets ACCEPT or FLAG. "
     "BOTTOM, the trained memory, is a tested comparison: stored TRAIN pairs u_k = a_k[O] -> v_k = a_k[H] teach a 2 x 26 weight matrix W_{H,O} (one per outage mask) from W = 0 with the Chapter 2 error-correction rule, W <- W + eta (v_k - W u_k) u_k^T; the learning rate and stopping epoch are selected on validation cycles; the learned estimate is W_{H,O} z_O on the same cue. This is A_O -> A_H, not B = A, and it has no gate of its own. "
     "The honest relation between them: the ridge is the exact solution of a penalised least-squares problem for the same relation, so training with an L2 penalty to convergence gives exactly the ridge (tested), and stopping early acts like a penalty. But the validation-selected, early-stopped weights are NOT numerically identical to the ridge: they give slightly different estimates. "
     "The result, with the scores on slide 10: the trained readout learned the stored associations and was close on held-out cues; ridge remained live, because it was slightly better and has no stopping epoch to choose. "
     "In code: masked_learning.train_error_correction learns W from the stored keys; masked_learning.fit_choice picks the learning rate and stopping epoch on validation cycles when the model bundle is built; the weights are stored in the bundle with an identity, and recovery.learned_estimate applies them to the same cue in the demo's comparison. Nothing is refitted at run time, and recover() uses the ridge only. Worked cue, for the demo: cycle 405, TS3 missing, the norm of c is 2.44, the estimate is 39.01 degrees C; the measured value is revealed only in the demo. Lambda is needed because the nine patterns are dependent, so A_O^T A_O is singular. "
     "Technical points Loutchiana must be able to explain: why zero-fill fails, both equations and how they are related, what lambda and the stopping epoch do, why hidden values never enter, why the ridge stays live.")

# ==================================================================================================== 7 decision logic (5:30-6:25, B)
s = slide("Decision logic: familiarity score, then validity policy", "Two layers decide, calibrated on validation cycles only")
picture(s, "navy_calibration.png", 0.35, 1.65, 6.5, 3.75)
picture(s, "navy_decision.png", 7.2, 1.65, 5.9, 3.75)
text(s, ["ACCEPT needs both: a familiar cue (s ≤ τ) and a passing validity policy", "τ is fixed on validation cycles, then frozen: no hidden value and no test cycle is used"], 0.5, 5.5, 12.3, 0.95, size=19, name="s7 bullets")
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
     f"It produced {_RP_ACC} ACCEPT and {_RP_FLAG} FLAG (the FLAG is PS1 at cycle 0, an unfamiliar cue). Say it plainly: eight selected cases are a demo trace, NOT an acceptance-rate estimate, and not evidence of accuracy; the figure is drawn from the replay's own rows. It is offline replay of 60-second cycles, not real-time and not closed-loop. "
     "Underneath, the discipline that keeps this fair, kept secondary: we split into train, validation and test before anything is fitted, stratified by pump state; the scaler, the nine patterns and the trained readout weights come from training cycles, lambda, the gate threshold and the readout's learning rate and stopping epoch from validation cycles, test cycles only evaluate. "
     "Every method sees exactly the same cue: zero fill, nearest stored pattern, the three Chapter 2 memories, the trained observed-to-hidden memory and our mask-aware ridge; error is the RMSE on the hidden features in standardized units. A second, harder split holds out whole operating conditions. Be upfront: five seeds share test cycles, so this is evidence about this module, consistency of a sign, not a significance test.")

# ==================================================================================================== 9 live demo (7:10-8:55, A+B)
s = slide("Live demo: hide TS3, propose, decide, then reveal", "Before Enter: two proposals, one decision. After Enter: the measurement and both errors")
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
s = slide("Evidence, and a failure we show on purpose", "The PS4 FLAG first, then one comparison: why the ridge is the live estimator")
card(s, "PS4: a FLAG, on purpose", [f"Readings unlike every stored pattern: score {L4['res'].score:.2f} against τ {L4['res'].threshold:.2f}", f"Ridge says {MINUS(f'{L4['est'].mean:.1f}')} bar; measured exactly 0",
                                    f"PS4 reads exactly 0 in {pct(PS4['share_zero'])} of cycles: even accepted PS4 estimates are poor"], 0.4, 1.75, 6.5, 2.65, size=19, edge=AMBER, title_color=AMBER, name="s10 card1")
card(s, "The limit of the gate", [{"text": [(f"{BAD} of {NCASE:,}", {"size": 28, "bold": True})], "space": 0}, {"text": "cases had a large error (hidden RMSE above 1)", "size": 15, "color": MUTED, "space": 6},
                                 {"text": [(f"About {round(100 * PASS_SHARE)}%", {"size": 28, "bold": True, "color": CYAN}), (" of large-error cases passed the gate (mean across five seeds).", {"size": 16})], "space": 6},
                                 {"text": "The gate measures familiarity: not a guarantee of accuracy", "size": 16, "bold": True}], 0.4, 4.55, 6.5, 2.7, size=17, name="s10 card2")
picture(s, "navy_choice.png", 7.1, 1.75, 5.85, 2.75)
text(s, ["The gaps are small and the test cohorts were reused, so this is exploratory", f"On the one PS4 demo cue the trained estimate is closer, but over all PS4 test cases it is not ({_PSN['lms_selected']:.2f} vs {_PSN['masked_ridge']:.2f}): we claim no win", "The ridge stays live"], 7.1, 4.65, 5.85, 2.55, size=16, name="s10 why")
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
    3: "The whole story is one chain: a known sensor outage, stored neural-memory patterns read through the observed sensors, a proposed reading, ACCEPT or FLAG, and an offline reveal. The module stores typical patterns of the machine. The 13 working sensors form a partial cue, and the stored patterns that match them tell what the missing sensor usually reads. Chapter 2 learns a fixed associative-memory matrix, but a zero-filled missing sensor can look like a real zero, so our mask-aware recall uses only the observed sensors. A supervisor would use the value only on ACCEPT; it is proposed, not built.",
    4: "Left: what is stored in the module, fixed at run time. In cyan, the nine stored patterns from training cycles. With a white outline, the ridge and decision settings: lambda, the threshold tau and the validity policy, from validation. In grey, the scaler. Dashed blue, the trained readout weights, learned from the stored patterns, with learning rate and stopping epoch chosen on validation. Right: what exists at run time for one cycle and one known missing sensor. Features, the mask, standardize: one observed cue. The live path is the ridge: it reconstructs the missing values, decides ACCEPT or FLAG and outputs the proposal. The same cue also feeds the trained readout, a comparison branch with no gate of its own. Only after the decision does the offline reveal read the measured value and score both.",
    5: "All three are Chapter 2 memories with keys A and responses B. In our three full-pattern baselines B equals A. Correlation: sum of outer products. Overlapping keys leak into each other: cross-talk, as the hand example shows, one, 0.6 instead of one, zero. Pseudo-inverse: least squares; with B equal A it recalls every stored key exactly, but our test cue is zero-filled, not a stored key. Error correction: learn pair by pair; at eta 0.5 it has not converged. We also use this rule differently, on observed to hidden parts of our stored patterns: that is A_O to A_H, not B equals A. That is the next slide.",
    6: "A fixed memory needs a number at every input. For hidden coordinates we must put zero, and the matrix cannot tell it from a real reading. So we use the mask. Both paths start from the same nine stored patterns and read the same observed cue. The ridge is the live path: it solves for the mixture of stored patterns that explains the observed coordinates, then reads the hidden rows, in closed form. The trained path: stored training pairs, observed to hidden, teach weights with the Chapter 2 error-correction rule; learning rate and stopping epoch come from validation. The estimate is those weights times the same cue. The trained readout learned the stored associations and was close on held-out cues; ridge remained live. The scores are on slide 10.",
    7: "Two layers decide, and ACCEPT needs both. First the gate: the score s is the distance of the observed readings to the nearest stored pattern. Its threshold comes from validation cycles only: the 80 percent quantile of 6,160 scores, 0.464, then frozen. Second the validity policy: finite estimate, non-negative standard deviation, at most two missing, and an assumed pressure floor added after we saw negative pressure estimates. The key sentence: the score measures familiarity, not accuracy.",
    8: "How we test it. The data are real 60-second cycles with no missing values, so the outage is simulated: we hide the known sensor's mean and standard deviation. The module proposes and decides; only then is the measured value revealed, offline. We also replayed eight cycles, chosen in advance, through the real recover function: seven ACCEPT, one FLAG. A demo trace, not an acceptance rate. Measured cycles, simulated outages: not a live plant, and closed-loop control was not tested.",
    9: "Run with pause. This is the actual code. Step one, hide: the module gets only the 13 observed sensors; TS3's two values are NaN. Step two, two proposals from the same cue. The ridge, live: 39.01 degrees, score 0.113 against the threshold 0.464, decision ACCEPT. The trained neural memory, a tested candidate: 38.79 degrees, and no ACCEPT or FLAG decision of its own. Before Enter, that is all the audience sees. Now press Enter ourselves. Only now the measured value, 39.23, is read. Ridge error minus 0.22 degrees; trained memory error minus 0.44. Close, but the ridge drives the proposal. One example proves nothing. Then PS4, the FLAG case.",
    10: "First the failure we show on purpose. PS4 reads exactly zero in 56 percent of cycles. Here the observed readings are unlike every stored pattern, score 3.98 against 0.46, so the module flags it; the ridge says minus 5.2 bar, the measurement is zero. The limit: 814 of 30,940 cases had a large error, and about 38 percent of those passed the gate, averaged across five seeds. The gate measures familiarity, not a guarantee of accuracy. Right, one comparison, five-seed mean error. Ordinary: ridge 0.461, trained 0.465. Grouped: 0.467 against 0.474. The gaps are small and the test cohorts were reused: exploratory. The one PS4 demo cue favors the trained estimate, the full PS4 average does not; we claim no win. Ridge stays live.",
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
out = HERE / OUT_NAME
prs.save(out)
print("wrote", out, "|", len(prs.slides), "slides (navy main talk; light version: slides/build_slides_light.py; backup: slides/build_backup.py)")
