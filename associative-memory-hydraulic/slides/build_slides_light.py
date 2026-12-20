"""LIGHT-theme main talk (kept as the reference for the navy rebuild): builds slides/presentation.pptx, the 11-slide, 10:45 main talk. The navy version is build_slides.py -> presentation_navy.pptx. The technical backup is a separate file: slides/build_backup.py -> presentation_backup.pptx.
Run: python slides/slide_figures.py && python slides/build_slides.py

Every number comes from results/ through report/claims.py and report/livenums.py (qualitative claims are asserted against the data first); the diagrams come from slides/slide_figures.py. The builder checks that no text
box is estimated to overflow and that every picture stays on the slide. Names, date and the AI statement come from project_meta.json and are never invented.

Speaking route (A and B are suggestions for the two presenters; the notes carry the same times; TECHNICAL_DEFENSE_GUIDE.md section 9 repeats this table and a test keeps them equal):
   0:00 1 title (A)  0:20 2 problem (A)  1:05 3 solution (A)  2:00 4 architecture (A)  3:15 5 course memories (B)  4:15 6 mask-aware reconstruction (B)  5:30 7 decision logic (B)
   6:25 8 simulation protocol (A)  7:10 9 LIVE DEMO (A+B)  8:55 10 evidence and failure (B)  10:10 11 conclusion (A)  -> 10:45; about a minute is left for transitions.
"""
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))
sys.path.insert(0, str(HERE))

import resultdata as R  # noqa: E402
from claims import *  # noqa: E402,F401,F403
from livenums import FLOOR, GCAL, LG, LIVE, NM, PS4, aud  # noqa: E402
import slidekit as K_  # noqa: E402
from slidekit import BLUE, GREY, NAVY, ORANGE, callout, card, notes, picture, slide, text  # noqa: E402

prs = K_.prs
cp = prs.core_properties
TITLE = "Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems"
cp.title = TITLE
cp.author = R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else ""
cp.last_modified_by, cp.subject, cp.keywords = "", "Memory neural networks, AI Based Control Systems", "associative memory, sensor recovery, supervisory control"
cp.created = cp.modified = dt.datetime.now()
cp.comments = "Built by slides/build_slides.py from results/"

L3, L4 = LIVE["TS3"], LIVE["PS4"]
etas, fe = list(ec_h.keys()), curve_final
CAL = next(r for r in GCAL["rows"] if r["split"] == "random" and r["seed"] == 0)
check(abs(CAL["tau"] - L3["res"].threshold) < 1e-12, "the calibration record is the demo model's threshold")
check(abs(e3["clean_recall_error"] + e3["perturbation_only_output"] - e3["output_error"]) > 0.003, "the two part-norms do not add up to the total norm")
MINUS = lambda v: str(v).replace("-", "−")  # noqa: E731
SH = {"A": "Speaker A", "B": "Speaker B"}


def note(slide_, who, t0, text_):
    notes(slide_, f"[{t0}, {SH[who] if who in SH else who}]  {text_}")


# ==================================================================================================== 1 title (0:00-0:20, A)
s = K_.prs.slides.add_slide(K_.BLANK)
text(s, TITLE, 0.8, 1.5, 11.8, 2.0, size=40, color=NAVY, bold=True, bullet=False, name="s1 title")
text(s, "A supervisory recovery module: associative-memory reconstruction of a known missing sensor, with an ACCEPT / FLAG decision", 0.8, 3.55, 11.8, 1.1, size=22, color=GREY, bullet=False, name="s1 sub")
text(s, R.AUTHORS if R.AUTHORS != R.PLACEHOLDER_AUTHORS else R.PLACEHOLDER_AUTHORS, 0.8, 4.8, 11.8, 0.7, size=20, color=BLUE, bullet=False, name="s1 authors")
text(s, f"{R.COURSE}  |  {R.DATE}", 0.8, 5.45, 11.8, 0.8, size=16, color=GREY, bullet=False, name="s1 course")
text(s, "Simulated outages on measured data · a supervisory proposal, not a controller", 0.8, 6.45, 11.8, 0.5, size=16, color=ORANGE, bullet=False, name="s1 note")
note(s, "A", "0:00-0:20", "Introduce the project: Memory Neural Networks, applied to AI Based Control Systems. One sentence: when a hydraulic sensor is known to be missing, can a memory of typical machine patterns propose its value and say whether to trust it. "
     "Say both names and who covers what: A opens and explains the architecture, B explains the memories, the reconstruction and the decision, both do the demo.")

# ==================================================================================================== 2 problem (0:20-1:05, A)
s = slide("A sensor reading is unavailable", "The missing sensor is known; the question is whether we can offer a value that a control workflow can trust")
picture(s, "slide_problem.png", 0.45, 1.65, 12.4, 2.95)
text(s, ["One of the 14 measured sensors does not report this 60 s cycle, and we know which one (here TS3). The other 13 still deliver their readings",
         "A supervisory or control workflow cannot use a silent guess: it needs a replacement it can trust, or an explicit warning",
         "Out of scope: finding out which sensor failed, commanding actuators, closed-loop control"], 0.6, 4.8, 12.2, 2.5, size=20, name="s2 bullets")
note(s, "A", "0:20-1:05", "A hydraulic rig has 14 physical sensors. In this cycle TS3 does not report, and we know it is TS3: the missing sensor is an input to our module, we do not detect it. "
     "A control workflow that lost a reading has two acceptable options: a value it can trust or a clear warning. A silent guess is not acceptable. State the scope early: no failed-sensor detection, no actuator commands, no closed loop. "
     "The data are real 60-second measurements of a laboratory test rig; they contain no missing values, so every outage in our tests is simulated.")

# ==================================================================================================== 3 solution (1:05-2:00, A)
s = slide("Our solution: recall the value, then ACCEPT or FLAG", "The idea first, the equations afterwards: recall the missing reading, then say whether to trust it")
picture(s, "slide_idea.png", 0.45, 1.65, 12.4, 3.95)
callout(s, "A linear associative memory from Chapter 2: typical patterns are stored once, a partial cue recalls the matching pattern in one step", 0.6, 5.85, 12.1, 1.15, size=19)
note(s, "A", "1:05-2:00", "The idea before the equations. The module stores typical patterns of the machine, learned from past cycles. For a new cycle, the 13 working sensors form a partial cue; the memory recalls the stored pattern that matches them, and that pattern tells what the missing sensor usually reads. "
     "The output has two parts: a proposed value and a decision, ACCEPT or FLAG. A supervisor would use the value only on ACCEPT; that supervisory system is proposed, we did not build it. "
     "Say the course link: this is a linear associative memory in the sense of Chapter 2, so it is a memory neural network, with one recall step and no iterative network training at run time.")

# ==================================================================================================== 4 architecture (2:00-3:15, A)
s = slide("Architecture: stored versus available at run time")
picture(s, "slide_arch.png", 0.5, 1.2, 12.3, 6.15)
note(s, "A", "2:00-3:15", "Walk the picture. Top, blue: what is STORED in the module, fitted before use on training and validation cycles: the scaler, nine stored patterns with their unit-length keys and the ridge parameter lambda, and the gate threshold with the validity policy. "
     "Bottom, orange: what is AVAILABLE at run time for one 60-second cycle. Step 1: the raw samples become 28 features, mean and standard deviation of each of 14 sensors. Step 2: the outage mask: the known missing sensor's two features are NaN. "
     "Step 3: standardize the observed coordinates with the stored scaler. Step 4: reconstruct the missing values from the observed coordinates only, using the stored keys. Step 5: decide, score against threshold plus the validity checks. Step 6: output a proposal and ACCEPT or FLAG. "
     "The dashed orange line is evaluation only: in our tests the outage is simulated and the measured value is revealed after the decision. Technical points A must be able to explain: what is fitted on which split; why nothing hidden is used at run time.")

# ==================================================================================================== 5 course connection (3:15-4:15, B)
s = slide("Course connection: three memories, three ways to learn", "Chapter 2 linear associative memories: keys A, responses B, recall b = M a   (here B = A)")
cw, ch, ct = 4.05, 4.2, 1.65
card(s, "Correlation memory", ["Learns: M = B Aᵀ, outer products, one pass", "Recalls: b = M a", "Issue: cross-talk vⱼ = Σ b_k (a_kᵀ aⱼ), keys that overlap leak into each other",
                               f"Ours: mean |cos| {f3(R.F0['mean_abs_similarity'])} → error {f3(m1['correlation'])}, worse than zero fill {f3(m1['zero_fill'])}"], 0.4, ct, cw, ch, size=17, name="s5 card1")
card(s, "Pseudo-inverse memory", ["Learns: M = B A⁺, least squares", "Recalls exactly the stored keys when they are independent; for B = A, M is a projector", "Issue: our keys are dependent (numerical rank 8 of 9); a zero-filled cue is not a stored key",
                                  f"Ours: error {f3(m1['pseudo_inverse'])}"], 4.64, ct, cw, ch, size=17, name="s5 card2")
card(s, "Error-correction memory", ["Learns: M ← M + η (b_k − M a_k) a_kᵀ, pair by pair", "Residual × (1 − η‖a‖²): contracts for 0 < η‖a‖² < 2", f"Issue: convergence. η = {etas[1]} has not converged after {MAXE} epochs (training error {R.F0['ec_final_training_error']:.1e}); η = {etas[2]} converges",
                                   f"Ours (η = {etas[1]} iterate): error {f3(m1['error_correction'])}"], 8.88, ct, cw, ch, size=17, name="s5 card3")
callout(s, "Hand example: a₁ = (1,0,0), a₂ = (0.6,0.8,0), b₁ = (1,0), b₂ = (0,1).  Recall of a₁:  correlation (1, 0.6),  pseudo-inverse (1, 0).   The extra 0.6 is cross-talk.", 0.4, 6.05, 12.5, 1.05, size=17)
note(s, "B", "3:15-4:15", "Three memories, all from Chapter 2, all with keys A and responses B; we use B = A, so the memory recalls a stored pattern from a damaged one. Correlation memory: learn by summing outer products in one pass. If the keys are not orthogonal, recalling one key also returns parts of the others: cross-talk. "
     "The hand example on the slide makes it concrete: recall of the first key gives (1, 0.6) instead of (1, 0); the 0.6 is cross-talk. Our nine keys are similar, so the theory predicts that the correlation memory fails: 2.248, worse than filling in the training mean, 0.976. "
     "Pseudo-inverse memory: least squares, exact on independent keys, a projector for B = A; our keys are dependent, rank 8 of 9. Error-correction memory: learn pair by pair; each update multiplies that pair's residual by 1 minus eta times the squared key length, so it contracts only between 0 and 2; at 2 the residual flips sign without shrinking, above 2 it grows. "
     "With eta 0.5 it has NOT converged after 2000 epochs, so the tables use that iterate; eta 1 converges. Technical points B must be able to explain: cross-talk, why the projector is exact on stored keys, the eta bound. Exercise 3 is in the backup deck.")

# ==================================================================================================== 6 mask-aware reconstruction (4:15-5:30, B)
s = slide("Our extension: mask-aware reconstruction", "Why a partial cue is hard for a fixed memory, and how a ridge on the observed sensors answers (not in Chapter 2)")
picture(s, "slide_cue.png", 0.35, 1.55, 11.6, 3.6)
card(s, "Why a fixed memory struggles", ["M needs a number for every input. We must put 0 (the training mean) at the hidden coordinates, and M cannot tell it from a real 0",
                                        "So it pulls the estimate toward 0 and changes the observed values too"], 0.4, 5.25, 6.0, 2.1, size=15, fill=K_.RGBColor(0xFD, 0xF1, 0xE6), edge=ORANGE, name="s6 card1")
card(s, "Mask-aware ridge", ["c = (A_Oᵀ A_O + λI)⁻¹ A_Oᵀ z_O ,   ẑ_H = A_H c", f"O: observed coordinates, H: hidden. λ = {sorted({f['lambda'] for f in R.FACTS_ALL})[0]:g}, chosen on validation cycles. Error {f3(m1['masked_ridge'])}, lowest in all {R.SEEDS} seeds"],
     6.6, 5.25, 6.35, 2.1, size=16, name="s6 card2")
note(s, "B", "4:15-5:30", "The difficulty: a fixed memory matrix must be fed a number at every input coordinate. For the hidden coordinates we have to put zero, the training mean, and the matrix cannot tell that invented zero from a real reading of zero. The projector then tries to explain the whole 28-vector, including the invented zeros: it pulls the hidden estimate toward zero and also changes the observed coordinates. "
     "Our extension uses the mask. Choose the mixture c of the nine stored patterns that best explains only the 26 observed coordinates, with a small penalty lambda on its size; that is the normal-equation solution on the slide. Then read the two hidden coordinates from the same mixture: z-hat H equals A H times c. Observed readings are never rewritten. "
     "Worked cue, right: cycle 405, TS3 missing. The nine bars are how much of each stored pattern the cue contains; the norm of c is 2.44; the estimate is 39.01 degrees C. We do not show the measured value yet: it is revealed in the demo. Lambda is needed because the nine patterns are dependent, so A_O transpose A_O is singular. "
     "Technical points B must be able to explain: why zero-fill fails, the equation, what lambda does, why hidden values never enter.")

# ==================================================================================================== 7 decision logic (5:30-6:25, B)
s = slide("Decision logic: familiarity score, then validity policy", "Calibrated on validation cycles; the score says how familiar the cue is, not how accurate the estimate is")
picture(s, "ieee_fig_calibration.png", 0.35, 1.6, 6.5, 3.55)
picture(s, "slide_decision.png", 7.1, 1.55, 5.9, 3.75)
text(s, [f"Calibration: every validation cycle with each sensor hidden in turn = {CAL['n_val']} × {CAL['n_masks']} = {CAL['n_val_scores']:,} scores; τ = their {pct(GCAL['target_accept_fraction'])} quantile = {CAL['tau']:.3f}, then frozen. No hidden value and no test cycle is used",
         f"ACCEPT only if s ≤ τ and the validity policy passes (finite estimate, std ≥ 0, at most 2 missing, and, post hoc, an assumed pressure floor of {MINUS(FLOOR)} bar). The result names the policy next to the model id",
         f"s measures familiarity, not accuracy: {pct(1 - LG['random']['share'])} of the large errors still pass the gate"], 0.5, 5.35, 12.4, 2.0, size=16, name="s7 bullets")
note(s, "B", "5:30-6:25", "Two layers decide ACCEPT or FLAG. First the gate: the score s is the root-mean-square distance between the observed readings and the nearest stored pattern, using observed coordinates only. A cue unlike every stored pattern gets a large score. "
     "The threshold tau is the 80 percent quantile of the scores on validation cycles: for seed 0, 440 cycles times 14 sensors hidden in turn, 6,160 scores, tau 0.464. It is then frozen. We checked that tau does not change when test cycles or the hidden validation values are replaced by random numbers. The 80 percent is a policy, not an optimum. "
     "Second the validity policy: the estimate must be finite, the standard deviation non-negative, at most two sensors missing, and, added after we noticed negative pressure estimates in test outcomes, an assumed pressure floor of minus 1.013 bar. That floor is an assumption, not a guaranteed limit, and it is labelled post hoc and exploratory. "
     "The result carries a decision-policy name next to the model id, so the decisions stay traceable. Say the key sentence: the gate measures familiarity, not accuracy. Technical points B must be able to explain: score, calibration without hidden values, the two layers.")

# ==================================================================================================== 8 simulation protocol (6:25-7:10, A)
s = slide("Simulation protocol: real measurements, simulated outages", "Everything is designed to test the recovery module fairly")
picture(s, "slide_protocol.png", 0.45, 1.6, 12.4, 3.55)
text(s, ["Real hydraulic measurements, no natural gaps: we withhold the known sensor's mean and std in held-out cycles and keep the measured value only as the answer key",
         "Split first, then fit: scaler and patterns on TRAIN, λ and τ on VAL, TEST only evaluates. Same cue for all methods; error = RMSE on the hidden features (standardized units)",
         f"Evidence about this module only: {R.SEEDS} seeds share test cycles, so a comparison shows consistency of a sign, not significance"], 0.6, 5.3, 12.2, 2.1, size=17, name="s8 bullets")
note(s, "A", "6:25-7:10", "How we test it. The cycles are real 60-second measurements of a hydraulic test rig, UCI dataset 447, 2,205 cycles, no missing values. We split into train, validation and test before anything is fitted, stratified by pump state. "
     "The scaler and the nine patterns come from training cycles; lambda and the gate threshold from validation cycles; test cycles only evaluate. On test cycles we simulate the outage by withholding the known sensor's mean and standard deviation; the measured values are the answer key. "
     "Every method sees exactly the same cue: zero fill, nearest stored pattern, the three Chapter 2 memories and our mask-aware ridge. A second, harder split holds out whole operating conditions. Be upfront: five seeds share test cycles, so this is evidence about this module, not a significance test.")

# ==================================================================================================== 9 live demo (7:10-8:55, A+B)
s = slide("Live demo: hide TS3, propose, decide, then reveal", "Offline, from the saved bundle; the withheld measurement is read only at the reveal")
text(s, "python demo/live_demo.py --pause --preset typical_accepted", 0.6, 1.7, 12.2, 0.7, size=22, color=NAVY, bullet=False, name="s9 command")
text(s, ["1  TS3's two readings are hidden. The module shows the proposal: estimate, score s against τ, decision policy and ACCEPT or FLAG",
         "2  Press Enter: only now the measured value is read and the error is shown, with the Chapter 2 memories on the same cue",
         f"Expected: ACCEPT, score {L3['res'].score:.3f} ≤ τ {L3['res'].threshold:.3f}; estimate {L3['est'].mean:.2f} °C against {L3['truth'][0]:.2f} °C measured",
         "Next slide: PS4, the FLAG case (saved transcript, or run  --preset ps4_failure  if time allows)",
         "Fallback if anything fails: results/live_demo_transcript_typical_accepted.txt"], 0.6, 2.6, 12.2, 4.4, size=20, name="s9 steps")
note(s, "A+B", "7:10-8:55", "Run with --pause. A types and explains, B points at the screen, or the other way round. Say first: the module now receives only the 13 observed sensors; the two TS3 coordinates are NaN. Point at: the estimate 39.01 degrees, the score 0.113 against the threshold 0.464, the decision policy name, ACCEPT. "
     "Then press Enter yourselves: only now the measured value, 39.23 degrees, is read; the error is minus 0.22 degrees. Show the line with the Chapter 2 memories on the same cue: correlation is far off, the pseudo-inverse and error correction are close, the nearest pattern is closest on this one case. "
     "Do not claim that one example proves anything. If the demo fails, show the saved transcript of the same run. Both partners must be able to read every number on the screen.")

# ==================================================================================================== 10 evidence and failure (8:55-10:10, B)
s = slide("Evidence, and a failure we show on purpose", "Hidden-feature RMSE, one sensor hidden, standardized units, mean over 5 seeds")
picture(s, "ieee_fig2_main.png", 0.35, 1.6, 6.9, 4.3)
text(s, [f"Ridge {f3(m1['masked_ridge'])} < nearest pattern {f3(m1['nearest_prototype'])} < pseudo-inverse {f3(m1['pseudo_inverse'])} < zero fill {f3(m1['zero_fill'])}; error correction {f3(m1['error_correction'])}, correlation {f3(m1['correlation'])}. The grouped split keeps the order (ridge {f3(cell('grouped', 'masked_ridge', 'masked_rmse', k=1))})"],
     0.45, 5.95, 6.8, 1.4, size=15, bullet=False, name="s10 caption")
card(s, "PS4: a FLAG", [f"Gate score {L4['res'].score:.2f} against τ {L4['res'].threshold:.2f}; the ridge says {L4['est'].mean:.1f} bar, measured exactly 0, and {MINUS(FLOOR)} bar is also below the assumed floor",
                        f"PS4 reads exactly zero in {pct(PS4['share_zero'])} of cycles: even ACCEPTed PS4 estimates have error {PS4['cells']['zero_accepted']['rmse']:.2f} (truth 0) or {PS4['cells']['nonzero_accepted']['rmse']:.2f} (truth not 0)"], 7.5, 1.65, 5.45, 2.65, size=16, fill=K_.RGBColor(0xFD, 0xF1, 0xE6), edge=ORANGE, name="s10 card1")
card(s, "One honest limitation", [f"The gate measures familiarity, not accuracy: {pct(1 - LG['random']['share'])} of large errors (hidden RMSE above 1) still pass it ({LG['random']['bad']} of {LG['random']['n']:,} cases)",
                                  f"A negative PS4 mean still gets ACCEPT in {NM['random']['negative_mean_accept_after_floor_check']} ordinary / {NM['grouped']['negative_mean_accept_after_floor_check']} grouped cases"], 7.5, 4.45, 5.45, 2.8, size=16, name="s10 card2")
note(s, "B", "8:55-10:10", "Left: the comparison on the same cues. As the theory predicts, the correlation memory is worse than doing nothing; the pseudo-inverse repairs most of it; copying the nearest stored pattern is better still; our mask-aware ridge is best, 0.461, in every seed. The grouped split, where whole operating conditions are held out, keeps the order. Say it is for this module, this mask and this metric. "
     "Right, the failure we show on purpose. PS4 is a two-state sensor: it reads exactly zero in 56 percent of cycles, tied to the cooler condition. In the PS4 example the cue is unlike every stored pattern, the gate flags it, the ridge says minus 5.2 bar while the measured value is exactly zero. "
     "The honest limitation: the gate measures familiarity, not accuracy. 814 large errors among 30,940 cases; 38 percent of them still pass. And negative PS4 means between minus 1.013 bar and zero still receive ACCEPT: 131 ordinary and 71 grouped cases. The floor is an assumption added after we saw this in test outcomes. "
     "Technical points B must be able to explain: why the ridge wins, what the gate does not guarantee, why PS4 is hard.")

# ==================================================================================================== 11 conclusion (10:10-10:45, A)
s = slide("Conclusion")
text(s, ["Built: a stored associative-memory module with mask-aware reconstruction, a calibrated familiarity gate and a validity policy, and a compute-then-reveal demo",
         f"Worked: the theory predicted the correlation memory's failure; mask-aware ridge is best ({f3(m1['masked_ridge'])}); ACCEPT / FLAG separates better from worse cases by familiarity",
         "Future control use: a supervisor could use ACCEPT proposals and escalate FLAGs, after real failure data, valid sensor ranges, failed-sensor detection, a plant model and a closed-loop study. None of these exists in this project"], 0.6, 1.6, 12.2, 5.4, size=26, name="s11 bullets")
note(s, "A", "10:10-10:45", "Three sentences. We built a stored associative-memory module that proposes a missing hydraulic reading, with a calibrated familiarity gate and a validity policy. It worked as the course theory predicts, and the mask-aware version is best on our tests. "
     "A supervisory system could use ACCEPT proposals and escalate FLAGs, but only after real failure data, valid sensor ranges, a way to detect which sensor failed and a closed-loop study; none of that is done here. Thank the audience and invite questions.")

# ==================================================================================================== say scripts: what is spoken inside each slot (about 2 words per second); the rest of each note is "technical points and if asked"
SAY = {
    1: "Our project: Memory Neural Networks for missing sensor recovery in hydraulic control systems. One sensor is known to be missing; a memory of typical machine patterns proposes its value and says whether to trust it.",
    2: "A hydraulic rig has 14 sensors. In this cycle TS3 does not report, and we know it is TS3. A control workflow then has two acceptable options: a value it can trust, or a clear warning. A silent guess is not acceptable. We do not detect failures and we do not command actuators. The data are real 60-second measurements; the outages are simulated for testing.",
    3: "Here is the idea before any equation. The module stores typical patterns of the machine. The 13 working sensors form a partial cue; the memory recalls the stored pattern that matches them, and that pattern tells what the missing sensor usually reads. The output is a proposed value and a decision, ACCEPT or FLAG. A supervisor would use the value only on ACCEPT; that supervisor is proposed, not built. This is a linear associative memory from Chapter 2: patterns stored once, recalled in one step.",
    4: "Top, blue: what is stored, fitted before use: the scaler, nine patterns with their keys and the ridge parameter lambda, and the gate threshold with the validity policy. Bottom, orange: what exists at run time for one 60-second cycle. One: raw samples become 28 features. Two: the mask; the known sensor's two features are NaN. Three: standardize the observed coordinates. Four: reconstruct the missing values from observed coordinates only. Five: decide, score against threshold plus validity checks. Six: output a proposal and ACCEPT or FLAG. The dashed line is evaluation only: the outage is simulated and the measurement is revealed afterwards.",
    5: "All three are Chapter 2 memories with keys A and responses B; we use B equal A. Correlation: sum outer products in one pass. If keys overlap, recalling one returns parts of the others: cross-talk. In the hand example, recall of the first key gives 1, 0.6 instead of 1, 0. Our keys are similar, so it fails: 2.248, worse than zero fill. Pseudo-inverse: least squares, exact on independent keys; ours are dependent. Error correction: pair by pair; the residual is multiplied by one minus eta times the squared key length, so it contracts only between zero and two. With eta 0.5 it has not converged after 2000 epochs.",
    6: "A fixed memory matrix needs a number at every input. For the hidden coordinates we must put zero, and the matrix cannot tell that zero from a real reading: it pulls the estimate toward zero and changes the observed values. Our extension uses the mask. Find the mixture c of the nine stored patterns that best explains the 26 observed coordinates, with a small penalty lambda; then read the two hidden coordinates from the same mixture. Observed readings are never rewritten. Worked cue: cycle 405, TS3 missing. The bars show how much of each pattern the cue contains; the estimate is 39.01 degrees. The measured value stays hidden until the demo.",
    7: "Two layers decide. First the gate: the score s is the distance of the observed readings to the nearest stored pattern. Its threshold is the 80 percent quantile of 6,160 validation scores, 0.464, then frozen; no hidden value and no test cycle is used. Second the validity policy: finite estimate, non-negative standard deviation, at most two missing, and an assumed pressure floor, added after we saw negative pressure estimates and labelled post hoc. The result names the policy next to the model id. The key sentence: the score measures familiarity, not accuracy.",
    8: "How we test it. Real 60-second measurements, 2,205 cycles, no missing values. We split before fitting: scaler and patterns from training, lambda and threshold from validation, test only evaluates. On test cycles we withhold the known sensor's mean and standard deviation; the measured value is the answer key. Every method sees the same cue. Five seeds share test cycles, so this is evidence about this module, not significance.",
    9: "Run with pause. The module gets only the 13 observed sensors; TS3's two values are NaN. Point at the estimate, 39.01 degrees; the score 0.113 against the threshold 0.464; the decision policy; ACCEPT. Now press Enter ourselves: only now the measured value, 39.23, is read, and the error is minus 0.22 degrees. Look at the Chapter 2 memories on the same cue. One example proves nothing; it shows the sequence: compute first, reveal second.",
    10: "Left: same cues for all methods. As the theory predicts, correlation is worse than doing nothing, the pseudo-inverse repairs most of it, the nearest pattern is better still, and our mask-aware ridge is best, 0.461, in every seed; the grouped split keeps the order. Right, a failure on purpose: PS4 reads exactly zero in 56 percent of cycles. Here the gate flags it: the ridge says minus 5.2 bar, the measurement is zero. The honest limitation: the gate measures familiarity, not accuracy. 38 percent of large errors still pass, and negative PS4 means above our assumed floor still get ACCEPT: 131 ordinary, 71 grouped.",
    11: "We built a stored associative-memory module that proposes a missing hydraulic reading, with a calibrated familiarity gate and a validity policy. It behaves as the course theory predicts, and the mask-aware version is best. A supervisor could use ACCEPT proposals and escalate FLAGs, but only after real failure data, valid sensor ranges, failed-sensor detection and a closed-loop study. None of that is done here. Thank you; questions.",
}
import re as _re  # noqa: E402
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
out = HERE / "presentation.pptx"
prs.save(out)
print("wrote", out, "|", len(prs.slides), "slides (main talk; backup: slides/build_backup.py)")
