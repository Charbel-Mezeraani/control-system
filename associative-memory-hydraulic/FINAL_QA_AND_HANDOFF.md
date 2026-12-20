# Final QA and handoff: associative-memory sensor recovery

Branch `review/current-project` at `309b55d`, **nothing committed, pushed or merged**; everything below is in the working tree. Date of this QA: 18 December 2026; **addendum of 19 December 2026** below (report revised as a systems paper, defense guide added).
The project is **not declared done**: three fields only the authors can fill (contributions, submission date, AI statement), one sign-off against the course PDF, and one manual keyboard rehearsal remain (section 6).

## 0. Addendum, 19 December 2026: report revised, defense guide added
Requested: both authors must be able to defend the whole system. Done (all local, nothing committed):
- `report/report.docx` / `report.pdf` **rewritten as a control-systems paper about the supervisory recovery module**: 6 pages (Word and LibreOffice agree), 4 figures, 6 tables. Block cards (input/output, what is stored and from which split, equation, why needed, failure and handling) for the 10 blocks of the system diagram; one measured cycle traced end to end (TS3 accepted, PS4 flagged); correlation, pseudo-inverse, error correction and the mask-aware ridge explained; gate calibration without hidden readings (new `src/gate_calibration.py` → `results/gate_calibration.json`, with three no-leakage checks); results as evidence about recovery and the decision; design choices, failure table, tested vs not tested. Figures 1 and calibration are new; the older sweep, main-results bar and live-case figures are no longer in the report (their numbers are in Tables III–IV and the guide).
- `report/walkthrough.py`: re-does `recover()` step by step and asserts equality with the real function; the report's worked example and the guide's Section 4 come from it.
- `TECHNICAL_DEFENSE_GUIDE.md` (outside the page limit): code map, symbols and metrics, every method step by step, the numerical trace, design choices and failures, what is and is not tested as a control system, 35 oral questions with short answers, and a 15-minute two-speaker route with rehearsal marks (same slides, timings and speakers as the deck notes; the deck ends at 13:30, the rest is reserve). `tests/test_defense_guide.py` fails if a referenced function disappears, a quoted number drifts from `results/`, or the route differs from the deck notes.
- Tests then: 112 passed; now **116** (see the second addendum).
- Rows 4, 13, 14 and 16 and the 106-test counts below describe the 18 December state; the current figures are in this addendum.

### Fifth addendum: the talk restructured into 11 main slides plus a separate technical backup
- `slides/presentation.pptx` is now the **11-slide main talk** in the requested order: 1 title (0:20), 2 problem (0:45), 3 solution (0:55), 4 architecture (1:15), 5 course memories (1:00), 6 mask-aware reconstruction (1:15), 7 decision logic (0:55), 8 simulation protocol (0:45), 9 live demo (1:45), 10 evidence and failure (1:15), 11 conclusion (0:35) = **10:45 planned**, inside the 12:00 limit. Slides 4–7 are the technical center (architecture diagram with STORED against AVAILABLE AT RUN TIME, three memories with the hand example, worked TS3 cue with the nine mixture coefficients, calibration and decision flow).
- The technical backup is a **separate file**, `slides/presentation_backup.pptx` (12 slides): ridge derivation, gate numbers and large errors, PS4 and the assumed pressure floor (policy v1 against v2), Exercise 3 and error correction, sweeps, numerical rank, grouped split, real-cycle keys, limits, reproducibility, data overview. All numbers were kept; nothing was dropped silently.
- New diagrams come from `slides/slide_figures.py` (written to `results/figures/slide_*.png`); notes of every main slide carry the time range, the speaker (A: 1, 2, 3, 4, 8, 11; B: 5, 6, 7, 10; A+B: 9) and the technical points each must explain. Guide Section 9 is rewritten with the same route, the technical-center summary (T1–T4) and the rehearsal checklist; tests keep guide and deck equal.
- The deck title is now "Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems" as requested; the report title ("Associative Memory for Recovering Missing Hydraulic Sensor Readings") is unchanged: decide whether to align it.
- The demo is the TS3 case on slide 9 (1:45); the PS4 FLAG example is on slide 10 from the saved results (the second preset can be run live if time allows). No claim of a real-keypress or two-person timed rehearsal is made.

### Fourth addendum, 21 December 2026: the −1.01325 bar rule re-stated as an assumption, decision policy named
- **Decision: keep the rule, but only as an explicitly assumption-based, post-hoc, exploratory screen.** The earlier wording ("the only bound valid under gauge and absolute conventions", "impossible") overclaimed: a gauge sensor references the local, varying ambient pressure, and the documentation does not say whether PS4 is gauge or absolute. Code (comments, reason text), report (Section VI-C, Tables I, V–VII), slides (6, 7, 10, 11, notes), demo wording, guide (Q9, Q36–Q39) and README now say: assumed gauge sensor at standard atmosphere, not a guaranteed limit, post hoc, no clamping, other means unchecked, PS4's valid range not established.
- **Counts re-verified with real `recover()` calls under both policies:** PS4 negative means 628 of 2,210 (ordinary) with 292 ACCEPTed under v1 and **131 still ACCEPTed under v2**; 583 of 1,669 (grouped), 317 and **71**. v2 moves 161 / 246 cases from ACCEPT to FLAG. All numbers of the previous addendum are unchanged.
- **Traceability.** `model_id` still hashes only the stored parameters. `RecoveryResult.policy` (and `recover(..., policy=)`) names the decision rules: `validity-v1` (no floor) or `validity-v2+assumed-pressure-floor` (default). The saved audit (`results/recovery_audit.csv`) has `model_id`, `policy_before`, `policy_after` and computes "before" by a real call under v1, not by re-parsing reasons; the diagnostic JSON, the demo header and transcripts print the policy. Tests: policy names, same model id and score with different decisions, unknown policy refused, reason text states the assumption.

### Third addendum, 20 December 2026: the negative-PS4-mean question (post-hoc, exploratory)
- **Counts verified** from the current code (`src/negative_mean_check.py`, independent probe): ordinary split, PS4, 2,210 outage cases: 628 negative mean estimates, 292 with runtime ACCEPT; grouped: 583 and 317 of 1,669. No other sensor ever has a negative mean estimate.
- **Is a negative PS4 value impossible?** Not established. `documentation.txt` says only "Pressure, bar": no range, no gauge/absolute convention, no explanation of PS4's exact zeros. In the raw data no sample of any sensor is negative; PS4 is exactly 0.0 for all 6000 samples in 1,238 of 2,205 cycles (and partly zero in 293 more); in all ten training sets the minimum PS4 mean is 0.0. That describes this data, not a physical limit.
- **Decision at that time (superseded in wording by the fourth addendum):** a weak check, `PRESSURE_FLOOR_BAR` = −1.01325 bar, FLAG with a reason, never clamped; a generic "training-range" rule was rejected (it would touch eight other sensors, 874 estimates below the training minimum). The statement that this bound is valid "under either convention" was too strong and has been withdrawn: it is an assumption (gauge sensor at standard atmosphere).
- **Before → after (runtime path, one hidden sensor, five seeds; ordinary / grouped):** ACCEPT 81.86% → 81.33% / 82.14% → 81.26% (gate alone: 81.98% / 82.68%); moved from ACCEPT to FLAG: 161 / 246 cases (0.52% / 1.05%), hidden RMSE of the moved cases 0.53 / 0.66; RMSE of accepted 0.312 → 0.309 / 0.319 → 0.316, of flagged 0.849 → 0.842 / 0.933 → 0.892. Negative standard deviation 0.67% / 1.38%; non-finite 0% / 0% (separate); pressure below the floor 1.46% / 1.99% of all cases. Still ACCEPTed with a negative PS4 mean (between −1.013 and 0 bar): 131 / 71. Columns `*_before_mean_check` in `results/recovery_audit.csv` keep the old runtime numbers visible.
- **Labelled post hoc / exploratory** in the report (Section VI-C, Table V), slides (6, 10, 11), guide (Q9, Q36, Q37) and code comments: we noticed the issue by examining test outcomes and evaluated on the same cohorts.
- **How a valid range must be established before real use** (guide Q37): datasheet and P&ID (range, units, gauge/absolute, fault outputs), the data owners' explanation of PS4's zeros, reviewed per-sensor limits, validation on data not used to notice the problem.
- Also: slide 4's displayed sum is now shown with four decimals (0.2581 + 0.0344 = 0.2925 > 0.2883); backup slides B0–B6 and their notes inspected individually; B2 and B4 figures widened for legibility; latency numbers re-read from the regenerated transcripts.

### Second addendum, 19 December 2026 (independent-review fixes, one story across report, slides, demo and guide)
- **Slide 4 corrected.** It added vector norms as if they were vectors (0.288 = 0.258 + 0.034) and called η‖a‖² = 2 divergent. Now: the error is a vector sum of a cross-talk vector (norm 0.258) and a noise vector (norm 0.034); the norms do not add (they sum to 0.293, the total is 0.288); the update multiplies the residual by 1 − η‖a‖², a strict contraction only for 0 < η‖a‖² < 2, a sign flip without shrinking at 2, growth above 2. The same error was removed from the report, the guide, `src/figures.py` (Exercise-3 figure title, regenerated), the extended report and deck, the `memory.py` error message and `PROJECT_STATUS_AND_NEXT_STEPS.md`. Exercise 3 moved to backup slide B0; slide 3 carries the corrected η bound.
- **New main slide 8, "How the gate is calibrated"** (figure, four steps, the no-leakage check, "familiarity, not accuracy"), replacing the former course-check slide in the main route. Main route is still 12 slides ending at 13:30 (1:30 reserve); the backup section is index + B0–B6 (20 slides in all). Timings and speakers changed (see guide Section 9, kept equal to the deck notes by a test).
- **Report rebalanced.** Block cards no longer carry function names (those are in the guide); the large-error result is stated precisely and visibly (Section VI-B): a large error is a (test cycle, one hidden sensor, 14 sensors in turn, no noise) case with hidden-feature RMSE above 1 standardized unit; ordinary split, 814 of 30,940 cases; the gate flags 61.8% (mean of per-seed shares; pooled 62.8%), so 38% pass; this is the gate alone, and the runtime ACCEPT gives the identical share on the ordinary split; grouped: gate alone 29% pass, runtime ACCEPT 27%. The gate is described as measuring familiarity, not accuracy. Error correction at η = 0.5 is called "not converged" everywhere (2000-epoch limit, training error 3.8e-4 above 1e-10).
- **PS4 negative mean, described as it is.** `recover()` checks only the sign of an estimated standard deviation. `src/negative_mean_check.py` (diagnostic, no rule added, no reported experiment changed) shows that only PS4 ever gets a negative mean estimate: 628 of 2,210 ordinary-split outage cases (28%), 292 of them ACCEPT; 583 of 1,669 grouped cases.
- **Tables no longer clip in LibreOffice**: the table helper now writes an explicit grid, fixed layout and total width. Report: 6 pages in Word and in LibreOffice.
- Tests: **116 passed**; compileall clean; runtime audit reproduces the benchmark (RMSE 0.4614 / 0.4668, gate acceptance 81.98% / 82.68%); both presets run with and without raw input.
- **Not done, by design:** no real-keyboard `--pause` run and no timed two-person rehearsal (they need you); `project_meta.json` untouched; the Chapter 2 PDF comparison still pending (marked on backup slide B0, in the report and in the guide).

## 1. What was completed

| Priority | Result |
| --- | --- |
| 1. Integrity of the local changes | Reviewed against `git diff HEAD`; 102 → 106 tests pass; audit, both presets with and without raw input, `--pause` rehearsal (section 3). |
| 2. Numbers reconciled | Committed audit CSV == working CSV to 1.1e-16 (section 2). Report and slide numbers are read from `results/` through `report/claims.py` and `report/livenums.py`, which assert every qualitative claim before any text is written. |
| 3. Reproducible delivery | Fresh venv with `requirements-tested.txt`, **fresh download from UCI**, SHA-256 identical to the documented one, `prepare.py`, `run_all.py`: every regenerated CSV, `results.json` and `demo_case.json` identical (max difference 0.0); 102 tests passed in the clean copy. |
| 4. Report | `report/report.docx` and `report/report.pdf`: two-column IEEE-style, US Letter, **5 pages** (Word and LibreOffice agree), 6 figures, 5 tables, 6 references. The long 21-page write-up is kept as `report/report_extended.docx`. |
| 5. 15-minute talk | `slides/presentation.pptx`: **12 main slides** (route ends at 13:30) + 7 backup slides, speaker notes on every slide. The 25-slide deck is kept as `slides/presentation_extended.pptx`. Exported through PowerPoint and inspected slide by slide. |
| 6. 10-second pilot | Done as a pre-specified experiment (`PILOT_10S_PLAN.md`); **NO-GO** on one criterion (section 5). It is deliberately **not** in the report or the talk. |

## 2. Corrections to my earlier statements
- I wrote earlier that the committed `recovery_audit.csv` had dropped invalid cases from the RMSE and that my fix changed the CSV. **Both were wrong.** At `HEAD`, `recovery_audit.py` already used `ok = df.finite` (negative-std cases included). Cell-by-cell, the committed and working CSV differ by at most 1.1e-16 (`hidden_rmse_all`, `hidden_rmse_flagged`); the working copy of `src/recovery.py` differs from `HEAD` by exactly the two-line physical-unit finiteness check. Git shows the CSV as modified only because of that last-digit float noise.
- I called the PS4 live example "an unusual reading". **That was wrong.** PS4 reads exactly zero (mean and std) in **1,238 of 2,205 cycles (56%)**: 79% and 90% of cycles with the cooler at 3% and 20% efficiency, **0%** at full cooler efficiency (`src/ps4_zero_state.py`, `results/ps4_zero_state.json`). PS4 is bimodal, which is why it is the hardest sensor and why the gate gives little assurance there: accepted ridge cases have error 0.32 when the true PS4 is zero and 0.91 when it is not. The report, slides and README now say this.
- Two statements in my first report-draft text were also corrected before the build: the ridge is best only up to noise σ = 0.5 (the nearest pattern wins at σ = 1: 0.534 vs 0.604), and "more stored patterns hurt" is true for the pseudo-inverse and correlation memories only (nearest pattern and ridge keep improving up to q = 15). The builder asserts both against the data.

## 3. QA table (each command run separately)

| # | Check | Command / test | Observed | Result |
| --- | --- | --- | --- | --- |
| 1 | Branch, state | `git branch --show-current`, `git status --short` | `review/current-project`, `309b55d`, 14 files modified + 24 new (plus this file), nothing staged or committed | PASS |
| 2 | Compile | `python -m compileall -q src demo tests report slides run_all.py` | exit 0 | PASS |
| 3 | Full suite | `python -m pytest tests -q -rs` | **106 passed, 0 skipped** (61 original, 41 recovery/demo, 4 documents) | PASS |
| 4 | Audit | `python src/recovery_audit.py` | exit 0; RMSE 0.4614 / 0.4668, gate acceptance 81.98% / 82.68% (ordinary / grouped) | PASS |
| 5 | Audit vs saved per-seed benchmark | script comparing `recovery_audit.csv` with `gate_cases.csv` and `raw_records.csv` | threshold, gate acceptance, RMSE, bad-case rate agree to ≤1.1e-16 in all 10 seed/split runs | PASS |
| 6 | Audit vs independent recomputation | script using `masked_ridge_recall` + `selective` only (no `recover()`) | 12 columns agree to ≤2.2e-16 in all 10 runs | PASS |
| 7 | Demo, saved features, TS3 | `python demo/live_demo.py --no-raw --preset typical_accepted` | ACCEPT, score 0.113 vs 0.464; truth appears only in section 3 (REVEAL) | PASS |
| 8 | Demo, saved features, PS4 | `python demo/live_demo.py --no-raw --preset ps4_failure` | FLAG, score 3.984; estimate −5.21 bar, measured 0 | PASS |
| 9 | Demo, raw path, TS3 and PS4 | same without `--no-raw` | cue computed from the raw samples of the 13 observed sensors, agrees with saved observed features to 9e-11; hidden raw file opened only after the proposal | PASS |
| 10 | Hidden data not read early | `tests/test_live_demo.py` (spy on `open()`, corrupted hidden raw file) | exactly the 13 observed files before the reveal; garbage in the hidden file cannot change the proposal | PASS |
| 11 | `--pause` | `( sleep 5; echo ) \| python -u demo/live_demo.py --pause --preset typical_accepted`, timestamped | proposal and ACCEPT at 2.7 s; truth and hidden raw file only at 5.3 s after the Enter | PASS, **piped Enter, not a physical keypress** |
| 12 | Clean-room reproduction | fresh venv + UCI download + `prepare.py` + `run_all.py` + `pytest` (script in the QA scratchpad) | archive SHA-256 equal; features identical; 9 CSV + 2 JSON identical (max diff 0.0); 102 passed | PASS |
| 13 | Report build and claims | `python report/build_report.py` | all claim assertions pass; 6 figures, 5 tables | PASS (3 placeholders by design) |
| 14 | Report pages | export through Word (`ExportAsFixedFormat`) and LibreOffice | **5 pages** both; 612 × 792 pt; no `nan`/`None`/markup in the text | PASS |
| 15 | Talk build | `python slides/build_slides.py`; PowerPoint export | 19 slides = 12 main + backup index + 6; no layout problems; every slide has notes; route 0:00–13:30 | PASS |
| 16 | Documents regression | `tests/test_documents.py` | two columns, Letter, 6 figures, ≤ 8 pages, 12-slide route, contiguous timing ≤ 14 min, shapes inside the slide | PASS |

## 4. Numbers checked against the CSV files
- Report and slides: every figure quoted comes from `summary.csv`, `paired.csv`, `raw_records.csv`, `gate_*.csv`, `key_choice_main.csv`, `svd_cutoff.csv`, `results.json`, `demo_case.json`, `recovery_audit.csv`, `ps4_zero_state.json` or the saved demo transcripts, and is guarded by an assertion (e.g. "ridge best in all 5 seeds", "ridge beats nearest at σ = 0.5 but not at the largest σ", "PS4 zero in more than half of the cycles, never at full cooler efficiency", "TS3 accepted, PS4 flagged and exactly zero", runtime RMSE and gate acceptance equal to the saved benchmark).
- Runtime vs benchmark (mean of 5 seeds, one hidden sensor): hidden RMSE 0.4614 / 0.4668 reproduced exactly; gate acceptance 0.8198 / 0.8268 reproduced exactly.
- **What the negative-std rule changed** (it only moves cases from ACCEPT to FLAG): impossible negative std in 0.67% (ordinary) and 1.38% (grouped) of cases; of those, the gate had accepted 0.13% and 0.54%. ACCEPT rate 81.86% vs 81.98% (ordinary) and 82.14% vs 82.68% (grouped). Per seed the worst case is grouped seed 1 (79 gate-accepted cases became FLAG; acceptance −1.6 points; large-error cases flagged 0.54 instead of 0.447). On the ordinary split the share of large-error cases flagged is identical per seed.

## 5. The 10-second pilot: NO-GO (recorded, not used)
Pre-specified in `PILOT_10S_PLAN.md` before any pilot number existed; run with `python src/pilot_windows.py` (13,230 windows = 2,205 cycles × 6; split at cycle level before windowing; scaler, keys, λ and threshold fitted anew on training/validation windows).

| Criterion | Observed | |
| --- | --- | --- |
| 1. Ridge ≥ 10% below the better baseline in ≥ 4/5 seeds, cycle-level bootstrap CI excludes 0 | 5/5 seeds; CI of the difference [−0.094, −0.090] | pass |
| 2. Ridge beats zero fill in physical hidden-mean RMSE for ≥ 10/14 sensors | 14/14 | pass |
| 3. Accepted < flagged in ≥ 4/5 seeds on both splits | yes | pass |
| 4. **Invalid-output rate < 3% (ordinary split)** | **3.55%** (grouped 3.74%) | **FAIL** |
| 5. Complete per-window path < 1% of the window | median 0.96 ms vs 10 s | pass |

Context: pooled window RMSE (standardized, window model) ordinary: zero fill 0.993, nearest 0.643, ridge 0.551; accepted 0.501 vs flagged 0.695. The failing criterion is the one the brief warned about (10-sample standard deviations of the 1 Hz sensors are noisy, so more estimated stds are negative). The criterion was not changed after seeing the result; per the plan the pilot stays out of the report and talk. `results/pilot10s_*.csv/json` hold the numbers; the window cache `data/processed/windows10s.npz` is git-ignored.

## 6. Unresolved items (authors only, or not possible here)
1. **`project_meta.json`: contributions, submission date, AI-assistance statement are empty.** The report and deck show visible placeholders and the builders print `NOT FINAL`. I did not invent them. For your approval, a **draft** AI statement that you must check against your course rules and edit: *"Claude Code (Anthropic) was used to help write and test the code, the live demonstration, and the build scripts of this report and presentation; the authors [state what you reviewed, ran and rewrote]."* Contribution split: from `QA_AUDIT.md` the suggested roles were Loutchiana: course PDF check, derivation, PS4 interpretation; Charbel: protocol, numerical rank, provenance; confirm or correct them.
2. **Names** were filled as `Loutchiana Marie` and `Charbel Mezeraani` (from the brief and the git authors). Confirm the exact spelling.
3. **`course_pdf_exercises_checked` is still null.** The Neural Networks Chapter 2 PDF is **not on this machine** (only the Fuzzy Logic chapters and the list of projects were found), so I could not compare Exercise 3 (slides 17–18) myself. The brief says it was checked independently; please compare the final wording and then set the flag to `true`.
4. **Manual keyboard rehearsal of `--pause`:** I can only pipe Enter after a delay. Do one real keypress run on the presentation laptop.
5. **Not known to me:** the professor's page and duration rules (I used ≤ 8 pages and ≤ 15 minutes), the deadline, and whether the title may carry a subtitle (I used the brief's exact title).
6. The report cites the NASA sensor-validation work (NTRS 19980209658) by title and number only; add the authors if you want a full reference.
7. The extended report/deck still carry the older unresolved placeholders (e.g. exercise values to be compared with the PDF).

## 7. Exact changed files (working tree)
Modified: `README.md`, `demo/live_demo.py`, `project_meta.json`, `report/build_report.py`, `report/report.docx`, `results/live_demo_transcript_ps4_failure.txt`, `results/live_demo_transcript_typical_accepted.txt`, `results/recovery_audit.csv` (float noise only), `slides/build_slides.py`, `slides/presentation.pptx`, `src/recovery.py`, `src/recovery_audit.py`, `tests/test_live_demo.py`, `tests/test_recovery.py`.
New: `FINAL_QA_AND_HANDOFF.md`, `PILOT_10S_PLAN.md`, `report/build_report_extended.py`, `report/claims.py`, `report/ieee_figures.py`, `report/livenums.py`, `report/report.pdf`, `report/report_extended.docx`, `results/figures/ieee_fig1_system.png` … `ieee_fig6_course.png`, `results/pilot10s_sensors.csv`, `results/pilot10s_summary.csv`, `results/pilot10s_verdict.json`, `results/ps4_zero_state.json`, `slides/build_slides_extended.py`, `slides/presentation_extended.pptx`, `slides/slidekit.py`, `src/pilot_windows.py`, `src/ps4_zero_state.py`, `tests/test_documents.py`.
(Unchanged: the benchmark code in `src/memory.py`, `src/evaluate.py` apart from the earlier one-line `self.split`, `src/selective.py`, `src/data.py`, `run_all.py`, all saved benchmark CSV/JSON.)

## 8. Two quick demo commands
```
python demo/live_demo.py --pause --preset typical_accepted     # TS3: ACCEPT, then Enter reveals 39.23 °C
python demo/live_demo.py --pause --preset ps4_failure          # PS4: FLAG, then Enter reveals exactly 0
```
(`--cycle 100 --sensors FS1 TS2` for an audience choice; `--no-raw` forces the saved-feature path; fallback transcripts: `results/live_demo_transcript_*.txt`. Use plain `python`, not `-I`, for the live demo because numpy may live in user-site.)

## 9. Rebuild everything
```
python run_all.py && python src/recovery_audit.py && python src/ps4_zero_state.py     # numbers
python report/ieee_figures.py && python report/build_report.py                        # report.docx (export to PDF, count pages)
python slides/build_slides.py                                                         # presentation.pptx
python -m pytest tests -q
```
(`build_report.py` and `build_slides.py` need `python-docx` / `python-pptx` from `requirements-tested.txt`.)

## 10. Speaking route, 13.5 minutes (A and B are suggestions; the notes of every slide hold the script)
| Time | Slide | Speaker | Say |
| --- | --- | --- | --- |
| 0:00 | 1 Title | A | Topic: when a hydraulic sensor fails, can stored patterns estimate it, and say when not to? |
| 0:30 | 2 One chain | A | Simulated outage, known sensor, proposal; compute first, reveal second. |
| 1:30 | 3 Chapter 2 | A | A, B, M; cross-talk; pseudo-inverse; error correction; our keys are similar, so the theory predicts the failure. |
| 2:45 | 4 Course check | A | Exercise 3: most of the printed error is cross-talk, not amplified noise; η = 0.5 is an unfinished iterate. |
| 3:45 | 5 Data and protocol | B | 28 features, split first, fit on training, tune on validation, identical cues; the two honest limits. |
| 5:00 | 6 Main comparison | B | Correlation worse than zero fill; pseudo-inverse repairs; nearest better; ridge best, but not at strong noise. |
| 6:15 | 7 Runtime proposal | B | The contract of `recover()`; same numbers as the benchmark; negative std → FLAG. |
| 7:30 | 8 Live demo | A + B | TS3 ACCEPT then reveal; PS4 FLAG then reveal; optional audience choice; transcript as fallback. |
| 10:00 | 9 The gate | B | Separates better from worse, misses 38% of large errors, not calibrated for noise. |
| 11:15 | 10 PS4 | A | Zero in 56% of cycles, tied to the cooler; accepted non-zero cases are still bad. |
| 12:15 | 11 Limits | A | Simulated, no loop, descriptive statistics, own methods. |
| 12:50 | 12 Conclusion | B | Theory explained the failure; the mask helps; the gate is useful, not a guarantee. Next: real failures, plant model, closed loop. |
